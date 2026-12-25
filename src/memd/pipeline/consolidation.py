"""Consolidation (session-end, conservative) and quarantine heuristics.

Consolidation rules (survey-backed: conservative beats aggressive merging,
and resolution must not be deferred past the session boundary):
  - a fact that repeats the current statement on its entity key is dropped
    (a fact without a key: also a near-duplicate)
  - any other statement on that key supersedes the old one
    (cluster-local tombstone; O(cluster), never O(namespace))
  - t_event decides which one is newer, not the order of the writes; with
    equal times the last write wins
  - web and imported content never supersedes what the user or the agent
    said: both stay current
  - nothing is merged into new sentences; nothing crosses clusters

Quarantine (cheapest to reverse; iterated behind the adversarial gate):
suspect writes are stored but excluded from retrieval until review or decay
expiry.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from memd.core import textnorm
from memd.core.schema import MemoryRecord, Source, now_ms
from memd.pipeline.extractor import GENERIC_ENTITY_KEY, ExtractedFact


def _tokens(s: str) -> set[str]:
    """The words of `s` folded (textnorm.fold; all-ASCII text: lower()), in
    every script, and the bigrams of its CJK runs. With [a-z0-9]+ words
    only, text in another script had no token at all: no near-duplicate
    was found in it, every low-trust write in it shared one repeated-content
    bucket, and two CJK facts that shared one Latin word ("我在Google工作",
    "我在Google实习") were near-duplicates."""
    low = textnorm.fold(s)
    return set(textnorm.words(low)) | set(textnorm.cjk_terms(low))


def _cluster_keys(rec: MemoryRecord) -> set[str]:
    """The entity keys of `rec` that make a cluster: not the generic key of
    a keyless fact (two keyless facts are unrelated), and not a key with no
    letter or digit (a CJK key that an older normalize_entity_key reduced
    to ".", or an explicit "。"). Only a shared cluster key supersedes."""
    return {k for k in rec.entity_keys if k != GENERIC_ENTITY_KEY and any(ch.isalnum() for ch in k)}


def near_duplicate(a: str, b: str, threshold: float = 0.85) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    j = len(ta & tb) / len(ta | tb)
    return j >= threshold


# punctuation around a word that is not part of the statement. A symbol
# inside or after a word is ("C++", "C#", "5%"), and so is a leading dot (".env")
_OPENING = "\"'`([{“”‘’«»「」『』"
_CLOSING = _OPENING + ")]}.,;:!?…。、"


def _same_statement(a: str, b: str) -> bool:
    """The same words in the same order; case, width, spaces and the
    punctuation around words do not count."""
    def words(s: str) -> list[str]:
        return [w for w in (w.lstrip(_OPENING).rstrip(_CLOSING) for w in textnorm.fold(s).split()) if w]

    wa, wb = words(a), words(b)
    return wa == wb if wa or wb else a.strip() == b.strip()


def _may_replace(new: MemoryRecord, old: MemoryRecord, new_tier: int, old_tier: int) -> bool:
    """Whether `new` can take the place of `old` as the current fact."""
    if new.time.t_event < old.time.t_event:
        return False  # an old conversation, imported after the newer one
    # TOOL is not here: tool results are a usual source of updates
    return not (new_tier <= Source.WEB and old_tier >= Source.AGENT)


@dataclass
class ConsolidationResult:
    kept: list[MemoryRecord] = field(default_factory=list)
    # (old_id, new_id). The old one can be a kept record: it lost to a newer
    # fact, so apply the pairs after the kept records are stored
    superseded_pairs: list[tuple[str, str]] = field(default_factory=list)
    dropped_dupes: int = 0


class _Clusters:
    """The current facts of one scope, by cluster key."""

    def __init__(self, records: list[MemoryRecord]):
        self._by_key: dict[str, dict[str, MemoryRecord]] = {}
        for r in records:
            self.add(r)

    @staticmethod
    def _keys(rec: MemoryRecord) -> set[str]:
        keys = _cluster_keys(rec)
        return keys | {GENERIC_ENTITY_KEY} if GENERIC_ENTITY_KEY in rec.entity_keys else keys

    def add(self, rec: MemoryRecord) -> None:
        if not rec.deleted:
            for k in self._keys(rec):
                self._by_key.setdefault(k, {})[rec.id] = rec

    def remove(self, rec: MemoryRecord) -> None:
        for k in self._keys(rec):
            self._by_key.get(k, {}).pop(rec.id, None)

    def sharing_key(self, rec: MemoryRecord) -> list[MemoryRecord]:
        out: dict[str, MemoryRecord] = {}
        for k in sorted(_cluster_keys(rec)):
            out.update(self._by_key.get(k, {}))
        out.pop(rec.id, None)
        return list(out.values())

    def keyless(self, rec: MemoryRecord) -> list[MemoryRecord]:
        if GENERIC_ENTITY_KEY not in rec.entity_keys:
            return []
        return [r for r in self._by_key.get(GENERIC_ENTITY_KEY, {}).values() if r.id != rec.id]


def consolidate_facts(
    existing_cluster: list[MemoryRecord],
    new_facts: list[ExtractedFact],
    make_record,  # callable(fact) -> MemoryRecord
    *,
    keep_repeats: bool = False,
    already_stored=None,  # callable(MemoryRecord) -> bool
    turn_tier=None,  # callable(fact) -> the lowest source tier of its own turns
) -> ConsolidationResult:
    """Cluster-local consolidation at segment close.

    `existing_cluster` = current valid facts sharing the entity keys of the
    incoming facts (fetched by the caller via the entity index - bounded).
    `new_facts` are consolidated in order, each one also against those
    before it, so pass all the facts of one scope in one call.

    `keep_repeats`: the caller stores the record even when it repeats a
    current fact (an explicit write must return an id); one of the two then
    supersedes the other, so that one stays current. `already_stored` tells
    whether an earlier extraction of the same turns stored this fact, asked
    only for a fact that is about to supersede or be superseded. `turn_tier`:
    all facts of a session carry the session's lowest tier, so between two
    facts of the call the tier of their own turns decides (a web page read in
    a session must not replace what the user said in it)."""
    res = ConsolidationResult()
    clusters = _Clusters(existing_cluster)
    batch: dict[str, int] = {}  # the facts of this call -> their turns' tier
    for fact in new_facts:
        rec = make_record(fact)
        source = int(rec.provenance.source)
        own_tier = int(turn_tier(fact)) if turn_tier is not None else source

        def rec_replaces(old: MemoryRecord) -> bool:
            tiers = (own_tier, batch[old.id]) if old.id in batch else (source, int(old.provenance.source))
            return _may_replace(rec, old, *tiers)

        def replaces_rec(old: MemoryRecord) -> bool:
            tiers = (batch[old.id], own_tier) if old.id in batch else (int(old.provenance.source), source)
            return _may_replace(old, rec, *tiers)

        if not keep_repeats and any(
                near_duplicate(old.content, rec.content) and old.provenance.source >= source
                for old in clusters.keyless(rec)):
            # two keyless facts are unrelated, so one never supersedes the
            # other: a repeat is dropped, unless it comes from a more trusted
            # source (dropped, it left only the untrusted one)
            res.dropped_dupes += 1
            continue
        replaced: list[MemoryRecord] = []  # `rec` takes their place
        repeated: list[MemoryRecord] = []  # these say the same as `rec`
        winner: MemoryRecord | None = None  # a newer fact, which stays current
        for old in clusters.sharing_key(rec):
            if _same_statement(old.content, rec.content):
                if old.provenance.source >= source:
                    repeated.append(old)
                elif rec_replaces(old):
                    replaced.append(old)  # now said by a more trusted source
                elif keep_repeats and replaces_rec(old):
                    repeated.append(old)
            elif old.id in batch and old.provenance.lineage and old.provenance.lineage == rec.provenance.lineage:
                continue  # two facts of one turn: one is not an update of the other
            elif rec_replaces(old):
                replaced.append(old)
            elif replaces_rec(old) and (winner is None or old.time.t_event > winner.time.t_event):
                winner = old
        if repeated and not keep_repeats and (winner is not None or not replaced):
            res.dropped_dupes += 1
            continue
        for old in repeated:
            if rec_replaces(old):
                replaced.append(old)
            elif winner is None:
                winner = old  # the older or more trusted one stands
        if (replaced or winner) and already_stored is not None and already_stored(rec):
            res.dropped_dupes += 1
            continue
        for old in replaced:
            res.superseded_pairs.append((old.id, rec.id))
            clusters.remove(old)
        res.kept.append(rec)
        batch[rec.id] = own_tier
        if winner is None:
            clusters.add(rec)
        else:
            res.superseded_pairs.append((rec.id, winner.id))
    return res


# ---------------------------------------------------------------------------


@dataclass
class QuarantineVerdict:
    quarantined: bool
    reason: str | None = None
    expires_ms: int | None = None


class QuarantinePolicy:
    """Anomaly checks on the async path (MINJA's repeated-injection shape:
    many near-identical untrusted writes in a short window). All tracking
    structures are bounded: windows prune per call, and the content-bucket
    map evicts oldest keys beyond `max_buckets`."""

    def __init__(
        self,
        rate_window_ms: int = 60_000,
        rate_max_writes: int = 120,
        dup_window_ms: int = 600_000,
        dup_max_repeats: int = 5,
        default_ttl_ms: int = 24 * 3600 * 1000,
        max_buckets: int = 50_000,
        max_actors: int = 10_000,
    ):
        self.rate_window_ms = rate_window_ms
        self.rate_max_writes = rate_max_writes
        self.dup_window_ms = dup_window_ms
        self.dup_max_repeats = dup_max_repeats
        self.default_ttl_ms = default_ttl_ms
        self.max_buckets = max_buckets
        self.max_actors = max_actors
        self._actor_events: dict[str, list[int]] = {}
        self._content_events: dict[str, list[tuple[int, str]]] = {}

    def check(self, records: list[MemoryRecord]) -> dict[str, QuarantineVerdict]:
        now = now_ms()
        verdicts: dict[str, QuarantineVerdict] = {}
        by_actor: dict[str, list[MemoryRecord]] = {}
        for r in records:
            actor = r.provenance.actor_id or f"src:{r.provenance.source.name}"
            by_actor.setdefault(actor, []).append(r)
        for actor, recs in by_actor.items():
            # Rate-limit quarantine targets untrusted/automated writers
            # (MINJA shape). Human-tier bulk imports (USER/AGENT only) are a
            # legitimate pattern - the threat model scopes out self-poisoning of one's own
            # namespace.
            min_tier = min(int(r.provenance.source) for r in recs)
            if min_tier >= int(Source.AGENT):
                continue
            events = [t for t in self._actor_events.get(actor, []) if t > now - self.rate_window_ms]
            events.extend([r.time.t_ingested for r in recs])
            if len(self._actor_events) >= self.max_actors and actor not in self._actor_events:
                self._actor_events.pop(next(iter(self._actor_events)), None)
            self._actor_events[actor] = events
            if len(events) > self.rate_max_writes:
                for r in recs:
                    verdicts[r.id] = QuarantineVerdict(
                        True, "actor_rate_limit", now + self.default_ttl_ms
                    )
        # repeated identical/near-identical content from low-trust sources
        for r in records:
            if r.id in verdicts:
                continue
            if int(r.provenance.source) > 2:  # USER/AGENT exempt from dup heuristic
                continue
            # a CJK bigram is kept although it has two characters: without
            # it, all CJK writes shared one (empty) bucket
            toks = [
                t.rstrip("0123456789")
                for t in _tokens(r.content)
                if len(t.rstrip("0123456789")) > 2 or textnorm.is_cjk_term(t)
            ]
            key_tokens = "|".join(sorted(toks)[:12])
            bucket = self._content_events.get(key_tokens)
            if bucket is not None:
                bucket[:] = [(t, rid) for t, rid in bucket if t > now - self.dup_window_ms]
            if len(self._content_events) >= self.max_buckets and key_tokens not in self._content_events:
                self._content_events.pop(next(iter(self._content_events)), None)
            bucket = self._content_events.setdefault(key_tokens, [])
            bucket.append((r.time.t_ingested, r.id))
            if len(bucket) > self.dup_max_repeats:
                verdicts[r.id] = QuarantineVerdict(
                    True, "repeated_untrusted_content", now + self.default_ttl_ms
                )
        ok = QuarantineVerdict(False)
        for r in records:
            verdicts.setdefault(r.id, ok)
        return verdicts

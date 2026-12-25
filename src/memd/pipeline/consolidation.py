"""Consolidation (session-end, conservative) and quarantine heuristics.

Consolidation rules (survey-backed: conservative beats aggressive merging,
and resolution must not be deferred past the session boundary):
  - a fact that repeats the current statement on its entity key is dropped
    (a fact without a key: also a near-duplicate)
  - any other statement on that key supersedes the old one
    (cluster-local tombstone; O(cluster), never O(namespace))
  - t_event decides which one is newer, not the order of the writes; with
    equal times the last write wins, and a time in the future counts as the
    time of the write
  - web and imported content never supersedes what the user or the agent
    said: both stay current
  - an older record is superseded only if newer ones hold all its keys, so
    that no key is left without a current fact
  - nothing is merged into new sentences; nothing crosses clusters

Quarantine (cheapest to reverse; iterated behind the adversarial gate):
suspect writes are stored but excluded from retrieval until review or decay
expiry.
"""
from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass, field

from memd.core import textnorm
from memd.core.schema import MemoryRecord, Source, now_ms
from memd.pipeline.extractor import GENERIC_ENTITY_KEY, ExtractedFact, HeuristicExtractor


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
    """The same words in the same order; width, spaces and the punctuation
    around words do not count, nor does the case of the first word. The case
    of the others does: "make -C app" is not "make -c app"."""
    def words(s: str) -> list[str]:
        ws = [w.lstrip(_OPENING).rstrip(_CLOSING) for w in unicodedata.normalize("NFKC", s).split()]
        ws = [w for w in ws if w]
        return [w.casefold() for w in ws[:1]] + ws[1:]

    wa, wb = words(a), words(b)
    return wa == wb if wa or wb else a.strip() == b.strip()


def _said_at(rec: MemoryRecord) -> int:
    """The time that orders two statements. A date in the future (a planned
    event, a fast clock) counts as the time of the write: otherwise no
    correction could replace the fact until that date."""
    return min(rec.time.t_event, rec.time.t_ingested)


def _turn_tier(rec: MemoryRecord) -> int:
    """The tier of the fact's own turn. All facts of a session are stored at
    the session's lowest tier; meta.turn_tier tells who said this one."""
    return int(rec.meta.get("turn_tier", rec.provenance.source))


def _rank(rec: MemoryRecord) -> tuple[int, int]:
    return int(rec.provenance.source), _turn_tier(rec)


def _may_replace(new: MemoryRecord, old: MemoryRecord) -> bool:
    """Whether `new` can take the place of `old` as the current fact."""
    if _said_at(new) < _said_at(old):
        return False  # an old conversation, imported after the newer one
    sid = new.provenance.session_id
    if sid and sid == old.provenance.session_id:
        # a web page read in a session does not replace what the user said in it
        new_tier, old_tier = _turn_tier(new), _turn_tier(old)
    else:
        new_tier, old_tier = int(new.provenance.source), int(old.provenance.source)
        if _turn_tier(old) == Source.USER:
            old_tier = int(Source.USER)
        # A web page elsewhere in the session does not make the user's own
        # turn less trusted. Only the pattern extractor counts: it reads one
        # turn at a time, while a page can make a model name the wrong turn.
        # An agent's turn can repeat the page, so it keeps the session's tier.
        ex = new.provenance.extractor
        if _turn_tier(new) == Source.USER and ex is not None and ex.model == HeuristicExtractor.name:
            new_tier = int(Source.USER)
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

    def __init__(self, records: list[MemoryRecord], turns_of=None):
        self._by_key: dict[str, dict[str, MemoryRecord]] = {}
        self._keys_now: dict[str, set[str]] = {}  # record id -> its keys, when not the stored ones
        for r in records:
            keys = HeuristicExtractor.keys_of_old_form(r, turns_of) if turns_of else None
            if keys is not None:
                self._keys_now[r.id] = keys
            self.add(r)

    def cluster_keys(self, rec: MemoryRecord) -> set[str]:
        return self._keys_now.get(rec.id) or _cluster_keys(rec)

    def _keys(self, rec: MemoryRecord) -> set[str]:
        keys = self.cluster_keys(rec)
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
        for k in sorted(self.cluster_keys(rec)):
            out.update(self._by_key.get(k, {}))
        out.pop(rec.id, None)
        return list(out.values())

    def keyless(self, rec: MemoryRecord) -> list[MemoryRecord]:
        if GENERIC_ENTITY_KEY not in rec.entity_keys:
            return []
        return [r for r in self._by_key.get(GENERIC_ENTITY_KEY, {}).values() if r.id != rec.id]

    def hold_all_keys(self, records: list[MemoryRecord], rec: MemoryRecord) -> bool:
        return bool(records) and self.cluster_keys(rec) <= set().union(*(self.cluster_keys(r) for r in records))


def consolidate_facts(
    existing_cluster: list[MemoryRecord],
    new_facts: list[ExtractedFact],
    make_record,  # callable(fact) -> MemoryRecord
    *,
    keep_repeats: bool = False,
    already_stored=None,  # callable(MemoryRecord) -> bool
    turns_of=None,  # callable(record ids) -> list[MemoryRecord]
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
    only for a fact that is about to supersede or be superseded. `turns_of`
    reads the turns of an existing fact: they tell which statement a fact
    under a key of 0.5.2 is (HeuristicExtractor.keys_of_old_form)."""
    res = ConsolidationResult()
    clusters = _Clusters(existing_cluster, turns_of)
    batch: set[str] = set()  # the records kept in this call
    for fact in new_facts:
        rec = make_record(fact)
        if not keep_repeats and any(
                near_duplicate(old.content, rec.content) and old.provenance.source >= rec.provenance.source
                for old in clusters.keyless(rec)):
            # two keyless facts are unrelated, so one never supersedes the
            # other: a repeat is dropped, unless it comes from a more trusted
            # source (dropped, it left only the untrusted one)
            res.dropped_dupes += 1
            continue
        others = clusters.sharing_key(rec)
        stored = None if keep_repeats else next((old for old in others if _same_origin(old, rec)), None)
        if stored is not None:
            res.dropped_dupes += 1
            _finish_supersedence(stored, others, clusters, res)
            continue
        replaced: list[MemoryRecord] = []  # `rec` takes their place
        repeated: list[MemoryRecord] = []  # these say the same as `rec`
        newer: list[MemoryRecord] = []  # these stay current whatever `rec` says
        for old in others:
            if _same_statement(old.content, rec.content):
                if _rank(old) >= _rank(rec):
                    repeated.append(old)
                elif _may_replace(rec, old):
                    replaced.append(old)  # now said by a more trusted source
                elif keep_repeats and _may_replace(old, rec):
                    repeated.append(old)
            elif old.id in batch and _same_turns(old, rec):
                continue  # two facts of one turn: one is not an update of the other
            elif _may_replace(rec, old):
                replaced.append(old)
            elif _may_replace(old, rec):
                newer.append(old)
        if repeated and not keep_repeats and (newer or not replaced):
            res.dropped_dupes += 1
            continue
        standing = []  # an older or more trusted record of the same statement
        for old in repeated:
            (replaced if _may_replace(rec, old) else standing).append(old)
        if (replaced or newer or standing) and already_stored is not None and already_stored(rec):
            res.dropped_dupes += 1
            continue
        winner = None
        if clusters.hold_all_keys(newer + standing, rec):
            winner = _newest(newer) if newer else standing[0]
        if winner is None or not newer:
            # a record that lost to another statement supersedes nothing: the
            # facts it replaced can hold keys that its winner does not
            for old in replaced:
                res.superseded_pairs.append((old.id, rec.id))
                clusters.remove(old)
        res.kept.append(rec)
        batch.add(rec.id)
        if winner is None:
            clusters.add(rec)
        else:
            res.superseded_pairs.append((rec.id, winner.id))
    return res


def _same_turns(a: MemoryRecord, b: MemoryRecord) -> bool:
    return bool(a.provenance.lineage) and a.provenance.lineage == b.provenance.lineage


def _same_origin(a: MemoryRecord, b: MemoryRecord) -> bool:
    """Two extractions of one fact from the same turns."""
    return a.content == b.content and _same_turns(a, b)


def _newest(records: list[MemoryRecord]) -> MemoryRecord:
    return max(records, key=lambda r: (_said_at(r), r.time.t_ingested))


def _finish_supersedence(stored: MemoryRecord, others: list[MemoryRecord], clusters: _Clusters,
                         res: ConsolidationResult) -> None:
    """A session is closed again, and its fact `stored` is current. If the
    first close failed between the write of the facts and of the supersede
    operations, the facts that `stored` replaced are current too, or `stored`
    is although it lost. The facts it replaced are in its meta.demotes: only
    those are superseded, so closing a session again changes nothing else."""
    demotes = set(stored.meta.get("demotes", ()))
    rest = []
    for old in others:
        if old.id in demotes:
            res.superseded_pairs.append((old.id, stored.id))
            clusters.remove(old)
        elif old.id == stored.id or _same_turns(old, stored) or not _may_replace(old, stored):
            continue
        elif not _same_statement(old.content, stored.content) or _rank(old) >= _rank(stored):
            rest.append(old)  # but a less trusted repeat does not take its place
    if clusters.hold_all_keys(rest, stored):
        res.superseded_pairs.append((stored.id, _newest(rest).id))
        clusters.remove(stored)


# ---------------------------------------------------------------------------


@dataclass
class QuarantineVerdict:
    quarantined: bool
    reason: str | None = None
    expires_ms: int | None = None


class _Windows:
    """Recent events per (namespace, key), at most `cap` keys in all.

    One policy serves every namespace, so the bound is shared, but a full map
    evicts the oldest key of a namespace that holds more than its share: a
    tenant that floods it drops its own windows, not another tenant's."""

    def __init__(self, cap: int):
        self.cap = max(1, cap)
        self._maps: dict[str, dict[str, list]] = {}
        self._len = 0

    def __len__(self) -> int:
        return self._len

    def bucket(self, namespace: str, key: str) -> list:
        """The events of one key, to change in place."""
        got = self._maps.get(namespace, {}).get(key)
        if got is None:
            if self._len >= self.cap:
                self._evict(namespace)
            got = self._maps.setdefault(namespace, {})[key] = []
            self._len += 1
        return got

    def _evict(self, namespace: str) -> None:
        # a flood pays for itself, in O(1); else the largest namespace pays
        own = len(self._maps.get(namespace, ()))
        victim = (namespace if own > self.cap // len(self._maps)
                  else max(self._maps, key=lambda ns: len(self._maps[ns])))
        keys = self._maps[victim]
        del keys[next(iter(keys))]
        self._len -= 1
        if not keys:
            del self._maps[victim]


class QuarantinePolicy:
    """Anomaly checks on the async path (MINJA's repeated-injection shape:
    many near-identical untrusted writes in a short window). Counted per
    namespace: what one tenant writes never hides another tenant's record.
    All tracking structures are bounded: windows prune per call, and the
    maps evict beyond `max_actors` / `max_buckets` keys (see _Windows)."""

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
        self._lock = threading.Lock()   # writers of every namespace call check()
        self._actor_events = _Windows(max_actors)      # -> [ingested ms]
        self._content_events = _Windows(max_buckets)   # -> [(ingested ms, record id)]

    def check(self, records: list[MemoryRecord]) -> dict[str, QuarantineVerdict]:
        with self._lock:
            return self._check(records)

    def _check(self, records: list[MemoryRecord]) -> dict[str, QuarantineVerdict]:
        now = now_ms()
        verdicts: dict[str, QuarantineVerdict] = {}
        by_actor: dict[tuple[str, str], list[MemoryRecord]] = {}
        for r in records:
            actor = r.provenance.actor_id or f"src:{r.provenance.source.name}"
            by_actor.setdefault((r.namespace, actor), []).append(r)
        for (namespace, actor), recs in by_actor.items():
            # Rate-limit quarantine targets untrusted/automated writers
            # (MINJA shape). Human-tier bulk imports (USER/AGENT only) are a
            # legitimate pattern - the threat model scopes out self-poisoning of one's own
            # namespace.
            min_tier = min(int(r.provenance.source) for r in recs)
            if min_tier >= int(Source.AGENT):
                continue
            events = self._actor_events.bucket(namespace, actor)
            events[:] = [t for t in events if t > now - self.rate_window_ms]
            events.extend([r.time.t_ingested for r in recs])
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
            bucket = self._content_events.bucket(r.namespace, key_tokens)
            bucket[:] = [(t, rid) for t, rid in bucket if t > now - self.dup_window_ms]
            bucket.append((r.time.t_ingested, r.id))
            if len(bucket) > self.dup_max_repeats:
                verdicts[r.id] = QuarantineVerdict(
                    True, "repeated_untrusted_content", now + self.default_ttl_ms
                )
        ok = QuarantineVerdict(False)
        for r in records:
            verdicts.setdefault(r.id, ok)
        return verdicts

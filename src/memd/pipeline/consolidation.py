"""Consolidation (session-end, conservative) and quarantine heuristics.

Consolidation rules (survey-backed: conservative beats aggressive merging,
and resolution must not be deferred past the session boundary):
  - exact / near-duplicate facts within an entity cluster are dropped
  - a new fact on an existing entity_key supersedes the old one
    (cluster-local tombstone; O(cluster), never O(namespace))
  - nothing is merged into new sentences; nothing crosses clusters

Quarantine (cheapest to reverse; iterated behind the adversarial gate):
suspect writes are stored but excluded from retrieval until review or decay
expiry.
"""
from __future__ import annotations

import threading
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


@dataclass
class ConsolidationResult:
    kept: list[MemoryRecord] = field(default_factory=list)
    superseded_pairs: list[tuple[str, str]] = field(default_factory=list)  # (old_id, new_id)
    dropped_dupes: int = 0


def consolidate_facts(
    existing_cluster: list[MemoryRecord],
    new_facts: list[ExtractedFact],
    make_record,  # callable(fact) -> MemoryRecord
) -> ConsolidationResult:
    """Cluster-local consolidation at segment close.

    `existing_cluster` = current valid facts sharing the entity keys of the
    incoming facts (fetched by the caller via the entity index - bounded)."""
    res = ConsolidationResult()
    pending: list[MemoryRecord] = [make_record(f) for f in new_facts]
    # intra-batch dedup
    unique: list[MemoryRecord] = []
    for r in pending:
        if any(near_duplicate(r.content, u.content) for u in unique):
            res.dropped_dupes += 1
            continue
        unique.append(r)
    for rec in unique:
        supersede_target: MemoryRecord | None = None
        for old in existing_cluster:
            if old.id == rec.id or old.deleted:
                continue
            shared = _cluster_keys(old) & _cluster_keys(rec)
            keyless = GENERIC_ENTITY_KEY in old.entity_keys and GENERIC_ENTITY_KEY in rec.entity_keys
            if not shared and not keyless:
                continue
            if near_duplicate(old.content, rec.content):
                res.dropped_dupes += 1
                supersede_target = None
                rec = None  # duplicate of existing; drop entirely
                break
            if not shared:
                # two keyless facts (fact.general): a repeat is a duplicate,
                # but they are unrelated - one never supersedes the other
                continue
            # different content, same entity key => newer wins (bitemporal supersedence)
            if supersede_target is None or old.time.t_event >= supersede_target.time.t_event:
                supersede_target = old
        if rec is None:
            continue
        if supersede_target is not None:
            res.superseded_pairs.append((supersede_target.id, rec.id))
        res.kept.append(rec)
        # the new record joins the cluster for subsequent comparisons
        existing_cluster = existing_cluster + [rec]
    return res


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

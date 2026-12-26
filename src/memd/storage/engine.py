"""Durable storage engine: object storage is the source of truth.

Per-namespace layout under the object store:

    {ns}/wal.jsonl      active append log (record batches; fsync'd before ack)
    {ns}/ops.jsonl      mutation ops: tombstone / supersede / quarantine / hard_delete
    {ns}/seg-{ulid}     closed immutable segments (folded state at fold_seq)
    {ns}/manifest.json  {format, gen, seq, segments[], checkpoint, wal_size, ops_size}

Invariants:
  - Segments are immutable; corrections arrive as ops; compaction folds.
  - Write ack = durable append (fsync) - no LLM, no embedding, no index wait.
  - The index (memd.index.NamespaceIndex) is a derived, rebuildable view kept
    on local disk (NVMe-class cache in hosted mode).
  - Hard delete: synchronous tombstone + physical purge guaranteed by forced
    compaction within the deadline (72h default).
  - Namespace deletion = prefix removal + key destruction (crypto-shred).
  - History has ONE order: manifest.seq numbers every durable event (a WAL
    frame, an op) and open / rebuild / rotate / compact all fold events in
    seq order. A segment stands in for every event at or below its fold_seq
    for the ids it holds; nothing else may be skipped or reordered.
  - One store format per namespace (STORE_FORMAT). An older layout is
    migrated once, on first open, and older binaries refuse the new one.
"""
from __future__ import annotations

import contextlib
import hmac
import itertools
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sqlite3
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterator

from memd.core import textnorm
from memd.core.jsonsafe import finite_or_null
from memd.core.schema import (Kind, LinkType, MemoryRecord, bindable, is_time, now_ms, records_from_jsonl,
                              records_to_jsonl, ulid_new, ulid_ts_ms)
from memd.metrics import METRICS
from memd.index.sqlite_index import ImageAborted, NamespaceIndex
from memd.storage.crypto import (_SEALED_MIN, KeyCustodyError, KeyEnvelope, NullKeyEnvelope,
                                 find_frame, frame_heads)
from memd.storage.objectstore import (LeaseLostError, LocalObjectStore, ObjectStore,  # noqa: F401
                                      PreconditionFailed, ReadOnlyError, content_version,
                                      make_dirs, sync_dir, tmp_is_foreign, unwritten)

_log = logging.getLogger(__name__)

HARD_DELETE_DEADLINE_MS = 72 * 3600 * 1000
DEFAULT_WAL_ROTATE_BYTES = 8 * 1024 * 1024
# Object stores make every WAL frame an object, so replay cost is measured
# in round trips, not bytes. 512 frames bounds a cold open's fan-out.
DEFAULT_WAL_ROTATE_FRAMES = 512


@dataclass
class CompactionReport:
    segments_in: int = 0
    segments_out: int = 0
    records_folded: int = 0
    records_purged: int = 0
    hard_deleted_purged: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    duration_ms: int = 0


# ---------------------------------------------------------------------------
# Store format.
#
# Format 1 (no "format" key) is every layout before this one: WAL frames
# without a seq, a seq counter persisted lazily and rebuilt from the ops log
# after a crash, rotates that dropped ops. Format 2 stamps every frame,
# carries ops in segment headers and records its newest checkpoint. Neither
# direction reads the other safely:
#   - a format-1 binary ignores the ops a format-2 segment header carries
#     (tombstones, hard deletes), serves the records they deleted, and its
#     next compaction makes that durable;
#   - format-1 data read by seq alone resurrects deletes: after a crash the
#     old counter REUSED numbers, so frames and ops do not interleave by seq.
# A format-1 namespace is therefore migrated once, on first open
# (_migrate_legacy), and a format-2 manifest fences older binaries out: they
# parse "version" with int() before anything else, so they stop there with
# this text instead of misreading the store. Downgrades are not supported.
STORE_FORMAT = 2
_FORMAT_FENCE = (
    "memd store format 2: this namespace was upgraded by a newer memd and this "
    "version cannot read it safely (downgrades are not supported - upgrade memd)")


class StoreFormatError(RuntimeError):
    """The namespace uses a store format this build cannot read."""


@dataclass
class Manifest:
    version: int = 0  # generation, bumped on every persist ("gen" on disk)
    seq: int = 0  # monotonic op/batch counter
    segments: list[dict] = field(default_factory=list)  # {name, records, fold_seq}
    wal_size: int = 0
    ops_size: int = 0
    wal_base_seq: int = 0  # seq counter value when the current wal opened
    # Derived-index snapshot: the seq it reflects, and the object holding it.
    # Cold start on a node without the local cache was an O(live records)
    # replay - 593ms at 10K, 2380ms at 40K, crossing the 1.5s cold-first-query
    # SLO at ~25K records - because nothing durable held the FOLDED form.
    snapshot_seq: int = 0
    snapshot_name: str = ""
    format: int = STORE_FORMAT
    # The newest fold (rotate, compaction, migration): the segment it wrote -
    # "" when its output was empty - and its fold_seq. The only evidence on
    # which open re-adopts a segment the list lost (_adopt_orphan_segments).
    checkpoint: str = ""
    checkpoint_seq: int = 0
    # the manifest generation that committed it: a segment stamped with an
    # older generation and referenced by no one is garbage (_collect_segments)
    checkpoint_gen: int = 0
    # seq of the newest fold that purged hard-deleted records: an index cache
    # or snapshot older than it may still hold their text (see _scrub_caches)
    scrub_seq: int = 0
    # seq of the newest fold that RETIRED ops (compaction, migration). Below
    # it history survives only as its effect on segment copies - a record a
    # retired tombstone deleted is simply absent - so an index image older
    # than it cannot be caught up by replaying what is left: nothing would
    # delete that record from it again (see _snapshot_floor). A rotate
    # retires only ops whose effect its output copies carry, so replay does
    # catch an older image up across it.
    compact_seq: int = 0
    # Per append log ("wal", "ops", "audit"): one past the highest part number
    # any holder had used when it committed. A LIST cannot see parts
    # a fold deleted, and a part number must never be reused - a writer
    # paused mid-append or mid-delete still means that exact name - so every
    # new tenure numbers above this (S3ObjectStore.set_log_floor).
    log_hw: dict = field(default_factory=dict)
    # The tenure that last opened the namespace: minted by every open (a
    # ULID, never reused - a recreated namespace starts a new one) and
    # committed before it writes anything. A node's local index cache is
    # stamped with the lineage it was last brought up to date in, and only
    # a cache of the lineage an open finds may be caught up by replaying the
    # tail past its watermark (see NamespaceStore._stale_cache).
    lineage: str = ""
    # The ANN sidecar's image published with the index snapshot above:
    # {"name", "seq", "uid", "wm"} - usable only on top of that index image
    # (the same vec_uid and vec_wm; see memd.index.ann_usearch)
    vector_snapshot: dict = field(default_factory=dict)
    # A public fingerprint of the namespace's data key (KeyEnvelope.key_check),
    # "" until one was stamped: an open checks the key it was handed against
    # it before it reads, repairs or rewrites anything (see _verify_key).
    key_check: str = ""

    def to_dict(self) -> dict:
        return {
            # older binaries int() this first: the fence stops them loudly
            "version": _FORMAT_FENCE if self.format >= 2 else self.version,
            "format": self.format,
            "gen": self.version,
            "seq": self.seq,
            "segments": self.segments,
            "wal_size": self.wal_size,
            "ops_size": self.ops_size,
            "wal_base_seq": self.wal_base_seq,
            "snapshot_seq": self.snapshot_seq,
            "snapshot_name": self.snapshot_name,
            "checkpoint": self.checkpoint,
            "checkpoint_seq": self.checkpoint_seq,
            "checkpoint_gen": self.checkpoint_gen,
            "scrub_seq": self.scrub_seq,
            "compact_seq": self.compact_seq,
            "log_hw": self.log_hw,
            "lineage": self.lineage,
            "vector_snapshot": self.vector_snapshot,
            "key_check": self.key_check,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Manifest":
        fmt = int(d.get("format", 1) or 1)
        if fmt > STORE_FORMAT:
            raise StoreFormatError(
                f"namespace store format {fmt} is newer than this memd reads "
                f"({STORE_FORMAT}): upgrade memd")
        checkpoint_seq = int(d.get("checkpoint_seq", 0) or 0)
        return cls(
            version=int(d.get("gen", 0) if fmt >= 2 else d.get("version", 0)),
            seq=int(d.get("seq", 0)),
            segments=list(d.get("segments") or []),
            wal_size=int(d.get("wal_size", 0)),
            ops_size=int(d.get("ops_size", 0)),
            snapshot_seq=int(d.get("snapshot_seq", 0) or 0),
            snapshot_name=str(d.get("snapshot_name", "") or ""),
            wal_base_seq=int(d.get("wal_base_seq", 0)),
            format=fmt,
            checkpoint=str(d.get("checkpoint", "") or ""),
            checkpoint_seq=checkpoint_seq,
            checkpoint_gen=int(d.get("checkpoint_gen", 0) or 0),
            scrub_seq=int(d.get("scrub_seq", 0) or 0),
            # a manifest written before the field: any checkpoint may have
            # been a compaction, so its snapshot must cover the newest one
            compact_seq=int(d.get("compact_seq", checkpoint_seq) or 0),
            log_hw={str(k): int(v) for k, v in (d.get("log_hw") or {}).items()
                    if isinstance(v, int) and v >= 0},
            lineage=str(d.get("lineage", "") or ""),
            vector_snapshot=dict(d.get("vector_snapshot") or {}),
            key_check=str(d.get("key_check", "") or ""),
        )


def _frame_encode(payload: bytes) -> bytes:
    return len(payload).to_bytes(4, "big") + payload


def _is_expiry(value: object) -> bool:
    """A quarantine expiry a fold can compare with the clock, or None."""
    return value is None or is_time(value)


def require_storable(rec: MemoryRecord) -> None:
    """Refuse (ValueError) a record with a value the index cannot hold: a
    scope id that is a number, a time beyond 64 bits, a lone surrogate in any
    stored string. It reached the WAL first, then the index raised, and so
    did every replay: the namespace could not open again."""
    if not _plain(rec):
        _require_values(rec)
    textnorm.require_unicode(rec.to_dict(), "")


def _plain(rec: MemoryRecord) -> bool:
    """Every value of `rec` clearly has the type and the range the index
    needs. Only a shortcut: False means that _require_values() decides."""
    s, p, t, meta = rec.scope, rec.provenance, rec.time, rec.meta
    # (loops, not sets of types: this runs for every record of every write)
    for v in (rec.id, rec.kind, rec.content, *rec.entity_keys):
        if type(v) is not str:
            return False
    for v in (s.org, s.agent, s.user, s.session, p.actor_id, p.session_id, t.superseded_by,
              rec.embedding_version):
        if v is not None and type(v) is not str:
            return False
    return (type(meta) is dict and (not meta or _is_expiry(meta.get("quarantine_expires")))
            and rec.kind != Kind.LINK
            and is_time(t.t_event) and is_time(t.t_ingested)
            and (t.valid_from is None or is_time(t.valid_from))
            and (t.invalidated_at is None or is_time(t.invalidated_at)))


def _require_values(rec: MemoryRecord) -> None:
    """The types and ranges of require_storable(); the error names the field."""
    s, p, t = rec.scope, rec.provenance, rec.time
    if not isinstance(rec.meta, dict):
        raise ValueError(f"field 'meta' must be an object, not {type(rec.meta).__name__}")
    text = {"id": rec.id, "kind": rec.kind, "content": rec.content}
    optional = {"scope.org": s.org, "scope.agent": s.agent, "scope.user": s.user,
                "scope.session": s.session, "provenance.actor_id": p.actor_id,
                "provenance.session_id": p.session_id, "time.superseded_by": t.superseded_by,
                "embedding_version": rec.embedding_version}
    text.update((f"entity_keys[{i}]", k) for i, k in enumerate(rec.entity_keys))
    if rec.kind == "link":  # (columns of the links table)
        optional.update({"meta.target": rec.meta.get("target"), "meta.link_type": rec.meta.get("link_type")})
    text.update((k, v) for k, v in optional.items() if v is not None)
    for name, v in text.items():
        if not isinstance(v, str):
            raise ValueError(f"field {name!r} must be a string, not {type(v).__name__}")
        textnorm.require_unicode(v, name)
    for name in ("t_event", "t_ingested", "valid_from", "invalidated_at"):
        v = getattr(t, name)
        if v is not None and not (isinstance(v, (int, float)) and -2**63 <= v < 2**63):
            raise ValueError(f"field 'time.{name}' must be a time in milliseconds")
    fault = _index_fault(rec)
    if fault is not None:
        raise ValueError(fault[1])
    if not _is_expiry(rec.meta.get("quarantine_expires")):
        raise ValueError("field 'meta.quarantine_expires' must be a time in integer milliseconds "
                         "(signed 64 bits)")


def _encode_storable(records: list[MemoryRecord]) -> bytes:
    """The records as a log frame's JSON lines, each one checked once as
    require_storable() does. Every write path ends here (the three doors,
    extraction, imports, a forwarded write served for another process), so
    this is the backstop of Memory's own checks.

    The JSON is ASCII: a surrogate, one of a pair or a lone one, is an escape
    in it. Only a record whose line has such an escape is read string by
    string, not every record a second time."""
    for rec in records:
        if not _plain(rec):
            _require_values(rec)
    payload = records_to_jsonl(records)
    if _SURROGATE_ESCAPE.search(payload):
        for rec, line in zip(records, payload.split(b"\n")):   # (JSON escapes a newline)
            if _SURROGATE_ESCAPE.search(line):
                textnorm.require_unicode(rec.to_dict(), "")
    return payload


_SURROGATE_ESCAPE = re.compile(rb"\\ud[89a-f]")


def _require_unicode_ops(ops: list[dict]) -> None:
    for op in ops:
        textnorm.require_unicode(op, "op")
        for k in ("id", "old", "new"):
            if k in op and not isinstance(op[k], str):
                raise ValueError(f"field 'op.{k}' must be a record id (a string), "
                                 f"not {type(op[k]).__name__}")
        if "at" in op and not is_time(op["at"]):
            raise ValueError("field 'op.at' is out of range: a time is integer milliseconds "
                             "in signed 64 bits")
        if not _is_expiry(op.get("expires")):
            raise ValueError("field 'op.expires' must be a time in integer milliseconds (signed 64 bits)")


def _index_fault(rec: MemoryRecord) -> tuple[str, str] | None:
    """Why the index cannot hold `rec` - (metric reason, message naming the
    field) - or None. SQLite binds no list or dict and no integer past 64
    bits, and UTF-8 no lone surrogate (the JSON columns escape one)."""
    t, s, p = rec.time, rec.scope, rec.provenance
    for name, v, optional in (("t_event", t.t_event, False), ("t_ingested", t.t_ingested, False),
                              ("valid_from", t.valid_from, True),
                              ("invalidated_at", t.invalidated_at, True)):
        if not (is_time(v) or (optional and v is None)):
            return "time_out_of_range", (f"field 'time.{name}' is out of range: a time is integer "
                                         "milliseconds in signed 64 bits")
    texts = {"id": rec.id, "kind": rec.kind, "content": rec.content}
    texts.update((f"entity_keys[{i}]", k) for i, k in enumerate(rec.entity_keys))
    ids = {"scope.org": s.org, "scope.agent": s.agent, "scope.user": s.user, "scope.session": s.session,
           "provenance.actor_id": p.actor_id, "provenance.session_id": p.session_id,
           "time.superseded_by": t.superseded_by, "embedding_version": rec.embedding_version}
    if rec.kind == Kind.LINK and rec.meta.get("target"):   # a row of the links table
        ids["meta.target"] = rec.meta["target"]
        texts["meta.link_type"] = rec.meta.get("link_type", LinkType.REFERS_TO)
    for name, v in texts.items():
        if not isinstance(v, str):
            return "unindexable_value", f"field {name!r} must be a string, not {type(v).__name__}"
    for name, v in ids.items():
        if not bindable(v):
            return "unindexable_value", (f"field {name!r} must be a string (or an integer of at most "
                                         f"64 bits), not {type(v).__name__}")
    joined = "".join(v for v in (*texts.values(), *ids.values()) if isinstance(v, str))
    if textnorm.lone_surrogate(joined) >= 0:
        return "lone_surrogate", "a stored string has a lone surrogate; send valid Unicode"
    return None


# The fields without which an op cannot be applied
_OP_NEEDS = {"tombstone": ("id",), "hard_delete": ("id",), "quarantine": ("id",), "supersede": ("old", "new")}


def _usable_op(op: dict) -> dict:
    """A logged op as every reader can apply it. delete([id]) logged an op
    whose target is a list: it names no record, and each fold and replay
    raised on it. It keeps its place in history (its seq) and does nothing.
    An op with only a bad time still applies: a delete must not be undone."""
    if not all(bindable(op.get(k)) for k in ("id", "old", "new")):
        _log.error("a logged %s op names no record (%s): it is ignored", op.get("op"),
                   ascii(op.get("id") or op.get("old") or op.get("new"))[:200])
        return {"op": "ignored", "seq": op.get("seq", 0)}
    bad = {k for k in ("at", "expires") if op.get(k) is not None and not is_time(op[k])}
    return {k: v for k, v in op.items() if k not in bad} if bad else op


def _frame_iter(data: bytes):
    i, n = 0, len(data)
    while i + 4 <= n:
        ln = int.from_bytes(data[i : i + 4], "big")
        if i + 4 + ln > n:
            break  # torn tail write; ignore
        yield data[i + 4 : i + 4 + ln]
        i += 4 + ln


def _frames_with_offsets(data: bytes):
    """Like _frame_iter but yields (end_offset, payload) so callers can
    truncate a log back to the last frame that parsed cleanly."""
    i, n = 0, len(data)
    while i + 4 <= n:
        ln = int.from_bytes(data[i : i + 4], "big")
        if i + 4 + ln > n:
            break
        end = i + 4 + ln
        yield end, data[i + 4 : end]
        i = end


def _zeros_end(data: bytes, start: int, stop: int) -> int:
    """Where the run of zero bytes at `start` ends."""
    return stop - len(data[start:stop].lstrip(b"\0"))


def _frame_end(data: bytes, at: int) -> int:
    """Where the length at `at` says that its frame ends."""
    return at + 4 + int.from_bytes(data[at : at + 4], "big")


def _chain(data: bytes, at: int = 0, most: int | None = None) -> tuple[list[tuple[int, int]], int]:
    """The (start, end) of the frames that the lengths alone give from `at`
    on, and where that stops: at the end of the log if all of them fit. (An
    empty frame is none that memd wrote.) Nothing is read, so one damaged
    length makes all that follows it garbage: see NamespaceStore._walk_wal."""
    out: list[tuple[int, int]] = []
    while at + 4 < len(data) and at + 4 < (end := _frame_end(data, at)) <= len(data) and len(out) != most:
        out.append((at, end))
        at = end
    return out, at


def _looks_sealed(blob: bytes) -> bool:
    """Whether bytes that do not read look like (a part of) a ciphertext:
    half of its bytes are above 0x7F, and none of the JSON that memd writes
    are. Zeros, which a power cut can leave, count for neither."""
    rest = blob.replace(b"\0", b"")[:4096]
    return len(rest) >= _SEALED_MIN and 8 * len(rest.translate(None, _ASCII)) > len(rest)


_ASCII = bytes(range(128))


def _plaintext(blob: bytes) -> bool:
    """A frame or segment written before encryption was on: plaintext JSON
    (JSONL), whose first line parses. A ciphertext starts with a random
    nonce; its first line parsing as JSON is not a real possibility, so this
    tells legacy plaintext from data under a key that is not the one in hand
    (see NamespaceStore._decrypt_frame)."""
    if blob[:1] != b"{":
        return False
    nl = blob.find(b"\n")
    try:
        json.loads(blob if nl == -1 else blob[:nl])
    except ValueError:  # JSONDecodeError and UnicodeDecodeError
        return False
    return True


# the "deadline" a hard delete held for a quarantined segment is tracked with
# (see NamespaceStore.compact): still pending, but never due again in this
# process - no fold can purge it before the segment reads again. An open
# re-reads its real deadline from the checkpoint header and tries once.
_HELD_FOR_QUARANTINE = 1 << 62


# ---------------------------------------------------------------------------
# One order for history.
#
# Every durable event takes the next manifest.seq: a WAL frame (one append
# batch) or an op (one per op). Recovery used to apply the whole ops log
# FIRST and the WAL records after it, so a record deleted - softly or hard -
# while still in the WAL was re-created by its own frame on the next open
# after a crash: an acked delete undone, and hard-deleted content served
# again. Frames also carried no seq; replay inferred one from position
# (wal_base_seq + index), which ignores the seqs ops consume, so a frame
# written after [frame, op, frame] + restart sat "below" the watermark and was
# never replayed. And a rotate - a partial fold that cannot see older
# segments - dropped every op whose target lived in one, so a cache wipe,
# a rebuild or a second node resurrected those records as well.
#
# Now: frames are stamped with their seq, ops keep theirs, and every consumer
# folds one merged, seq-ordered stream. A segment is a checkpoint: its copy
# of an id reflects every event at or below its fold_seq, so only events
# ABOVE that are applied to the id. Ops a rotate cannot retire travel in the
# new segment's header at their ORIGINAL seq, so their place in history
# never moves; only compaction, which rewrites every copy, retires them.

# The seq rides as an extra key on the frame's first record line, not as a
# header line: MemoryRecord.from_dict ignores unknown keys, so an older binary
# still reads a stamped WAL instead of taking the frame for a torn tail and
# truncating the log behind it (the format fence refuses such a downgrade
# outright now - see STORE_FORMAT).
_WAL_SEQ = b'{"_wal_seq":'


# ...and so does the offset up to which the log was fsynced when the frame was
# written (a log that is a local file only): proof that the bytes before it
# were durable, so a hole in them is damage and not a write a power cut tore
_WAL_SYNCED = b'"_wal_synced":'


def _wal_stamp(payload: bytes, seq: int) -> bytes:
    """Stamp a records_to_jsonl() payload with the frame's seq."""
    if not payload.startswith(b"{"):
        return payload
    return _WAL_SEQ + str(int(seq)).encode() + b"," + payload[1:]


def _wal_stamp_synced(stamped: bytes, synced: int | None) -> bytes:
    """Add the fsynced offset (see _WAL_SYNCED) behind a frame's seq."""
    if synced is None or not stamped.startswith(_WAL_SEQ):
        return stamped
    at = stamped.find(b",") + 1
    return stamped[:at] + _WAL_SYNCED + str(int(synced)).encode() + b"," + stamped[at:]


def _wal_synced(payload: bytes) -> int | None:
    """The fsynced offset a frame was stamped with; None without one."""
    at = payload.find(b",") + 1
    if not payload.startswith(_WAL_SEQ) or not payload.startswith(_WAL_SYNCED, at):
        return None
    at += len(_WAL_SYNCED)
    try:
        return int(payload[at:payload.find(b",", at)])
    except ValueError:
        return None


def _wal_seq(payload: bytes) -> int | None:
    """The seq a frame was stamped with; None for an unstamped (pre-0.2) frame."""
    if not payload.startswith(_WAL_SEQ):
        return None
    try:
        return int(payload[len(_WAL_SEQ):payload.find(b",", len(_WAL_SEQ))])
    except ValueError:
        return None


def _frame_seq(payload: bytes) -> int:
    """A format-2 frame's seq. Format 2 stamps every frame, so an unstamped
    one is format-1 residue its migration already folded: 0, below all."""
    s = _wal_seq(payload)
    return 0 if s is None else s


# Format-1 history (read once, by _migrate_legacy).
#
# An unstamped frame's seq has to be inferred. Filling the gaps the ops leave
# above wal_base_seq is exact only if no number was used twice - and the old
# counter did reuse them: it was persisted lazily and rebuilt from
# max(manifest.seq, ops) after a crash, so ops written after a crash took the
# numbers of frames written before it. Gap-filling [A, B | crash | del B, D,
# del D] (ops 1 and 3) put the frames at 2, 4 and 5, after their own
# tombstones, and resurrected B and D - which the old binary itself hid,
# because its live index had applied every event in real time.
#
# If nothing was reused, every event holds its own seq in (wal_base_seq,
# top], so events = top - wal_base_seq at most. More events than that, or two
# events on one seq, prove reuse: the frame/op interleaving is then unknown
# and the conservative reading is taken - every frame first (in log order),
# then every op (in seq order), so a delete, supersede or quarantine is never
# undone by a write that may have preceded it. When the counts do reconcile
# (a manifest.seq that an earlier open inflated can make them reconcile
# anyway), gap-filling is used, but an unstamped copy still may not undo an
# op on its id that it lands after unless its record was created after that
# op: a record ingested before its delete cannot be the re-add that follows it.
#
# Unless it is a RE-WRITE: the id already had a copy (in an older segment, or
# an earlier frame). A full-fidelity restore (`memd import memd`) writes the
# original id and t_ingested again, so its copy is ingested before the delete
# it undoes, and the rule above deleted it: the user put the record back and
# the upgrade took it away again. A re-write keeps the slot gap-filling gave
# it - its seq is the evidence that it follows the delete - unless some FIRST
# copy had to be held, which proves the gap-filled slots wrong: then every
# copy that landed after an op on its id is held.
#
# A hard delete op carries a deadline, not a time: its time is its
# tombstone's (every hard delete writes one first), so a re-add ingested after
# it keeps its slot too.


def _legacy_events(frames: list[tuple[int | None, list[MemoryRecord]]], ops: list[dict],
                   base: int, floor: int, prior: set[str] | frozenset = frozenset()
                   ) -> tuple[list[tuple[int, object]], str, int]:
    """Order a format-1 WAL (frames as (stamp or None, records), in log order)
    and its ops log into one stream for _fold_events -> (events, how, top).

    how is "exact", "guarded" (some copies were held before an op) or
    "conservative" (reuse proven); top is the highest seq the stream holds,
    at least `floor`. `prior`: ids an older segment already holds a copy of
    (a frame of one is a re-write). Seqs in the result only order it: fold it
    over an empty base."""
    op_seqs = [int(o.get("seq", 0)) for o in ops]
    stamps = [s for s, _ in frames if s is not None]
    used = op_seqs + stamps
    top = max([floor, base] + used)
    fits = (len(set(used)) == len(used) and all(s > base for s in used)
            and len(frames) + len(op_seqs) <= top - base)
    seqs: list[int] = []
    if fits:
        taken = set(used)
        gaps = (s for s in itertools.count(base + 1) if s not in taken)
        for s, _ in frames:
            s = next(gaps) if s is None else s
            if seqs and s <= seqs[-1]:
                fits = False  # a frame can never precede one written before it
                break
            seqs.append(s)
    if not fits:
        ordered = sorted(ops, key=lambda o: int(o.get("seq", 0)))
        return ([(0, recs) for _, recs in frames]
                + [(int(o.get("seq", 0)), o) for o in ordered]), "conservative", top
    stream = sorted([(s, 0, i, frames[i][1]) for i, s in enumerate(seqs)]
                    + [(s, 1, j, o) for j, (s, o) in enumerate(zip(op_seqs, ops))],
                    key=lambda e: (e[0], e[1]))
    events: list[tuple[int, object]] = []
    seen: dict[str, list[tuple[int, int | None]]] = {}  # id -> (event index, op time) so far
    held: dict[int, list[MemoryRecord]] = {}      # event index -> copies moved before it
    written: set[str] = set(prior)                # ids a copy was written for already
    rewrites: list[tuple[int, MemoryRecord, int]] = []  # (event index, copy, op index) kept
    for s, kind, i, ev in stream:
        if kind:
            rid, at = _op_target(ev), _op_at(ev)
            if at is None and ev.get("op") == "hard_delete":
                # its tombstone's time (written just before it)
                at = next((a for _, a in reversed(seen.get(rid, [])) if a is not None), None)
            seen.setdefault(rid, []).append((len(events), at))
            events.append((s, ev))
            continue
        if frames[i][0] is not None:  # stamped: its seq is a fact
            written.update(r.id for r in ev)
            events.append((s, ev))
            continue
        keep = []
        for r in ev:
            at = next((pos for pos, t in seen.get(r.id, ())
                       if t is None or t >= r.time.t_ingested), None)
            if at is None:
                keep.append(r)
            elif r.id in written:  # a re-write: its slot says it follows the op
                keep.append(r)
                rewrites.append((len(events), r, at))
            else:
                held.setdefault(at, []).append(r)
        written.update(r.id for r in ev)
        events.append((s, keep))
    if held:
        # a first copy landed after an op on its id: the slots are wrong, so
        # no re-write's slot proves anything either
        for pos, r, at in rewrites:
            copies = events[pos][1]
            del copies[next(k for k, c in enumerate(copies) if c is r)]
            held.setdefault(at, []).append(r)
    if not held:
        return events, "exact", top
    out: list[tuple[int, object]] = []
    for pos, (s, ev) in enumerate(events):
        if pos in held:
            out.append((s, held[pos]))
        out.append((s, ev))
    return out, "guarded", top


def _op_batch(op: dict) -> tuple[int, int]:
    """The first and the last seq of the append that wrote a logged op."""
    b = op.get("batch")
    return (int(b[0]), int(b[1])) if isinstance(b, list) and len(b) >= 2 else (op["seq"], op["seq"])


def _op_target(op: dict) -> str | None:
    return op.get("id") or op.get("old")


def _op_at(op: dict) -> int | None:
    try:
        return int(op["at"])
    except (KeyError, TypeError, ValueError):
        return None


def _merge_events(
    ops: list[dict], frames: list[tuple[int, list[MemoryRecord]]], after: int = 0
) -> list[tuple[int, object]]:
    """ops (dicts) and WAL frames (record lists) past `after`, as one
    seq-ordered stream. An op can be on disk twice - carried in a segment
    header and left in an ops log a crash did not delete - and counts once."""
    seen: set[int] = set()
    out: list[tuple[int, int, object]] = []
    for op in ops:
        s = int(op.get("seq", 0))
        if s <= after or s in seen:
            continue
        seen.add(s)
        out.append((s, 1, op))
    out.extend((s, 0, recs) for s, recs in frames if s > after)
    out.sort(key=lambda e: (e[0], e[1]))
    return [(s, ev) for s, _, ev in out]


def _fold_events(
    base: dict[str, tuple[MemoryRecord, int]], events: list[tuple[int, object]], now: int, force: bool
) -> tuple[list[MemoryRecord], list[dict], list[str], list[dict], dict[str, int]]:
    """Fold seq-ordered events over segment checkpoints into record state
    (NamespaceStore._replay_into_index applies the same order to the index).

    base maps id -> (record, seq its copy reflects - normally the fold_seq of
    the newest segment holding it).

    Returns (live_records, pending_ops, unquarantined_ids, folded_ops,
    deferred). Pending ops are not-yet-due hard deletes; they must survive
    folds so the forced-compaction deadline stays enforceable. Their
    target's bytes may stay until then: deferred maps such a kept id to the
    hard delete's seq, and the segment must record that its copy PRECEDES it
    (see _segment_blob) or replay would serve it again. unquarantined_ids
    reports records whose quarantine expired during this fold - callers must
    clear the index flag so decay actually restores visibility."""
    state = {rid: rec for rid, (rec, _) in base.items()}
    held = {rid: fold for rid, (_, fold) in base.items()}
    pending: list[dict] = []
    folded: list[dict] = []
    deferred: dict[str, int] = {}
    unquarantined: list[str] = []
    for seq, ev in events:
        if not isinstance(ev, dict):
            for r in ev:
                if held.get(r.id, -1) < seq:
                    state[r.id] = r
                    deferred.pop(r.id, None)  # a re-add is not under the delete
            continue
        op = ev
        folded.append(op)
        kind = op.get("op")
        rid = _op_target(op)
        due = force or op.get("deadline", 0) <= now
        if kind == "hard_delete" and not due:
            pending.append(op)
        if held.get(rid, -1) >= seq:
            continue  # the checkpoint's copy of this id already reflects it
        target = state.get(rid)
        if kind == "hard_delete":
            # at its place in history, so a LATER re-add survives
            if due:
                state.pop(rid, None)
                deferred.pop(rid, None)
            elif target is not None:
                deferred[rid] = seq
        elif kind == "tombstone" and target is not None:
            target.deleted = True
            if target.time.invalidated_at is None:
                target.time.invalidated_at = op.get("at", now)
        elif kind == "supersede" and target is not None and op.get("new") != op.get("old"):
            # self-supersede would brick the record into invisibility
            target.time.invalidated_at = op.get("at", now)
            target.time.superseded_by = op.get("new")
        elif kind == "quarantine" and target is not None:
            if op.get("flag", True):
                target.meta["quarantined"] = True
                if op.get("expires"):
                    target.meta["quarantine_expires"] = op["expires"]
            else:
                target.meta.pop("quarantined", None)
                target.meta.pop("quarantine_expires", None)
    kept: list[MemoryRecord] = []
    for r in state.values():
        if r.deleted:
            continue
        qexp = r.meta.get("quarantine_expires")
        if not _is_expiry(qexp):
            # a caller's meta, logged by a build without the write check:
            # comparing it raised, so nothing folded or purged again. No
            # expiry: a record in quarantine stays there
            r.meta.pop("quarantine_expires")
        elif qexp is not None and qexp <= now:
            r.meta.pop("quarantined", None)
            r.meta.pop("quarantine_expires", None)
            r.meta["quarantine_expired"] = True
            unquarantined.append(r.id)
        kept.append(r)
    kept_ids = {r.id for r in kept}
    return kept, pending, unquarantined, folded, {k: v for k, v in deferred.items() if k in kept_ids}


def _carry_forward(folded: list[dict], kept: list[MemoryRecord]) -> list[dict]:
    """Ops a ROTATE must keep: it folds only the current WAL, so an op whose
    target is not in its output may still apply to a copy in an older
    segment. Hard deletes always stay - the older bytes must be purged by the
    deadline, and only compaction rewrites them."""
    kept_ids = {r.id for r in kept}
    return [op for op in folded
            if op.get("op") == "hard_delete"
            or (op.get("op") in ("tombstone", "supersede", "quarantine")
                and _op_target(op) not in kept_ids)]


def _held(rid: str, fold: int, before: dict[str, int]) -> int:
    """The seq a segment's copy of rid reflects: its fold, or - for a copy a
    not-yet-due hard delete kept - just before that delete."""
    return min(fold, before[rid] - 1) if rid in before else fold


def _rotated_after(seg: dict, ts: int) -> bool:
    """A format-1 segment a ROTATE wrote after `ts` (ms; its name is a ULID).
    A rotate folded the WAL and applied the ops log to it, so a copy of a
    record deleted before it is in its output only if it was written again
    after that delete. A compaction (or an adopted orphan) rewrote older
    segments' copies, so it proves nothing."""
    name = str(seg.get("name", ""))
    if not name.startswith("seg-") or seg.get("reason") in ("compact", "orphan-adopted", "migrate"):
        return False
    try:
        return ulid_ts_ms(name[4:]) > ts
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Single-writer enforcement.
#
# StorageEngine assumed it was the only process on a data root: no lock, no
# lease, no leader. Every process kept its OWN in-RAM Manifest and blindly
# put() it, and LocalLogWriter held a long-lived fd on a wal that another
# process's rotate/compact unlinks. Two processes on one root (uvicorn
# --workers 2, two container replicas on one volume - the obvious deployment
# shape) silently DESTROY acked data: a writer's
# appends go to an unlinked inode while its manifest put() erases the other
# process's segment reference, leaving an unreachable orphan that
# _adopt_orphan_segments refuses because its fold_seq reads 0.
#
# Until a real multi-writer protocol exists (CAS on the manifest + a lease),
# the honest behaviour is to refuse the second opener - in another process AND
# in this one. The lock used to be refcounted per process, on the belief that
# the in-process locks covered a second opener: they do not. Two Memory
# objects on one root have an engine, a manifest, a seq counter and a WAL
# handle EACH, so one's fold unlinked the log the other went on appending -
# and acking - to. With forwarding on, the second Memory sends its calls to
# the first one's endpoint, as a second process does. Set
# MEMD_ALLOW_MULTI_PROCESS=1 to opt out (and accept the data-loss risk
# documented above).
#
# A fork copies all of it: the lock's descriptor, the manifest, the WAL
# handle - a second writer nothing refuses. So the child closes the inherited
# lock descriptors (_after_fork_in_child), and every store and engine opened
# before the fork refuses to work in it (ForkedProcessError).

_OWNER_FDS: dict[int, str] = {}   # the fd holding a flock -> its lock path
# re-entrant: a store dropped without a close releases its lock from the
# garbage collector (NamespaceStore._owner_guard), which may run inside it
_OWNER_LOCK = threading.RLock()
# fds of the cache locks held (_lock_cache), for a forked child to close
_CACHE_LOCK_FDS: set[int] = set()
_LIVE_STORES: "weakref.WeakSet[NamespaceStore]" = weakref.WeakSet()
_INHERITED: list = []   # (a forked child) the parent's stores: never finalized here


class ForkedProcessError(RuntimeError):
    """This Memory (or storage engine) was opened before a fork and is used
    in the child process. memd applied nothing. Open a new Memory in the
    child: it forwards to the parent while the parent holds the namespace."""


def refuse_after_fork(pid: int) -> None:
    """Raise ForkedProcessError unless this is still the process `pid`."""
    if pid != os.getpid():
        raise ForkedProcessError(
            f"this Memory was opened in process {pid}, before a fork, and cannot be used in the "
            f"child (process {os.getpid()}): both would write one log and destroy each other's "
            "acknowledged writes. Open a new Memory after the fork")


def _after_fork_in_child() -> None:
    """Let go of the parent's locks without releasing them. close() drops
    this process's reference to the shared open file only; an explicit
    LOCK_UN - or emptying the file, as _release_owner does - would act on the
    parent's own lock. Kept open, they would hold the namespaces after the
    parent is gone, for as long as the child lives."""
    global _OWNER_LOCK
    # a finalized store would close SQLite connections the parent still uses
    _INHERITED.extend(list(_LIVE_STORES))
    for fd in [*_OWNER_FDS, *_CACHE_LOCK_FDS]:
        with contextlib.suppress(OSError):
            os.close(fd)
    _OWNER_FDS.clear()
    _CACHE_LOCK_FDS.clear()
    _OWNER_LOCK = threading.RLock()
    # another thread of the parent may have held it at the fork: nothing in
    # the child would ever release it
    METRICS._lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    # held across the fork, so no fd is open but not yet recorded in the child
    os.register_at_fork(before=lambda: _OWNER_LOCK.acquire(),
                        after_in_parent=lambda: _OWNER_LOCK.release(),
                        after_in_child=_after_fork_in_child)


class NamespaceBusyError(RuntimeError):
    """Another writer - another OS process, or another `Memory` in this one -
    already holds this namespace.

    With write forwarding on (the default), a `Memory` sends the call to
    that writer instead. You get this error when forwarding is off, or
    as `ForwardingError` when no writer accepts the forwarded call. In
    both cases, memd applied nothing."""


class NamespaceClosedError(RuntimeError):
    """A write to a namespace store that was closed (or evicted) meanwhile:
    refused before anything was written. Open the namespace again."""


def owner_lock_path(root: str, ns: str) -> str:
    """The lock file a process holds while it writes `ns` on a local data
    root (`root` is the LocalObjectStore's root)."""
    return os.path.join(root, "ns", ns.replace("/", "__"), ".owner")


def read_owner_lock(lock_path: str) -> str | None:
    """Who holds a local namespace lock, as its holder wrote it into the
    file (see _acquire_owner): None when there is no file, "" when nobody
    holds it (a holder empties it as it releases it) or a new holder has
    not written it yet."""
    try:
        with open(lock_path, "rb") as f:
            return f.read(4096).decode("utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def _still_guards(fd: int, lock_path: str) -> bool:
    """The file `fd` has locked is the one at `lock_path`. False once the
    data directory was deleted (and perhaps created again): the lock then
    guards a file no other opener will ever see."""
    try:
        held = os.fstat(fd)
    except OSError:
        return False
    try:
        cur = os.stat(lock_path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True   # cannot tell: the lock is not given up on a guess
    return (held.st_dev, held.st_ino) == (cur.st_dev, cur.st_ino)


def _acquire_owner(lock_path: str, holder: str | None = None) -> int | None:
    """Exclusive advisory lock: one holder per lock file, whatever the
    process. Returns the fd that holds it, for _release_owner (None: no
    flock on this platform). It writes `holder` (default: the pid) into the
    file: whoever finds the namespace busy reads it there to reach its
    writer (memd.engine.forward)."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    with _OWNER_LOCK:
        while True:
            # (where flock is emulated with POSIX locks - NFS - it does not
            # refuse a second fd of this process, and closing that fd would
            # drop the first one's lock: so ask before opening the file)
            busy = any(path == lock_path and _still_guards(fd, path)
                       for fd, path in _OWNER_FDS.items())
            if not busy:
                make_dirs(os.path.dirname(lock_path))
                fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        busy = True
                    else:
                        if _still_guards(fd, lock_path):
                            os.ftruncate(fd, 0)
                            os.write(fd, (holder or str(os.getpid())).encode())
                            _OWNER_FDS[fd] = lock_path
                            return fd
                except BaseException:
                    # (a full disk) an fd nothing tracks would keep the lock
                    # until this process ends
                    os.close(fd)
                    raise
                os.close(fd)
            if busy:
                raise NamespaceBusyError(
                    "namespace is already open in another process, or in another Memory of this "
                    f"process (lock: {lock_path}). "
                    "memd has one writer per namespace: a second writer silently "
                    "destroys acked data. With forwarding on (the default, "
                    "MEMD_FORWARDING=auto), a Memory sends its calls to that writer. "
                    "MEMD_ALLOW_MULTI_PROCESS=1 turns this check off, for recovery "
                    "tools only.") from None
            # the file was deleted between the open and the lock: take the new one


def _release_owner(fd: int | None, guard: "weakref.finalize | None" = None) -> None:
    """Release the lock `fd` holds. By fd, not by path: the path may name
    the lock file of another store by now (a data directory created again).

    A Ctrl-C in here leaves the lock either held, for the next call to
    release, or released. `guard`: the finalizer that owns `fd`, spent
    together with it. Once it is, the number may be another lock's fd, and
    this does nothing."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover
        return
    with _OWNER_LOCK:
        if fd is None or fd not in _OWNER_FDS or (guard is not None and not guard.alive):
            return
        try:
            try:
                # emptied while still held: a released namespace names no holder
                # (whose address another process would otherwise try to reach)
                os.ftruncate(fd, 0)
            except OSError:
                pass
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            try:
                os.close(fd)   # (drops the lock too)
            finally:
                try:
                    _OWNER_FDS.pop(fd, None)
                finally:
                    if guard is not None:
                        guard.detach()


# how often (s) a node with leases re-checks the local caches of namespaces
# it does not have open for one another node has taken over since (see
# StorageEngine.sweep_stale_caches); MEMD_CACHE_SWEEP_S, 0 = never
DEFAULT_CACHE_SWEEP_S = 300.0
# the files and directories of one namespace's local derived caches
_CACHE_SUFFIXES = (".sqlite", ".tantivy", ".usearch")


def _cache_lock_path(cache_dir: str, ns: str) -> str:
    """The namespace's cache lock file (see _lock_cache), beside its caches."""
    return os.path.join(cache_dir, f"{ns.replace('/', '__')}.lock")


def _lock_cache(path: str, *, exclusive: bool) -> int | None:
    """Take a namespace's cache lock: SHARED - waiting for it - by every
    process (or engine) for as long as it has the namespace's caches open
    (NamespaceStore), EXCLUSIVE - never waiting - by whatever decides to
    delete them (_drop_if_superseded, a destroy). Several processes may share
    one cache directory: a sweep that checked the caches were unused and
    then deleted them raced a process opening them in between, which lost
    its live files. Under the exclusive lock nothing opens them meanwhile.

    Returns the fd holding the lock (closing it releases it); None when the
    exclusive lock is held elsewhere; -1 when there is no flock here (non-
    POSIX, or a filesystem without it) - the caller goes on unguarded."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX
        return -1
    mode = fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_SH
    while True:
        try:
            with _OWNER_LOCK:
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
                _CACHE_LOCK_FDS.add(fd)
        except OSError:
            return -1
        try:
            fcntl.flock(fd, mode)
        except BlockingIOError:
            _close_cache_lock(fd)
            return None
        except OSError:
            _close_cache_lock(fd)
            return -1
        # the holder before us may have dropped the caches and this file
        # with them: a lock on a deleted file guards nothing - take the new one
        try:
            st, cur = os.fstat(fd), os.stat(path)
            if (st.st_dev, st.st_ino) == (cur.st_dev, cur.st_ino):
                return fd
        except FileNotFoundError:
            pass
        _close_cache_lock(fd)


def _close_cache_lock(fd: int) -> None:
    with _OWNER_LOCK:
        try:
            os.close(fd)   # first: a Ctrl-C between the two must not keep the lock
        finally:
            _CACHE_LOCK_FDS.discard(fd)


def _unlock_cache(fd: int | None, path: str | None = None) -> None:
    """Release a lock _lock_cache took; `path`: delete the lock file first
    (the caches it guarded are gone - only while holding it exclusively)."""
    if fd is None or fd < 0:
        return
    try:
        if path is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
    finally:
        _close_cache_lock(fd)


def _drop_cache_files(cache_dir: str, ns: str, *, if_unused: bool = False) -> bool:
    """Delete namespace `ns`'s local derived caches - the SQLite index with
    its -wal/-shm (and the image of a snapshot install a crash interrupted),
    the tantivy copy, and the ANN sidecar's files, whose handed-off final
    save is cancelled (a write in flight waited for) first. Nothing of the
    namespace may be open in this process. `if_unused`: keep them all while
    another process has the index open (a cache directory shared by
    several processes - each serving from the same files): the caller holds
    the namespace's cache lock exclusively (_lock_cache), which every
    process holds shared while it has them open, and this SQLite check
    also catches a process that does not take it (an older build). True if
    anything was deleted."""
    from memd.index import ann_usearch

    base = os.path.join(cache_dir, ns.replace("/", "__"))
    if if_unused and os.path.exists(base + ".sqlite") and not _unused_elsewhere(base + ".sqlite"):
        return False
    found = False
    for p in (base + ".sqlite", base + ".sqlite-wal", base + ".sqlite-shm",
              base + ".sqlite.incoming"):
        try:
            os.unlink(p)
            found = True
        except FileNotFoundError:
            pass
    ann_usearch.settle(base + ".usearch", cancel=True)
    for d in (base + ".tantivy", base + ".usearch"):
        if os.path.isdir(d):
            found = True
            shutil.rmtree(d, ignore_errors=True)
    if found:
        sync_dir(cache_dir)   # a destroyed namespace's text must not come back
    return found


def _unlink_index(path: str) -> None:
    """Delete an index file with its -wal and -shm, durably: the new file
    that takes the name gets a new -wal, and after a power cut that one must
    never be found beside the old file."""
    for suffix in ("", "-wal", "-shm"):
        try:
            os.unlink(path + suffix)
        except FileNotFoundError:
            pass
    sync_dir(os.path.dirname(path))


def _cache_left(cache_dir: str, ns: str) -> bool:
    """Any of namespace `ns`'s cache files or directories is still there."""
    base = os.path.join(cache_dir, ns.replace("/", "__"))
    return any(os.path.exists(base + suffix) for suffix in _CACHE_SUFFIXES)


def _existing_db_uri(path: str) -> str:
    """An SQLite URI that opens `path` read-write but never creates it."""
    from urllib.parse import quote

    return f"file:{quote(os.path.abspath(path))}?mode=rw"


def _unused_elsewhere(path: str) -> bool:
    """No other process has the SQLite file at `path` open: only the sole
    connection may take a database out of WAL mode (the file is deleted
    next, so the change does not matter). False when that cannot be told."""
    import sqlite3

    try:
        con = sqlite3.connect(_existing_db_uri(path), uri=True, timeout=0)
        try:
            con.execute("PRAGMA busy_timeout=0")
            mode = con.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return False
    return str(mode).lower() == "delete"


def _cache_lineages(path: str) -> tuple[str, str] | None:
    """(lineage, lineage_pending) a closed index cache was stamped with (see
    NamespaceStore._stale_cache); None when it cannot be read."""
    import sqlite3

    try:
        con = sqlite3.connect(_existing_db_uri(path), uri=True, timeout=1.0)
        try:
            meta = dict(con.execute(
                "SELECT k, v FROM meta WHERE k IN ('lineage', 'lineage_pending')").fetchall())
        finally:
            con.close()
    except sqlite3.Error:
        return None
    return str(meta.get("lineage") or ""), str(meta.get("lineage_pending") or "")


def _sweep_dead_replica_dirs(root: str) -> list[str]:
    """Delete the replica caches (see memd.storage.replica) of engines that
    are gone: each engine holds `<root>/<incarnation>.lock` exclusively for
    as long as it lives, so a lock that can be taken is a dead one - its
    directory (plaintext record text) goes, then the lock file. A
    directory without a lock file is residue too. Returns what was deleted."""
    gone = []
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return gone
    for fn in names:
        path = os.path.join(root, fn)
        if fn.endswith(".lock"):
            fd = _lock_cache(path, exclusive=True)
            if fd is None or fd < 0:
                continue          # alive (or no flock here: never guess)
            shutil.rmtree(path[:-len(".lock")], ignore_errors=True)
            _unlock_cache(fd, path)
            gone.append(fn[:-len(".lock")])
        elif os.path.isdir(path) and not os.path.exists(path + ".lock"):
            shutil.rmtree(path, ignore_errors=True)
            gone.append(fn)
    return gone


class NamespaceStore:
    """One namespace: WAL + segments + ops + derived index.

    SINGLE WRITER per data root - see _acquire_owner above.
    """

    _PREVIEW = False  # a _MigrationPreview: plans, never writes, stays quiet
    # a read replica (memd.storage.replica.ReplicaStore): no
    # lease, no lineage, and every path below that writes or deletes an
    # object refuses (_refuse_if_read_only) - beside the read-only store and
    # key envelope a replica is handed, which refuse the same at the bottom
    read_only = False
    # key custody (see _verify_key); class defaults for _MigrationPreview,
    # which never runs _open
    _key_ok = False
    _key_proven = False
    # ...and for a replica (see _proven_durable, _cut_log_back)
    _proven: dict[str, int] = {}
    _log_cuts: dict[str, int] = {}

    def __init__(
        self,
        namespace: str,
        store: ObjectStore,
        cache_dir: str,
        envelope: KeyEnvelope | None = None,
        wal_rotate_bytes: int = DEFAULT_WAL_ROTATE_BYTES,
        wal_rotate_frames: int = DEFAULT_WAL_ROTATE_FRAMES,
        lexical: dict | None = None,
        vector_index: dict | None = None,
    ):
        self._pid = os.getpid()   # see refuse_after_fork
        _LIVE_STORES.add(self)
        self.namespace = namespace
        # {"mode": "flat"|"auto"|"usearch", ...} - see ann_usearch.vector_index_config
        self._vector_cfg = dict(vector_index or {})
        self.store = store
        self.envelope = envelope or NullKeyEnvelope()
        self.wal_rotate_bytes = wal_rotate_bytes
        # On a store with no persistent log handle - i.e. an object store -
        # every WAL frame is its own OBJECT, so the meaningful bound on replay
        # is the frame COUNT, not the byte size. Rotating on bytes alone let a
        # 2000-record namespace accumulate 2000 objects, and cold open then
        # issued 2002 GetObject calls and took 8.4s against a 1.5s SLO. Bytes
        # were never the cost on that backend; round trips were.
        self.wal_rotate_frames = int(wal_rotate_frames)
        self._wal_frames = 0
        self.prefix = f"ns/{namespace}"
        self.wal_key = f"{self.prefix}/wal"
        self.ops_key = f"{self.prefix}/ops"
        self.manifest_key = f"{self.prefix}/manifest.json"
        # Claim the namespace before touching any of its state.
        #
        # Backend-aware on purpose: `flock` cannot see another MACHINE, so on a
        # remote store it protects nothing. A store that knows how to lease
        # ownership (see S3ObjectStore.try_acquire_owner) gets asked; only the
        # local filesystem falls back to flock. Without this the pass-17
        # single-writer protection would silently evaporate the moment anyone
        # pointed memd at S3 - which is exactly the deployment where two
        # writers are most likely.
        self._owner_path = None
        self._owner_fd = None      # the fd that holds the lock at _owner_path
        self._owner_file = None    # (device, inode) of the file _owner_fd has open
        self._owner_guard = None   # releases _owner_fd, once
        self._owner_lease = None
        # the manifest's version as this process last read or wrote it: every
        # manifest write is a compare-and-swap on it (see _persist_manifest)
        self._manifest_ver: str | None = None
        self._took_over = False   # this open reclaimed a stale lease
        self._takeover_done = False  # ...and completed its fence + manifest claim
        self._lost = False        # a conditional write failed: ownership lost
        if not os.environ.get("MEMD_ALLOW_MULTI_PROCESS") and not self.read_only:
            leaser = getattr(store, "try_acquire_owner", None)
            if callable(leaser):
                holder = (getattr(store, "lease_holder", None)
                          or f"{socket.gethostname()}:{os.getpid()}")
                # (a store object two engines share: its own lease reads as a
                # refresh, not as busy)
                holds = getattr(store, "holds_lease", None)
                if (callable(holds) and holds(namespace)) or not leaser(namespace, holder):
                    raise NamespaceBusyError(
                        f"namespace {namespace!r} is leased by another writer. "
                        "memd has one writer per namespace: a second writer "
                        "silently destroys acked data. With forwarding on (the "
                        "default, MEMD_FORWARDING=auto), a Memory sends its calls "
                        "to that writer. MEMD_ALLOW_MULTI_PROCESS=1 turns this "
                        "check off, for recovery tools only.")
                self._owner_lease = namespace
                taker = getattr(store, "took_over", None)
                # a takeover's fence and manifest claim run in _open, after
                # the manifest's part high-water marks are known
                self._took_over = bool(callable(taker) and taker(namespace))
            else:
                root = getattr(store, "root", None)
                if root:
                    lock_path = owner_lock_path(root, namespace)
                    fd = _acquire_owner(lock_path, getattr(store, "lease_holder", None))
                    if fd is not None:
                        self._owner_path, self._owner_fd = lock_path, fd
                        # also when this store is dropped without a close: no
                        # one else could release the lock, and it is not
                        # shared with the store that replaces it
                        self._owner_guard = weakref.finalize(self, _release_owner, fd)
                        self._owner_guard.atexit = False
                        st = os.fstat(fd)
                        self._owner_file = (st.st_dev, st.st_ino)
        safe = namespace.replace("/", "__")
        self._cache_lock = None
        # held shared until the index is closed (_close_index): a sweep -
        # this process's or another's sharing the cache directory - deletes
        # the caches only under it exclusively (see _lock_cache)
        try:
            os.makedirs(cache_dir, exist_ok=True)
            self._cache_lock = _lock_cache(_cache_lock_path(cache_dir, namespace), exclusive=False)
            self.index = self._new_index(os.path.join(cache_dir, f"{safe}.sqlite"))
        except BaseException:
            # (a full disk) keep neither lock: this namespace was not opened
            self._release_cache_lock()
            self._release_ownership(clean=not self._took_over)
            raise
        self._lock = threading.RLock()
        self._wlock = threading.Lock()      # serializes WAL writes
        self._sync_lock = threading.Lock()  # one fsync in flight at a time
        self._sync_busy = False
        self._synced_pos = 0
        self._wal_writer = None
        self._written_pos = 0
        self._log_gen = 0  # bumped on rotate: old-log offsets become void
        # log generation -> (the offset its last good fsync covered, the error
        # of the fsync that failed): bytes past it were never confirmed
        # durable, and no waiter for them may be acked (see _confirmed)
        self._sync_failures: dict[int, tuple[int, OSError]] = {}
        # an fsync of the current WAL failed: it is folded into a segment
        # before it takes another frame (see _heal_wal)
        self._wal_suspect = False
        # log key -> its last good end, while a failed append's bytes are
        # still behind it: nothing is appended before they are cut off
        self._log_cuts: dict[str, int] = {}
        self.manifest = Manifest()
        self._manifest_dirty = False
        # self.manifest holds changes no successful commit confirmed yet: it
        # must not decide what is garbage (see _persist_manifest)
        self._uncommitted = False
        self._manifest_tried: set[str] = set()   # versions of commits that raised
        # what a compaction replaced and has not deleted yet (object keys), and
        # whether a purge is among it: a compaction whose commit or deletes
        # raised leaves both to the next one, whose own segment list no longer
        # names them
        self._unswept: set[str] = set()
        self._purge_owed = False
        self._evicted = False
        self._closed = False
        # close() let go of the namespace: it may be another writer's by now.
        # Set last, so a close interrupted before that can be called again
        self._released = False
        self._close_mutex = threading.RLock()
        # scheduled physical purges: [(record_id, deadline_ms)] + id set - the
        # hard-delete deadline is only a guarantee if something can SEE when
        # it comes due without rescanning the whole ops log. The set keeps
        # tracking idempotent (a rotate replaying an op must not double-count).
        self._pending_hard: list[tuple[str, int]] = []
        self._pending_hard_ids: set[str] = set()
        self._rotating = False  # re-entrancy guard for rotate-inside-append_ops
        # the seq of the first durable event the index failed to apply (None:
        # it has applied every one) - see _apply_durable / _index_mark
        self._index_owed: int | None = None
        # automatic maintenance (maintain_rotate / maintain_compact) that
        # raised and has not succeeded since - surfaced by stats(), status()
        # and /health - and when it may run again (monotonic; see
        # _maintenance_failed)
        self._maint_failure: dict | None = None
        self._maint_retry_at = 0.0
        # the WAL frames and segments the last export left out (_visible_records)
        self.last_export_skipped: list[dict] = []
        # purge scrubs of this index in progress - a compaction's (outside the
        # namespace lock), or one an open left to finish in the background
        # (_scrub_in_background): the LRU does not evict the namespace
        # meanwhile (see StorageEngine._evict_locked)
        self._scrubs = 0
        self._scrubs_lock = threading.Lock()
        self._scrub_thread: threading.Thread | None = None
        self._replayed_at_open = False
        self._installed_vec: tuple | None = None  # (index snapshot, its vec_uid, vec_wm) installed at open
        self._migrated_t0: float | None = None  # set by a migrating open (progress log)
        self.segments_collected = 0
        self.snapshots_collected = 0
        self._collected: list[dict] = []
        self._defer_notes = False  # collections audited later (see _collect_garbage_now)
        self._audit_sink = None  # set by StorageEngine once the store is open
        # the key in hand is proven to be this data's (or nothing encrypted
        # exists yet): only then is its fingerprint stamped (_persist_manifest)
        self._key_ok = False
        # ...and PROVEN: the manifest's key check matched, or a ciphertext of
        # this namespace authenticated under it. A complete frame that then
        # does not decrypt is damage, not a wrong key (_frame_refusal).
        self._key_proven = False
        # the logs as this open first read them (_open_blob)
        self._open_blobs: dict[str, bytes] = {}
        try:
            if (self.envelope.enabled and getattr(self.envelope, "prefetch_at_open", False)
                    and not self.read_only):
                # a remote key provider resolves the data key BEFORE the
                # manifest is touched: a namespace whose key is held elsewhere
                # then fails here, cleanly, instead of mid-replay (and a new
                # namespace mints its key while it still has no data). Whether
                # it is the RIGHT key is settled by _open (_verify_key): a
                # wrapped key that unwraps but is another deployment's is
                # refused there, before anything is read or written.
                self.envelope.data_key(namespace)
            self._open()
        except BaseException:
            # A refused open (KeyCustodyError, a newer store format) keeps
            # nothing: not the index handle, not the namespace's lock or
            # lease - it must open again, here or elsewhere, once the cause
            # is fixed (the right keys restored). Never keep a lease
            # (heartbeating forever) on a namespace this process failed to
            # open - another node could serve it. But say HOW it ended: a
            # takeover that did not complete its fence and manifest claim is
            # not a clean close (the paused holder it took over from may
            # still resume), so the next holder must fence again; a namespace
            # that does not exist keeps no lease object.
            try:
                self.index.close()
            except Exception:
                pass
            self._release_cache_lock()
            if self._took_over and not self._takeover_done:
                self._release_ownership(clean=False)
            else:
                try:
                    exists = self.store.exists(self.manifest_key)
                except Exception:
                    exists = True
                self._release_ownership(discard=not exists)
            raise
        self._attach_lexical(lexical)

    def _fence_previous_writer(self) -> None:
        """Storage-side fence after reclaiming a stale lease.

        The previous holder may be STALLED, not dead - a GC pause, a frozen
        VM - with an append already past its lease check. Its next part number
        on each append log is the one after the last part it wrote, so taking
        that number first (an empty part, conditional create) makes its
        resumed append fail loudly with a conflict instead of landing in our
        log unseen: its write is never acked. Done BEFORE replay, so anything
        it wrote earlier is replayed. The logs other than these three are
        written only under rotate/compact, whose commit point (the manifest
        PUT) is fence-checked."""
        # The lease acquisition dropped this process's cached counters, and
        # _apply_log_floors raised them to the manifest's high-water marks,
        # so the fence part lands on the next slot ABOVE every existing part.
        # A conflict means a part appeared at that slot since the LIST - the
        # paused holder's own append landing first: it is in the log (replay
        # reads it) and the fence moves to the next slot, which is that
        # holder's next number. Retried a bounded number of times; a holder
        # that keeps appending past its lease is refused (NamespaceBusyError),
        # and the aborted takeover is released as NOT clean (see __init__).
        self._refuse_if_read_only("a takeover fence")
        for key in self._log_keys().values():
            for attempt in range(16):
                try:
                    self.store.append(key, b"")
                    break
                except RuntimeError as ex:
                    if "append conflict" not in str(ex) or attempt == 15:
                        raise NamespaceBusyError(
                            f"namespace {self.namespace!r}: the previous writer is still "
                            "appending after losing its lease; retry shortly") from ex
        METRICS.inc("memd_ns_takeover_fences_total",
                    help="namespaces taken over from a stale lease (append logs fenced)")

    def _log_keys(self) -> dict[str, str]:
        return {"wal": self.wal_key, "ops": self.ops_key, "audit": f"{self.prefix}/audit"}

    def _refuse_if_read_only(self, what: str) -> None:
        if self.read_only:
            raise ReadOnlyError(
                f"namespace {self.namespace!r} is open read-only (a read replica): {what} is "
                "refused - a replica takes no lease and never writes or deletes an object. "
                "Write through the namespace's writer")

    def _apply_log_floors(self) -> None:
        setf = getattr(self.store, "set_log_floor", None)
        if callable(setf):
            for name, key in self._log_keys().items():
                setf(key, int(self.manifest.log_hw.get(name, 0)))

    def lease_lost(self) -> bool:
        """This store was opened under a lease the process no longer holds
        (fenced after another node reclaimed it) - or under a local lock file
        that was deleted, with its data directory: what is at that path now
        is another store's, and this one must neither write nor collect it."""
        if self._owner_fd is not None:
            # Asked twice per write. An open file keeps its device and inode
            # number, so the lock file's own were read once; only an answer
            # that is not a plain "still there" asks _still_guards().
            try:
                cur = os.stat(self._owner_path)
                if (cur.st_dev, cur.st_ino) == self._owner_file:
                    return False
            except OSError:
                pass
            return not _still_guards(self._owner_fd, self._owner_path)
        if self._owner_lease is None:
            return False
        holds = getattr(self.store, "holds_lease", None)
        return callable(holds) and not holds(self.namespace)

    def _attach_lexical(self, lexical: dict | None) -> None:
        """Optional tantivy accelerator for the bm25 lane (derived, local,
        rebuildable - see memd.index.tantivy_lexical). Attached AFTER replay:
        rows replayed without it may have changed under an old index, so any
        replay at open rebuilds it. It must never stop a namespace opening."""
        path = os.path.splitext(self.index.path)[0] + ".tantivy"
        if not lexical or lexical.get("backend") != "tantivy":
            # opened without it: rows changed now would be missing from an
            # index kept around, and an operator who turned it off should not
            # keep a second copy of the text on disk
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            return
        try:
            from memd.index.tantivy_lexical import TantivyLexical

            self.index.attach_lexical(TantivyLexical(
                self.index, path,
                commit_ms=int(lexical.get("commit_ms", 500)),
                commit_docs=int(lexical.get("commit_docs", 512)),
                force_rebuild=self._replayed_at_open,
            ))
        except Exception as ex:  # noqa: BLE001 - FTS5 serves the lane
            METRICS.inc("memd_lexical_attach_failures_total",
                        help="namespaces opened without the tantivy accelerator (FTS5 serves)",
                        ns=self.namespace, detail=type(ex).__name__)

    def _attach_vector_index(self) -> None:
        """Optional usearch sidecar for the vector lane (derived, local,
        rebuildable - see memd.index.ann_usearch). Attached before replay, so
        replayed changes reach it like live ones; loaded from its file, else
        from the published snapshot, else rebuilt in the background. It must
        never stop a namespace opening: the exact scan serves without it."""
        from memd.index import ann_usearch

        path = os.path.splitext(self.index.path)[0] + ".usearch"
        if self._vector_cfg.get("mode") not in ("auto", "usearch"):
            # opened without it: rows changed now would be missing from a file
            # kept around
            if os.path.isdir(path):
                ann_usearch.settle(path, cancel=True)
                shutil.rmtree(path, ignore_errors=True)
            return
        # the exact scan's matrix is capped whether or not the sidecar attaches
        self.index.set_vector_limits(self._vector_cfg.get("flat_max", ann_usearch.DEFAULT_FLAT_MAX),
                                     self._vector_cfg.get("exact_max", ann_usearch.DEFAULT_EXACT_MAX))
        ann = None
        try:
            ann = ann_usearch.UsearchSidecar(self.index, path, cfg=self._vector_cfg,
                                             scrub_seq=self.manifest.scrub_seq)
            self.index.attach_ann(ann)
            ann.start(fetch_snapshot=self._fetch_vector_snapshot)
        except Exception as ex:  # noqa: BLE001 - the exact scan serves the lane
            self.index.ann = None
            if ann is not None:
                try:
                    ann.close()
                except Exception:
                    pass
            ann_usearch.settle(path, cancel=True)
            shutil.rmtree(path, ignore_errors=True)
            METRICS.inc("memd_vector_index_attach_failures_total",
                        help="namespaces opened without the usearch sidecar (the exact scan serves)",
                        ns=self.namespace, detail=type(ex).__name__)

    def _fetch_vector_snapshot(self, uid: str, wm: int) -> tuple[bytes, str] | None:
        """(published sidecar image decrypted, the vec_uid it was taken at),
        only when it matches the local SQLite image exactly and covers the
        snapshot floor (the index snapshot's validity rule): the image this
        open installed - the index snapshot it was published with, at the
        same vec_wm, nothing applied since - or, without an install, this
        very lineage (vec_uid) at this vec_wm."""
        vs = self.manifest.vector_snapshot or {}
        if not vs.get("name") or int(vs.get("seq", 0)) < self._snapshot_floor():
            return None
        inst = self._installed_vec
        if inst is not None:
            name, img_uid, img_wm = inst
            ok = (vs.get("index", name) == name and vs.get("uid") == img_uid
                  and int(vs.get("wm", -1)) == int(img_wm) == int(wm))
        else:
            ok = vs.get("uid") == uid and int(vs.get("wm", -1)) == int(wm)
        if not ok:
            return None
        blob = self.store.get(self._snapshot_key(vs["name"]))
        if not blob:
            return None
        blob = self.envelope.decrypt(self.namespace, blob) if self.envelope.enabled else blob
        return blob, str(vs["uid"])

    # ---------------------------------------------------------- index snapshot

    SNAPSHOT_MIN_RECORDS = 2_000   # below this, full replay is already fast
    # below this many vectors a sidecar rebuild takes well under a second:
    # publishing its image is not worth an object
    VECTOR_SNAPSHOT_MIN_VECTORS = 10_000
    VECTOR_PURGE_REBUILD_WAIT_S = 900.0

    def _snapshot_key(self, name: str) -> str:
        return f"{self.prefix}/{name}"

    def write_index_snapshot(self) -> bool:
        """Persist the FOLDED derived index to the object store.

        Object storage holds the source of truth, but only in raw form: every
        cold start on a node without the local cache had to re-fold all of it,
        O(live records), with no query servable until it finished (593ms at
        10K, 2380ms at 40K, ~12s at 200K, against a 1.5s cold-first-query
        SLO). Nothing durable held the folded form, so every node paid to
        rebuild the same thing.

        The snapshot is a gzipped SQLite image taken with sqlite3's online
        backup API (consistent without blocking writers), envelope-encrypted
        like every other object, and stamped with the seq it reflects.
        It is a CACHE: losing, corrupting or ignoring it costs time, never
        correctness - `_open` falls back to full replay.
        """
        import gzip
        import sqlite3 as _sq
        import tempfile as _tf

        self._refuse_if_read_only("publishing an index snapshot")
        try:
            if self._closed:
                return False
            if self.index.stats().get("records", 0) < self.SNAPSHOT_MIN_RECORDS:
                return False
            scrub_seq = self.manifest.scrub_seq
            self.index.flush()
            # The ANN sidecar's image must be taken at exactly the vec_wm the
            # index image holds: its appliers are held off (writes go on, and
            # queue) from before that value is read until the sidecar is
            # saved at it - NOT across the SQLite copy, which reads a pinned
            # snapshot (see below).
            ann = self.index.ann
            freeze = (ann.frozen() if ann is not None
                      and ann.publishable(self.VECTOR_SNAPSHOT_MIN_VECTORS)
                      else contextlib.nullcontext())
            vec_img = None  # (image bytes, meta) of the sidecar at the image's vec_wm
            fd, tmp = _tf.mkstemp(prefix="memd-snap-", suffix=".sqlite")
            os.close(fd)
            src = None
            try:
                with freeze:
                    # The copy used to run on the writer connection INSIDE the
                    # index lock (and the freeze): every write and every read
                    # that had to publish a lazy commit waited for the whole
                    # O(index bytes) backup, and the vectors queued meanwhile
                    # were drained afterwards as one backlog. Now the lock
                    # covers only the commit (this index commits LAZILY, and
                    # the image must hold every acked write), the watermarks
                    # the image is stamped with, and pinning a read snapshot
                    # on a connection of its own; the backup reads that
                    # snapshot with no lock held. (The writer connection could
                    # not be the source outside the lock: sqlite's backup API
                    # cannot make progress while its source holds an open
                    # write transaction, and the embed worker reopens one.)
                    # The pinned snapshot keeps the WAL from being truncated:
                    # a purge's scrub aborts the copy (ImageAborted - an image
                    # older than the purge is refused below anyway) instead
                    # of giving up and leaving the erased bytes in the file.
                    with self.index._lock:
                        if self.index._closed:
                            return False
                        if self.index._con.in_transaction:
                            self.index._con.commit()
                        # what the image covers, and the purge it is scrubbed to
                        img_seq = int(self.index.get_meta("applied_seq") or 0)
                        img_scrubbed = int(self.index.get_meta("scrubbed_seq") or 0)
                        img_vec_wm = self.index._vec_wm
                        src = self.index.pin_image()
                    if ann is not None and not isinstance(freeze, contextlib.nullcontext):
                        try:
                            vec_img = ann.image_at(img_vec_wm)
                        except Exception as ex:  # noqa: BLE001 - published without it
                            METRICS.inc("memd_vector_index_snapshot_failures_total", ns=self.namespace,
                                        detail=type(ex).__name__)
                dst = _sq.connect(tmp)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
                    src.close()
                    src = None
                with open(tmp, "rb") as f:
                    blob = gzip.compress(f.read(), compresslevel=1)
                vec_payload = None
                if vec_img is not None:
                    from memd.index.ann_usearch import UsearchSidecar

                    vec_payload = UsearchSidecar.snapshot_payload(*vec_img)
                    if self.envelope.enabled:
                        vec_payload = self.envelope.encrypt(self.namespace, vec_payload)
            except ImageAborted:
                # a purge is scrubbing the index (see NamespaceIndex.scrub)
                METRICS.inc("memd_index_snapshot_failures_total",
                            ns=self.namespace, detail="purged_meanwhile")
                return False
            finally:
                if src is not None:
                    src.close()
                for suffix in ("", "-wal", "-shm"):
                    try:
                        os.unlink(tmp + suffix)
                    except OSError:
                        pass
            # The expensive part (backup + gzip) ran WITHOUT the namespace lock
            # on purpose. Publishing must take it: a destroy racing this would
            # otherwise put() an object under a crypto-SHREDDED namespace and,
            # worse, envelope.encrypt() would mint a FRESH data key for it -
            # resurrecting the namespace and defeating the shred. This
            # is the same hazard the audit ledger has, guarded there in pass 16
            # and reintroduced here.
            with self._lock:
                if self._closed:
                    METRICS.inc("memd_index_snapshot_failures_total",
                                ns=self.namespace, detail="namespace_gone")
                    return False
                if self.manifest.scrub_seq != scrub_seq or img_scrubbed < scrub_seq:
                    # a purge ran during the backup, or this cache is not
                    # scrubbed to the last one yet: the image may hold its text
                    METRICS.inc("memd_index_snapshot_failures_total",
                                ns=self.namespace, detail="purged_meanwhile")
                    return False
                if img_seq < self._snapshot_floor():
                    # a compaction committed during the backup: the image
                    # predates ops it retired, and replay cannot redo them
                    METRICS.inc("memd_index_snapshot_failures_total",
                                ns=self.namespace, detail="compacted_meanwhile")
                    return False
                # deliberately NOT named *.sqlite*: it lives in the namespace
                # prefix beside segments, and anything sweeping "sqlite files"
                # (an operator, a cleanup script, a test fixture - this bit me
                # while benchmarking) would delete the durable folded index.
                # The manifest generation in the name dates it for collection.
                name = f"index-{ulid_new()}.g{self.manifest.version}.snap"
                payload = self.envelope.encrypt(self.namespace, blob) if self.envelope.enabled else blob
                self.store.put(self._snapshot_key(name), payload)
                vs = {}
                if vec_payload is not None:
                    # published under the same rules: generation-stamped for
                    # collection, referenced only together with its index image
                    vname = f"vector-{ulid_new()}.g{self.manifest.version}.snap"
                    self.store.put(self._snapshot_key(vname), vec_payload)
                    vs = {"name": vname, "seq": self.manifest.seq, "uid": vec_img[1]["uid"],
                          "wm": int(vec_img[1]["wm"]), "index": name}
                old = self.manifest.snapshot_name
                old_vec = (self.manifest.vector_snapshot or {}).get("name", "")
                self.manifest.snapshot_name = name
                self.manifest.snapshot_seq = self.manifest.seq
                self.manifest.vector_snapshot = vs
                self._persist_manifest()
            for stale in (old, old_vec):  # only after the new ones are referenced
                if stale and stale not in (name, vs.get("name")):
                    try:
                        self.store.delete(self._snapshot_key(stale))
                    except Exception:
                        pass
            if vs:
                METRICS.inc("memd_vector_index_snapshots_written_total",
                            help="vector sidecar images published with an index snapshot",
                            ns=self.namespace)
            METRICS.inc("memd_index_snapshots_written_total", ns=self.namespace)
            METRICS.observe("memd_index_snapshot_bytes", float(len(payload)),
                            help="index snapshot size (bytes)",
                            buckets=(1e5, 1e6, 1e7, 5e7, 1e8, 5e8), ns=self.namespace)
            return True
        except Exception as ex:  # noqa: BLE001 - a cache write must never fail a caller
            METRICS.inc("memd_index_snapshot_failures_total", ns=self.namespace,
                        detail=type(ex).__name__)
            return False

    def _snapshot_floor(self) -> int:
        """The oldest seq an index image may reflect and still be caught up
        by replaying durable state: the newest fold that retired ops
        (compact_seq - a compaction dropped the records its tombstones
        deleted, so nothing replayable deletes them from an older image) or
        purged hard-deleted text (scrub_seq)."""
        m = self.manifest
        return max(1, m.scrub_seq, m.compact_seq)

    def _install_index_snapshot(self) -> int:
        """Materialize the snapshot into the local cache. Returns its seq (0 if
        unusable). Only called when the local cache is EMPTY, so nothing can
        be lost by overwriting it.

        The image is checked BEFORE it replaces the cache: it must reflect
        every event up to the snapshot floor. An image older than the newest
        compaction still holds, as live rows, records whose tombstones that
        compaction retired - replay would never delete them again, so a cold
        open resurrected acked soft deletes and disagreed with export."""
        import gzip
        import sqlite3 as _sq

        name = self.manifest.snapshot_name
        if not name or self.manifest.snapshot_seq < self._snapshot_floor():
            return 0
        path = self.index.path
        tmp = path + ".incoming"
        try:
            blob = self.store.get(self._snapshot_key(name))
            if not blob:
                return 0
            if self.envelope.enabled:
                blob = self.envelope.decrypt(self.namespace, blob)
            raw = gzip.decompress(blob)
            with open(tmp, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())   # before it gets the name of the index
            con = _sq.connect(f"file:{tmp}?immutable=1", uri=True)
            try:
                row = con.execute("SELECT v FROM meta WHERE k='applied_seq'").fetchone()
            finally:
                con.close()
            applied = int(row[0]) if row and row[0] else 0
            seq = min(int(self.manifest.snapshot_seq), applied)
            if seq < self._snapshot_floor():
                os.unlink(tmp)
                METRICS.inc("memd_index_snapshot_failures_total", ns=self.namespace,
                            detail="predates_checkpoint")
                return 0
            self.index.close()
            for suffix in ("-wal", "-shm"):
                try:
                    os.unlink(path + suffix)
                except OSError:
                    pass
            # one after the other on the disk, too: the old index's WAL
            # beside the new file would be replayed into it
            sync_dir(os.path.dirname(path))
            os.replace(tmp, path)
            sync_dir(os.path.dirname(path))
            self.index = self._new_index(path)
            # the image carries its publisher's lineage stamps: this open
            # stamps its own once it has caught the image up
            self.index.set_meta("lineage", "")
            self.index.set_meta("lineage_pending", "")
            # the image carries the publisher's vector lineage: this node's
            # copy diverges from here, so it gets its own (a sidecar file of
            # another lineage at the same watermark must never match it). The
            # sidecar published WITH this image may still be installed.
            self._installed_vec = (name, self.index.new_vector_lineage(), self.index._vec_wm)
            METRICS.inc("memd_index_snapshots_loaded_total", ns=self.namespace)
            return seq
        except Exception as ex:  # noqa: BLE001 - fall back to full replay
            try:
                os.unlink(tmp)
            except OSError:
                pass
            METRICS.inc("memd_index_snapshot_failures_total", ns=self.namespace,
                        detail=type(ex).__name__)
            try:
                if getattr(self.index, "_closed", False):
                    self.index = self._new_index(self.index.path)
            except Exception:
                pass
            return 0

    # ------------------------------------------------------------------ open/recover

    def _open(self) -> None:
        try:  # the image of a snapshot install a crash interrupted
            os.unlink(self.index.path + ".incoming")
        except OSError:
            pass
        self._read_manifest()
        self._apply_log_floors()
        if self._took_over:
            self._fence_previous_writer()
            # Taking over from a holder that stopped heartbeating - and may
            # only be PAUSED, mid-commit. Rewrite the manifest (a new
            # generation, so a new version) BEFORE reading anything else: its
            # compare-and-swap commit, whenever it resumes, then fails instead
            # of landing on top of this session. If its commit lands first,
            # ours fails: re-read (its commit is complete and consistent) and
            # claim again.
            self._claim_manifest()
            self._takeover_done = True
        # the tenure whose history this node's cache may be caught up on is
        # the one that opened the namespace last; this one gets its own,
        # committed with the manifest before it writes anything
        prior_lineage = self.manifest.lineage
        self.manifest.lineage = ulid_new()
        if not self._took_over and self._manifest_ver is None:
            self._persist_manifest()
        # before anything is read, repaired or rewritten: the key in hand
        # must be the one the data was written with
        self._verify_key()
        # up to where the last clean close saw each log fsynced: a hole before
        # that is damage, whatever is behind it
        self._proven = self._proven_durable(prior_lineage)
        shorter = self._lost_their_end()
        self._ops_cut_seq: int | None = None
        self._ops_shortened: tuple[int, int] | None = None
        # repaired before this session can append an op behind a torn record
        ops = self._read_ops(repair=True, data=self._open_blobs.get(self.ops_key))
        if self.manifest.format < STORE_FORMAT:
            self._migrate_legacy(ops)
            ops = []
            self._open_blobs = {}  # the migration rewrote the logs
        elif not self.index.created and self.index.get_meta("store_format") != str(STORE_FORMAT):
            # A cache no format-2 open has stamped: the format-1 index a
            # migration committed past but was killed before it reset (or one
            # from a build before the stamp). Its watermark counts on the old
            # numbering and could skip the migrated checkpoint: rebuild it.
            self._reset_index()
        elif not self.index.created and (why := self._stale_cache(prior_lineage)):
            self._discard_index(why)
        elif self._ops_cut_seq is not None and self._applied_seq() >= self._ops_cut_seq:
            # (an older build applied the part of a delete that a power cut left)
            self._discard_index("it holds ops of an interrupted delete")
        elif shorter and not self.index.created:
            self._discard_index("a log lost bytes that it holds")
        # Index-applied watermark: the index records the highest manifest.seq it
        # has folded in. Replay covers segments + wal frames + ops with
        # seq > applied - so a fresh/restored cache rebuilds everything, while
        # a surviving cache only catches up on the tail. All idempotent.
        applied = self._applied_seq()
        if applied == 0 and self.manifest.snapshot_name:
            # Fresh local cache (node restore, wiped volume, first open on this
            # machine) and a folded image exists: install it - if it covers
            # the snapshot floor - and let the existing watermark logic
            # replay only the tail past it.
            applied = self._install_index_snapshot()
            self._replayed_at_open = True
        lacks = self._index_lacks()
        if applied and self._reads_again(lacks):
            # its watermark is past a segment it never saw: only a rebuild
            # serves those records again
            self._discard_index("a segment it lacked was restored")
            self._installed_vec = None
            applied, lacks = 0, set()
        # BEFORE replay: the replayed changes reach it through the index hooks
        self._attach_vector_index()
        skipped: list[dict] = []
        versions, carried, max_fold = self._load_checkpoints(applied, where="segment-replay",
                                                             unreadable=skipped)
        # (one at or below the watermark was in the index before it was lost)
        lacks |= {s["name"] for s in skipped if int(s.get("fold_seq", 0)) > applied}
        max_fold = self._adopt_orphan_segments(versions, carried, applied, max_fold)
        wal = self._open_blob(self.wal_key)
        self._open_blobs = {}
        wal_size = len(wal)
        torn = self._never_durable(wal)
        base = self.manifest.wal_base_seq  # frames at or below it are folded
        tail, good_end, n_frames, last_seq, gap = self._scan_wal(
            wal if torn is None else wal[:torn], max(applied, base))
        if gap is not None and self._unacked(wal, gap[0]) is None:
            # only what a power cut or a kill can leave of a write that nobody
            # acknowledged is cut off
            raise self._gap_refusal(wal, *gap, "WAL")
        # ONE order: checkpoints, then every op and frame past the watermark
        # by seq (see _fold_events). Applying the ops log before the WAL
        # records re-created records whose delete had been acked.
        events = _merge_events(carried + ops, tail, after=applied)
        self._drop_unlogged(versions, tail, wal[:good_end])
        self._pending_hard = []
        self._pending_hard_ids = set()
        for o in carried + ops:
            if o.get("op") == "hard_delete" and o.get("id"):
                self._track_pending_hard(o["id"], int(o.get("deadline", 0)))
        # The counter must clear every seq already on disk. The manifest is
        # persisted lazily, so after a crash it can trail the WAL; handing a
        # new frame an old seq would slot it into the past.
        self.manifest.seq = max([self.manifest.seq, applied, max_fold, last_seq]
                                + [int(o.get("seq", 0)) for o in carried + ops])
        if versions or events:
            self._replay_into_index(versions, events)
            self._replayed_at_open = True
        if n_frames and last_seq <= base:
            # every frame is at or below the checkpoint that folded it: the
            # cleanup of a fold or migration that crashed after its commit -
            # unless they only LOOK folded because they do not read
            for at, end, payload, _recs in self._walk_wal(wal[:good_end]):
                if payload is None:
                    raise self._gap_refusal(wal, at, end, "WAL")
            self._drop_log(self.wal_key, self._log_bounds()[0])
            n_frames = 0
        elif good_end < wal_size:
            self.store.truncate(self.wal_key, good_end)  # torn-tail repair
            _log.info("namespace %s: cut %d byte(s) of an interrupted write off the WAL",
                      self.namespace, wal_size - good_end)
        if events:
            self._sync_logs()
        if ops and self._ops_shortened is not None:
            self._close_off_ops(*self._ops_shortened)
        self.manifest.ops_size = self.store.size(self.ops_key)
        if not ops and self.manifest.ops_size:
            # (every byte of it was vetted by _read_ops above: the ops that
            # parsed, and each complete frame it skipped or cut)
            self._drop_log(self.ops_key, self._log_bounds()[1])  # the same cleanup, ops side
        # Seed the frame counter from what is actually in the WAL. Starting it
        # at zero on every open meant the frame bound did not survive a
        # RESTART: six cycles of 400 writes left 2,400 WAL parts in the bucket
        # while the in-process counter read 400 each time, so the WAL grew
        # without bound across restarts and cold open went back to being
        # O(records). The bound has to be a property of the log, not of the
        # process that happens to be holding it.
        self._wal_frames = n_frames
        self.manifest.wal_size = self.store.size(self.wal_key)
        # commit replayed rows FIRST, only then advance the watermark -
        # otherwise a crash could persist the watermark while losing rows
        self.index.flush()
        self._set_index_lacks(lacks)   # (likewise: before a watermark past them)
        self.index.mark_applied(self.manifest.seq)
        self.index.set_meta("store_format", str(STORE_FORMAT))
        # The cache now holds everything this tenure's open replayed, and the
        # tenure has written nothing yet (it writes only once the open
        # returns). Say so BEFORE the commit below: a process killed between
        # that commit and the stamp after it - a crash in a sidecar load on
        # the worker thread, say - left a manifest of this lineage over a
        # cache that is exactly current for it (see _stale_cache).
        self.index.set_meta("lineage_pending", self.manifest.lineage)
        self._persist_manifest()
        # only now that this tenure's lineage is committed: the cache is up
        # to date in it (a crash before the pending stamp above discards the
        # cache next time)
        self.index.set_meta("lineage", self.manifest.lineage)
        self.index.set_meta("segments_lineage", self.manifest.lineage)   # (see _older_build_wrote)
        self._scrub_caches()
        self._collect_garbage()
        if self._migrated_t0 is not None:
            _log.info("namespace %s: migration done, local index rebuilt (%d records) in "
                      "%d ms", self.namespace, len(versions),
                      int((time.monotonic() - self._migrated_t0) * 1000))

    def _applied_seq(self) -> int:
        try:
            return int(self.index.get_meta("applied_seq") or 0)
        except ValueError:
            return 0

    def _proven_durable(self, lineage: str) -> dict[str, int]:
        """The sizes of the logs at the clean close of the tenure `lineage`,
        by key: the index of this node has them (see _note_durable). Nothing
        if another tenure, or an older build, wrote the namespace since."""
        try:
            said = json.loads(self.index.get_meta("logs_durable") or "{}")
            if lineage and said["lineage"] == lineage and said["base"] == self.manifest.wal_base_seq:
                return {self.wal_key: int(said["wal"]), self.ops_key: int(said["ops"])}
        except (ValueError, KeyError, TypeError):
            pass
        return {}

    def _lost_their_end(self) -> bool:
        """(open, before a log is repaired) Whether a log is shorter than the
        last clean close saw it fsynced (_proven). No power cut does that:
        acknowledged writes are gone from its end. If a part of a frame is
        left there, it is no torn write, and this refuses to cut it off. If
        whole frames are gone, nothing is left to keep, and the index is
        rebuilt so that it serves what the log holds."""
        lost = False
        for key, what in ((self.wal_key, "WAL"), (self.ops_key, "ops")):
            was = self._proven.get(key, 0)
            if not was or (size := self.store.size(key)) >= was:
                continue
            data = self.store.get(key) or b""
            if what == "ops":   # (_read_ops vets what is before its last op)
                gaps = [(good, len(data))] if (good := self._scan_ops(data)[1]) < len(data) else []
            else:
                gaps = [(at, end) for at, end, payload, _recs in self._walk_wal(data) if payload is None]
            if gaps:
                raise self._gap_refusal(data, *gaps[0], what)
            lost = True
            METRICS.inc("memd_log_lost_bytes_total", help="opens that found a log shorter than its last "
                        "clean close left it", ns=self.namespace)
            _log.warning("namespace %s: %s has %d byte(s), and it had %d at the last clean close: "
                         "acknowledged writes are missing at its end. Restore it from a backup if you "
                         "have one", self.namespace, key, size, was)
        return lost

    def _note_durable(self) -> None:
        """(close: the log is sealed) Note how much of the logs is fsynced."""
        if self._has_log_writer() and not self._wal_suspect:
            m = self.manifest
            self.index.set_meta("logs_durable", json.dumps(
                {"lineage": m.lineage, "base": m.wal_base_seq, "wal": m.wal_size, "ops": m.ops_size}))

    def _index_lacks(self) -> set[str]:
        """The segments this index was built without: missing or damaged at
        the time. Stored in the index, so a published snapshot carries it."""
        return set(filter(None, (self.index.get_meta("segments_lacking") or "").split(",")))

    def _set_index_lacks(self, names: set[str]) -> None:
        live = {s["name"] for s in self.manifest.segments}
        value = ",".join(sorted(names & live))
        if value != (self.index.get_meta("segments_lacking") or ""):
            self.index.set_meta("segments_lacking", value)

    def _reads_again(self, names: set[str]) -> set[str]:
        """Those of the referenced segments `names` that parse now."""
        out = set()
        for name in names & {s["name"] for s in self.manifest.segments}:
            data = self.store.get(f"{self.prefix}/{name}")
            if data is None:
                continue
            with contextlib.suppress(Exception):   # still damaged
                self._segment_parse(data)
                out.add(name)
        return out

    def _read_manifest(self) -> None:
        self._manifest_tried.clear()
        got = self.store.get_versioned(self.manifest_key) if hasattr(
            self.store, "get_versioned") else None
        if got is None and not hasattr(self.store, "get_versioned"):
            raw = self.store.get(self.manifest_key)
            got = (raw, None) if raw else None
        if got:
            self.manifest = Manifest.from_dict(json.loads(got[0]))
            self._manifest_ver = got[1]
        else:
            self.manifest = Manifest()
            self._manifest_ver = None

    def _claim_manifest(self) -> None:
        self._refuse_if_read_only("a manifest claim")
        for attempt in range(5):
            try:
                self._persist_manifest(fence=False)
                return
            except PreconditionFailed:
                METRICS.inc("memd_ns_takeover_manifest_races_total",
                            help="takeovers that found the previous holder's commit landing")
                self._read_manifest()
        raise NamespaceBusyError(
            f"namespace {self.namespace!r}: the previous writer keeps committing after "
            "losing its lease; retry shortly")

    def _lose_ownership(self, ex: Exception) -> None:
        """A conditional write found the namespace changed under us: another
        writer owns it. Stop - never retry, never overwrite. The store fences
        the namespace (every further mutation raises), and the engine drops
        this store and reopens the namespace on its next use."""
        self._lost = True
        self._closed = True
        self._evicted = True
        fence = getattr(self.store, "fence", None)
        if callable(fence) and self._owner_lease is not None:
            fence(self.namespace)
        self._owner_lease = None   # not ours to release any more
        METRICS.inc("memd_ns_ownership_lost_total",
                    help="namespaces fenced by a failed conditional write", ns=self.namespace)
        _log.error("namespace %s: a conditional write failed - another writer owns it; "
                   "fenced (%s)", self.namespace, ex)
        raise LeaseLostError(
            f"namespace {self.namespace!r} was changed by another writer: this process lost "
            "ownership and stopped writing it; retry (it is reopened on the next request)") from ex

    def _log_bounds(self) -> tuple[int | None, int | None]:
        """High-water marks of the WAL and ops log as this process read and
        wrote them - taken BEFORE a commit, handed to _drop_log after it."""
        lb = getattr(self.store, "log_bound", None)
        if not callable(lb):
            return None, None
        return lb(self.wal_key), lb(self.ops_key)

    def _drop_log(self, key: str, bound: int | None) -> None:
        self._refuse_if_read_only("deleting a log")
        dl = getattr(self.store, "delete_log", None)
        try:
            if callable(dl):
                dl(key, bound)
            else:
                self.store.delete(key)
        except Exception:
            # (it can raise after the file is gone)
            with contextlib.suppress(Exception):
                if not self.store.size(key):
                    self._log_is_empty(key)
            raise
        self._log_is_empty(key)

    def _log_is_empty(self, key: str) -> None:
        """The manifest must not name the old size: a clean close notes it
        (_note_durable), and the next open then misses acknowledged writes
        that a fold put into a segment."""
        if key == self.wal_key:
            self.manifest.wal_size = 0
        else:
            self.manifest.ops_size = 0

    def _verify_key(self) -> None:
        """Key custody, settled before this open reads, repairs or rewrites
        anything.

        A key that is valid but not the one the data was written with - a
        restore that copied another deployment's keys directory in, a
        replaced root key - opened the namespace as EMPTY: every frame and
        segment failed to decrypt, was read as damage, skipped or cut off as
        a torn tail, and the next compaction deleted the segments for good.
        A warm open read nothing at all, so nothing even looked wrong. The
        manifest now carries the data key's fingerprint (key_check): a key
        that does not match it, no key at all (minting one would orphan the
        data), or encryption turned off for an encrypted namespace is
        refused, nothing touched. A manifest without a stamp (written before
        it, or no key existed yet) is probed instead (_probe_key; with
        encryption off, _refuse_sealed_data); the stamp is written once the
        key is proven, or when nothing encrypted exists to disagree with it
        (_persist_manifest)."""
        env, m, ns = self.envelope, self.manifest, self.namespace
        if not env.enabled:
            if m.key_check:
                raise self._custody_refusal("key", (
                    f"namespace {ns!r} was written with encryption on (its manifest carries a "
                    "data-key check) and this process opened it with encryption off: its frames "
                    "would read as garbage and be cut off as a torn tail. Open it with encryption "
                    "on and the keys it was written with. Refusing to open; nothing was changed"))
            self._refuse_sealed_data()
            return
        if not m.key_check:
            self._probe_key()
        elif not env.has_key(ns):
            raise self._custody_refusal("key", (
                f"namespace {ns!r} has encrypted data but this process has no data key for it: "
                "the key is lost or held elsewhere (a restore without the keys directory?). "
                "Restore the keys it was written with - minting a new key would make the "
                "existing data unreadable. Refusing to open; nothing was changed"))
        elif not hmac.compare_digest(self._key_check_of_key_in_hand(), m.key_check):
            raise self._custody_refusal("key", (
                f"namespace {ns!r}: the data key this process holds is not the one its data was "
                "written with (the manifest's key check does not match) - a restore that mixed "
                "up keys directories, or a replaced root key. Restore the keys it was written "
                "with. Refusing to open; nothing was read, truncated or deleted"))
        else:
            self._key_proven = True
        self._key_ok = True

    def _key_check_of_key_in_hand(self) -> str:
        try:
            return self.envelope.key_check(self.namespace)
        except KeyCustodyError as ex:   # e.g. a wrapped data key another root key cannot unwrap
            raise self._custody_refusal("key", f"{ex}. Refusing to open; nothing was changed") from ex

    def _open_blob(self, key: str) -> bytes:
        """A log as this open first read it. The key probe reads the logs
        before _open does, and on an object store a log is a LIST and a GET
        per append part: read it once. (_open drops them once it is past.)"""
        if key not in self._open_blobs:
            self._open_blobs[key] = self.store.get(key) or b""
        return self._open_blobs[key]

    def _key_candidates(self, segments: bool = True):
        """Every durable object an unstamped open can test a key on, as
        (what, blob, evidence): the WAL's frames, the ops log's records, the
        segments (smallest first) and the checkpoint the manifest names even
        when its segment list lost it (_adopt_orphan_segments would adopt it).
        An ops record is no evidence against a key: it may be one an older
        binary tore and appended behind (the open's ops scan settles that
        log, see _read_ops). A legacy single-blob log is yielded whole."""
        wal = self._open_blob(self.wal_key)
        if _plaintext(wal):
            yield "WAL", wal, True
        else:
            for i, (at, end) in enumerate(_chain(wal)[0]):
                if not (self._has_log_writer() and self._hole(wal, at, end)):
                    yield f"WAL frame {i}", wal[at + 4 : end], True   # (one a power cut tore proves nothing)
        ops = self._open_blob(self.ops_key)
        if _plaintext(ops):
            yield "ops log", ops, False
        else:
            for i, (_end, fr) in enumerate(_frames_with_offsets(ops)):
                yield f"ops record {i}", fr, False
        if not segments:
            return
        names = [s["name"] for s in sorted(self.manifest.segments,
                                           key=lambda s: int(s.get("records", 0)))]
        if self.manifest.checkpoint and self.manifest.checkpoint not in names:
            names.append(self.manifest.checkpoint)
        for name in names:
            blob = self.store.get(f"{self.prefix}/{name}")
            if blob:
                yield f"segment {name}", blob, True

    def _hole(self, log: bytes, start: int, stop: int, prefix: int = 2) -> bool:
        """unwritten() for a frame of the WAL or the ops log. While no key is
        proven, one that does not read may be a healthy ciphertext of another
        key: a few zero bytes at its end are then no sign of a power cut."""
        sure = self._key_proven or log[start + 4 : start + 6] == b'{"'
        return unwritten(log, start, stop, 1 if sure else 4, prefix)

    def _probe_key(self) -> None:
        """_verify_key for a manifest without a key check. The encrypted
        objects (_key_candidates) are tried in turn until one decrypts: the
        key is then proven, and one that did not is damage (skipped by reads,
        kept by compaction, never cut). The key is refused - "does not match"
        - only when NONE decrypts and at least one well-formed ciphertext
        (not an ops record) was tried, or when there is no key to try them
        with. Nothing encrypted at all - a new namespace, or one written
        before encryption was on - leaves nothing to prove or lose. It used to
        try one object and blame the key when it was merely damaged."""
        ns, env = self.namespace, self.envelope
        tried: list[str] = []
        for what, blob, evidence in self._key_candidates():
            if len(blob) <= 12 or _plaintext(blob):
                continue  # legacy plaintext, or too short to be a ciphertext
            if evidence and not _looks_sealed(blob):
                continue  # damaged plaintext: the open names it (_gap_refusal)
            if not env.has_key(ns):
                if not evidence:
                    continue
                raise self._no_key_refusal(what)
            if not tried:
                # a wrapped data key that does not unwrap (no root key, or
                # another one) is refused as such, not as "does not decrypt"
                self._key_check_of_key_in_hand()
            try:
                env.decrypt(ns, blob)
            except KeyCustodyError:
                if evidence:
                    tried.append(what)
                continue
            self._key_proven = True
            return
        # A damaged length hides all that is behind it: the frames above are
        # then none, or garbage, and say nothing about the key.
        wal = self._open_blob(self.wal_key)
        at = _chain(wal)[1]
        if at < len(wal) and not _plaintext(wal):
            if env.has_key(ns) and find_frame(wal, 0, env, ns, self._opens) is not None:
                self._key_proven = True
                return
            if self._other_key(wal, at):
                what = f"WAL from byte {at} on"
                if not env.has_key(ns):
                    raise self._no_key_refusal(what)
                self._key_check_of_key_in_hand()
                tried.append(what)
        if tried:
            raise self._custody_refusal("key", (
                f"namespace {ns!r}: none of its data decrypts with this process's data key "
                f"({len(tried)} tried: {', '.join(tried[:3])}{', ...' if len(tried) > 3 else ''})"
                " - the key does not match: it is not the one the data was written with (lost, "
                "replaced, restored from another deployment). Restore the keys it was written "
                "with. Refusing to open; nothing was read, truncated or deleted"))

    def _no_key_refusal(self, what: str) -> KeyCustodyError:
        return self._custody_refusal("key", (
            f"namespace {self.namespace!r} has encrypted data (its {what}) but this process has no "
            "data key for it: the key is lost or held elsewhere (a restore without the "
            "keys directory?). Restore the keys it was written with - minting a new key "
            "would make the existing data unreadable. Refusing to open; nothing was "
            "changed"))

    def _opens(self, blob: bytes) -> bool | None:
        """(find_frame) True for a ciphertext that the key in hand opens."""
        if not _plaintext(blob):
            with contextlib.suppress(KeyCustodyError):
                self.envelope.decrypt(self.namespace, blob)
                return True
        return None

    def _other_key(self, wal: bytes, at: int) -> bool:
        """(nothing in the WAL opens with the key in hand) Whether wal[at:],
        which the lengths do not lead through, shows that it is not the key of
        the data. The rest of the very first write, torn by a power cut, does
        not: that must open with its own key.

        Without a key, any ciphertext does: a key is on the disk before the
        first write under it. With one, the start of a frame tells: also the
        start of a torn one opens as a JSON object under the right key. If
        that start is lost, frames behind it tell: their lengths lead to the
        end of the log, or through many frames."""
        env, ns = self.envelope, self.namespace
        if not _looks_sealed(wal[at:]):
            return False
        if not env.has_key(ns):
            return True
        head = wal[at + 4 : at + 18]
        if len(head) == 14 and any(wal[at : at + 4]) and not unwritten(wal, at, at + 18, prefix=0):
            return not env.open_as_objects(ns, [head])[0]
        top = min((len(wal) - at) >> 24, 255)
        for m in re.compile(b"[\\x00-\\x%02x]" % top, re.S).finditer(wal, at + 1):
            links, end = _chain(wal, m.start(), 8)
            if (end == len(wal) or len(links) == 8) and any(
                    b - a > _SEALED_MIN and not unwritten(wal, a, b) for a, b in links):
                return True   # (one with a hole does not open with its own key either)
        return False

    def _refuse_sealed_data(self) -> None:
        """_verify_key with encryption OFF, for a manifest without a key
        check - every namespace an older release wrote. Its ciphertext read
        as frames that do not parse: one open and close cut the WAL off as a
        torn tail and emptied the ops log - acked records lost, acked deletes
        undone. Refused when something looks like a ciphertext (a nonce and
        an AEAD tag at least, not plaintext JSON) and either the namespace
        has a data key in this deployment's keys directory (it was written
        with encryption on: every object is checked, segments too) or none
        of its logs' frames parses as plaintext. Otherwise it opens: it was
        written with encryption off (or before it existed). A ciphertext in
        its logs is still never cut (_frame_fault says "sealed"), and a
        segment it cannot parse is skipped and kept (_load_checkpoints) -
        segments are only read here when a key says to, so a plaintext
        namespace's warm open reads no segment for this."""
        keyed = bool(getattr(self.envelope, "key_on_disk", None)
                     and self.envelope.key_on_disk(self.namespace))
        sealed = ""
        for what, blob, _evidence in self._key_candidates(segments=keyed):
            if _plaintext(blob):
                if not keyed:
                    return
            elif _looks_sealed(blob) and not sealed:
                sealed = what
                if keyed:
                    break
        for what, key in (("WAL", self.wal_key), ("ops log", self.ops_key)):
            log = self._open_blob(key)
            at = _chain(log)[1]
            if at == len(log) or _plaintext(log):
                continue
            # (a damaged length hides the frames behind it)
            if not keyed and find_frame(log, 0, None, self.namespace,
                                        lambda blob: _plaintext(blob) or None) is not None:
                return
            if not sealed and _looks_sealed(log[at:]):
                sealed = what
        if sealed:
            key = self.wal_key if sealed.startswith("WAL") else self.ops_key
            never = "" if keyed else (
                f". If the namespace was never encrypted, all {len(self._open_blob(key))} byte(s) (at byte 0 "
                f'of {key}) are damaged: see "Recovering from an unreadable log frame" in SECURITY.md')
            raise self._custody_refusal("key", (
                f"namespace {self.namespace!r} looks encrypted - its {sealed} looks like a "
                "ciphertext" + (", and this deployment's keys directory holds its data key"
                                if keyed else ", and none of its log frames parses as plaintext")
                + " - and this process opened it with encryption off: its frames would read "
                "as garbage and be cut off as a torn tail. Open it with encryption on and the "
                f"keys it was written with{never}. Refusing to open; nothing was changed"))

    def _custody_refusal(self, what: str, msg: str) -> KeyCustodyError:
        METRICS.inc("memd_key_custody_refusals_total",
                    help="opens and folds refused: data does not decrypt with the data key in hand",
                    ns=self.namespace, log=what)
        _log.error("%s", msg)
        return KeyCustodyError(msg)

    def _reset_index(self) -> None:
        """Empty the local index and zero its watermark: the replay that
        follows rebuilds it from durable state alone (tantivy too)."""
        self.index.wipe()
        self.index.mark_applied(0)
        self._replayed_at_open = True

    def _stale_cache(self, prior_lineage: str) -> str | None:
        """Why this node's index cache may NOT be caught up by replaying the
        tail past its watermark (None: it may).

        The watermark is a seq, and a seq only means something in the
        history the cache was built in. A node that took a namespace back
        after other nodes had held it replayed past its OLD watermark - but
        a compaction another node ran meanwhile had retired every op it
        folded: the records its tombstones and hard deletes removed are
        simply absent from its segment, and replaying that segment's copies
        over the cache deletes nothing. Those deletes never reached the
        cache, which served them - hard deletes included - through get and
        search (export, folded from durable data, did not). Another tenure
        can also number events at seqs the cache already counts as applied
        (seqs consumed by appends that failed as a lease was lost).

        So a cache is trusted only if it was brought up to date in the
        lineage of the tenure that opened the namespace last - no other
        tenure has written it since - and no fold retired ops above its
        watermark (see _snapshot_floor). Any other cache is rebuilt: from the
        snapshot, when one is published, plus the tail - what a node without
        a cache pays anyway. "Brought up to date in it" includes a cache
        whose pending stamp names that lineage: the tenure's own open, on
        this node, replayed into it and was killed after committing its
        lineage but before stamping it - having written nothing else."""
        if not prior_lineage:
            return "the namespace has no lineage yet"   # new, or written by an older build
        if prior_lineage not in (self.index.get_meta("lineage"),
                                 self.index.get_meta("lineage_pending")):
            return "another tenure wrote the namespace since"
        try:
            applied = int(self.index.get_meta("applied_seq") or 0)
        except ValueError:
            return "unreadable watermark"
        if 0 < applied < self._snapshot_floor():
            return "a fold retired ops above its watermark"
        return None

    def _discard_index(self, why: str) -> None:
        """Replace this node's index cache with a new, empty one: the file,
        its WAL, the tantivy copy and the ANN sidecar's files deleted - not
        wiped - so the replay that follows builds it from durable data
        alone. Deleting them is also the physical purge: a stale cache
        holds the text (and the vectors) of records another node
        hard-deleted, and purged, since; a new file holds only what is
        written into it from now on (see NamespaceIndex.created). Runs
        before the sidecar attaches (_attach_vector_index), so nothing of
        this namespace's is open on the sidecar path here - but a sidecar an
        earlier tenure in this process closed may still be handing off its
        final save: that is cancelled (and a write in flight waited for)
        before the files go, as for a destroy."""
        from memd.index import ann_usearch

        path = self.index.path
        self.index.close()
        _unlink_index(path)
        base = os.path.splitext(path)[0]
        shutil.rmtree(base + ".tantivy", ignore_errors=True)
        ann_usearch.settle(base + ".usearch", cancel=True)
        shutil.rmtree(base + ".usearch", ignore_errors=True)
        self.index = self._new_index(path)
        self._replayed_at_open = True
        METRICS.inc("memd_index_cache_discards_total",
                    help="local index caches rebuilt at open: not of the namespace's lineage",
                    ns=self.namespace)
        _log.info("namespace %s: local index cache discarded and rebuilt (%s)",
                  self.namespace, why)

    def _scrub_caches(self) -> None:
        """Bring this node's derived copies up to the newest purge.

        A compaction that purges hard-deleted records scrubs the local index
        and republishes the snapshot; if it was killed first, or this node's
        cache or the referenced snapshot predates the purge, the text is still
        there. The snapshot is dropped (a full replay is always correct); the
        index is scrubbed unless it was created by this open from durable
        data alone, and the tantivy copy is rebuilt. A snapshot older than
        the newest compaction is dropped as well (see _snapshot_floor).

        The scrub waits for every reader of the index file to let go of the
        snapshot it holds, and one memd does not control may hold on for as
        long as it likes: the open waits for it only briefly, then finishes
        it in the background (_scrub_in_background)."""
        m = self.manifest
        vs = m.vector_snapshot or {}
        stale = [seq for name, seq in ((m.snapshot_name, m.snapshot_seq),
                                       (vs.get("name"), int(vs.get("seq", 0) or 0)))
                 if name and seq < self._snapshot_floor()]
        if stale:
            self._drop_snapshot("predates a purge" if min(stale) < m.scrub_seq
                                else "predates a compaction")
        try:
            done = int(self.index.get_meta("scrubbed_seq") or 0)
        except ValueError:
            done = 0
        if m.scrub_seq <= done:
            return
        if self.index.created:
            self.index.set_meta("scrubbed_seq", str(m.scrub_seq))
            return
        self._replayed_at_open = True  # tantivy is rebuilt from the scrubbed rows
        self._scrub_in_background(m.scrub_seq)

    # how long an open waits for the scrub it starts before leaving it to
    # finish in the background
    OPEN_SCRUB_WAIT_S = 1.0

    def _scrub_in_background(self, scrub_seq: int) -> None:
        """(open) Scrub the index to purge `scrub_seq` in a thread of its own,
        waiting OPEN_SCRUB_WAIT_S for it: without another reader of the file
        it is done by then, as it was inline. A scrub a close interrupted -
        the compaction's own, waiting for a reader memd does not control -
        used to run again here INLINE, and the open waited for that reader's
        whole lifetime. Now the open completes and the scrub goes on, never
        giving up (D10), as a compaction's does. Meanwhile:
          - nothing purged is served: the purge deleted its rows before the
            commit this cache is caught up to (only the file still holds
            the bytes, in free pages, old FTS segments and the WAL);
          - no index snapshot is published (write_index_snapshot refuses an
            image not scrubbed to the newest purge), and the LRU does not
            close the namespace (_evict_locked);
          - the cache is stamped scrubbed only once the bytes are gone; a
            close interrupts the scrub, and the next open starts it again."""
        idx = self.index
        finished = threading.Event()
        self._scrub_begin()

        def run() -> None:
            try:
                if idx.scrub():
                    self._mark_scrubbed(idx, scrub_seq)
            except Exception as ex:  # noqa: BLE001 - the next open scrubs again
                if not idx.closing:
                    _log.warning("namespace %s: the purge scrub of the local index failed "
                                 "(%s); the next open retries", self.namespace, ex)
            finally:
                self._scrub_end()
                finished.set()

        t = threading.Thread(target=run, name=f"memd-scrub-{self.namespace}", daemon=True)
        self._scrub_thread = t
        t.start()
        if not finished.wait(self.OPEN_SCRUB_WAIT_S):
            METRICS.inc("memd_index_scrubs_deferred_total",
                        help="purge scrubs an open left to finish in the background "
                             "(a reader held the index)", ns=self.namespace)
            _log.info("namespace %s: a reader holds the local index; the purge scrub "
                      "finishes in the background", self.namespace)

    def _scrub_begin(self) -> None:
        with self._scrubs_lock:
            self._scrubs += 1

    def _scrub_end(self) -> None:
        with self._scrubs_lock:
            self._scrubs -= 1

    @property
    def scrubbing(self) -> bool:
        """A purge scrub of this namespace's index is in progress."""
        return self._scrubs > 0

    @staticmethod
    def _mark_scrubbed(idx: NamespaceIndex, scrub_seq: int) -> None:
        """Stamp `idx` scrubbed to purge `scrub_seq` - never back below a
        newer purge's stamp (an open's background scrub can finish after a
        compaction's)."""
        with idx._lock:
            if int(idx.get_meta("scrubbed_seq") or 0) < scrub_seq:
                idx.set_meta("scrubbed_seq", str(scrub_seq))

    def _drop_snapshot(self, reason: str) -> None:
        """Unreference and delete the index snapshot (a replay replaces it),
        and the sidecar image published with it."""
        self._refuse_if_read_only("dropping the index snapshot")
        with self._lock:
            name = self.manifest.snapshot_name
            vname = (self.manifest.vector_snapshot or {}).get("name", "")
            if not name and not vname:
                return
            self.manifest.snapshot_name, self.manifest.snapshot_seq = "", 0
            self.manifest.vector_snapshot = {}
            self._persist_manifest()
        for n in (name, vname):
            if not n:
                continue
            try:
                self.store.delete(self._snapshot_key(n))
            except Exception:  # noqa: BLE001 - unreferenced now: collected at a later open
                continue
            self.snapshots_collected += 1
            self._note_collected("snapshot_gc", n, {"reason": reason})

    def _note_collected(self, action: str, target: str, detail: dict) -> None:
        detail = dict(detail, action=action, target=target)
        METRICS.inc("memd_segments_collected_total" if action == "segment_gc"
                    else "memd_snapshots_collected_total",
                    help="unreferenced objects a newer checkpoint replaced, deleted",
                    ns=self.namespace)
        _log.info("namespace %s: %s %s %s", self.namespace, action, target, detail)
        if self._audit_sink is not None and not self._defer_notes:
            self._audit_sink(action, target, detail)
        else:
            self._collected.append(detail)  # audited by StorageEngine.namespace

    def _collect_garbage(self) -> None:
        """Delete segments and index snapshots a committed checkpoint replaced.

        A crash between a compaction's commit and its deletes left the
        segments it replaced on disk for good: never read again (adoption
        needs the manifest to name them), but never removed - a hard delete's
        bytes outlived the purge deadline there. The same holds for an
        index snapshot replaced between its successor's publish and its
        delete. Open - and every purge compaction and clean close (see
        _collect_garbage_now) - deletes every seg-* / index-*.snap object the
        manifest does not reference that is provably OLDER than the newest
        checkpoint: written under an earlier manifest generation (older
        versions stamped none) and, for a segment, folded at or below its
        seq. An object a writer is still producing carries its current
        generation - at least the checkpoint's - so it is never touched;
        neither is a segment without a readable header. Temp files another
        process's interrupted put left beside them go too (they hold the
        payload - records - and nothing else deletes them). Only the
        namespace's lock or lease holder collects (not with
        MEMD_ALLOW_MULTI_PROCESS). Each deletion is counted, logged and
        audited (temp files: counted and logged)."""
        self._refuse_if_read_only("garbage collection")
        if self._uncommitted:
            return   # the manifest on disk may reference what this one dropped
        m = self.manifest
        if m.checkpoint_gen <= 0 or not (self._owner_path or self._owner_lease):
            return
        live = ({s["name"] for s in m.segments} | {m.checkpoint, m.snapshot_name}
                | {(m.vector_snapshot or {}).get("name", "")})
        try:
            keys = self.store.list(f"{self.prefix}/")
        except Exception:  # noqa: BLE001 - collection is retried on every open
            return
        for key in keys:
            name = key.rsplit("/", 1)[-1]
            if name in live:
                continue
            if tmp_is_foreign(name):
                # a put a crash interrupted before its rename: this process
                # holds the namespace, so no one else is writing it
                self.store.delete(key)
                METRICS.inc("memd_tmp_residue_collected_total",
                            help="temp files a crashed put left, deleted", ns=self.namespace)
                _log.info("namespace %s: deleted %s, left by an interrupted put",
                          self.namespace, name)
                continue
            if name.startswith(("index-", "vector-")) and name.endswith(".snap"):
                g = re.search(r"\.g(\d+)\.snap$", name)
                gen = int(g.group(1)) if g else 0
                if gen >= m.checkpoint_gen:
                    continue  # published after the checkpoint: maybe in flight
                self.store.delete(key)
                self.snapshots_collected += 1
                self._note_collected("snapshot_gc", name, {"gen": gen,
                                                           "checkpoint_gen": m.checkpoint_gen})
                continue
            if not name.startswith("seg-"):
                continue
            try:
                raw = self._decrypt_frame(self.store.get(key) or b"")
                head = json.loads(raw[:raw.find(b"\n")])["_seg"]
                gen, fold = int(head.get("gen", 0)), int(head["fold_seq"])
            except Exception:  # noqa: BLE001 - not provably ours or old (or not under this key): keep
                continue
            if gen >= m.checkpoint_gen or fold > m.checkpoint_seq:
                continue  # as new as the checkpoint: a writer may own it
            self.store.delete(key)
            self.segments_collected += 1
            self._note_collected("segment_gc", name, {"fold_seq": fold, "gen": gen,
                                                      "checkpoint_gen": m.checkpoint_gen})

    def take_collected(self) -> list[dict]:
        """Collections (segments, snapshots) since the last call, for the audit ledger."""
        out, self._collected = self._collected, []
        return out

    def _collect_garbage_now(self, defer_audit: bool) -> None:
        """_collect_garbage outside open: after a purge compaction and at a
        clean close. Open used to be the only collector, so an orphan a
        crash left - a segment or snapshot written but never committed,
        newer than the checkpoint at that open - kept hard-deleted text past
        the purge that followed, until the process restarted.

        Held under the namespace lock: a fold committing in the middle would
        make an object it just wrote look older than the new checkpoint.
        Its audit entries are raised after the lock is released, or - with
        defer_audit - left for take_collected (the engine audits them
        outside its own lock). Never fails the caller."""
        with self._lock:
            if self._closed and not self._evicted:
                return  # destroyed: its whole prefix is removed
            self._defer_notes = True
            try:
                self._collect_garbage()
            except Exception as ex:  # noqa: BLE001 - retried at the next purge, close or open
                METRICS.inc("memd_gc_failures_total",
                            help="garbage collections (segments, snapshots) that raised",
                            ns=self.namespace, detail=type(ex).__name__)
            finally:
                self._defer_notes = False
            notes = [] if defer_audit or self._audit_sink is None else self.take_collected()
        for d in notes:
            try:
                self._audit_sink(d["action"], d["target"], d)
            except Exception:  # noqa: BLE001 - the deletion itself already happened
                pass

    # ------------------------------------------------------------------ format 1 -> 2

    def _migrate_legacy(self, ops: list[dict]) -> None:
        """One-time upgrade of a format-1 namespace (see STORE_FORMAT).

        Folds its WAL + ops log, in the order _legacy_events settles, into
        one new segment exactly as a rotate would (ops it cannot retire ride
        in the header), adds what the old binary's own index proves its
        durable data lost (_legacy_index_evidence) and the deletes its audit
        ledger unambiguously records it lost (_legacy_audit_deletes), writes
        the migration report (see StorageEngine.migration_report), then
        commits a format-2 manifest referencing it and deletes the old logs.
        _plan_legacy computes all of it without changing anything.

        Idempotent up to the commit. The manifest put is the commit point,
        and nothing the migration reads is changed before it: a crash (or a
        failed put - ENOSPC - and a retry) before it leaves the format-1
        namespace AND the old local index as they were, so the next open
        migrates again from the same evidence and ends where an
        uninterrupted migration does; the uncommitted segment is never
        adopted and is collected after that commit. (The index used to be
        wiped before the commit: an interrupted migration lost the only copy
        of the deletes and supersedes a format-1 rotate had dropped, and the
        retry resurrected them for good.) A crash after the commit leaves
        only log events at or below the new wal_base_seq, which open skips
        and deletes, and possibly the format-1 index, which open rebuilds
        because no format-2 open stamped it (see _open). The local index is
        rebuilt from the result, so every node serves the same state."""
        self._refuse_if_read_only("a format migration")
        t0 = time.monotonic()
        m = self.manifest
        # a crashed earlier attempt may have left its report: this attempt
        # rewrites it conditionally on the version seen now, under this lease
        if hasattr(self.store, "get_versioned"):
            got = self.store.get_versioned(self._report_key(self.namespace))
            self._report_ver = got[1] if got else None
        _log.info("namespace %s: migrating from store format %d to %d (%d segments, "
                  "%d WAL bytes, %d ops); other namespaces keep serving", self.namespace,
                  m.format, STORE_FORMAT, len(m.segments), m.wal_size, len(ops))
        # (it folds the logs and then deletes them: _legacy_wal_frames refuses
        # what does not read)
        plan = self._plan_legacy(ops, t0)
        kept, out, deferred, fold = plan["kept"], plan["out"], plan["deferred"], plan["fold"]
        report = plan["report"]
        name = f"seg-{ulid_new()}" if kept or out else ""
        if name:
            self._write_segment(name, kept, fold, out, deferred)
            m.segments.append(self._segment_entry(name, kept, fold, "migrate", out))
        # before the commit, so a committed migration always has its report
        # (a retry rewrites it from the same evidence)
        report["migrated_at"] = now_ms()
        self._write_migration_report(report)
        stale_snapshot = m.snapshot_name  # an image of a format-1 index
        m.format = STORE_FORMAT
        m.checkpoint, m.checkpoint_seq = name, fold
        m.checkpoint_gen = m.version + 1  # the generation the commit writes
        m.scrub_seq = fold  # a format-1 cache freed pages without zeroing them
        m.compact_seq = fold  # it folded (and retired) the logs: no older image is valid
        m.seq = m.wal_base_seq = fold
        m.snapshot_name, m.snapshot_seq = "", 0
        m.wal_size = m.ops_size = 0
        bounds = self._log_bounds()
        self._persist_manifest()  # commit point
        # Only now is the old index's evidence durable in the new segment.
        # It is derived: reset it, so no format-1 watermark can make this
        # open skip the new checkpoint.
        self._reset_index()
        self._drop_log(self.wal_key, bounds[0])
        self._drop_log(self.ops_key, bounds[1])
        if stale_snapshot:
            try:
                self.store.delete(self._snapshot_key(stale_snapshot))
            except Exception:  # noqa: BLE001 - unreferenced now; only costs space
                pass
        how = report["order"]
        METRICS.inc("memd_store_migrations_total",
                    help="namespaces migrated to the current store format",
                    ns=self.namespace, order=how)
        if how != "exact":
            _log.warning(
                "namespace %s: format-1 WAL (%d frames) and ops log (%d ops) do not "
                "reconcile with seq %d over wal_base_seq %d; read %s, so a delete "
                "wins over a write it may have followed", self.namespace, report["wal_frames"],
                len(ops), plan["top"], plan["base"], how)
        if report["index_evidence"]:
            _log.warning(
                "namespace %s: kept %d delete/supersede op(s) the local index had "
                "applied but format-1 durable data had lost", self.namespace,
                report["index_evidence"])
        if report["recovered_deletes"]:
            _log.warning(
                "namespace %s: applied %d delete(s) the audit ledger records for records "
                "format-1 durable data still held: %s", self.namespace,
                len(report["recovered_deletes"]),
                ", ".join(d["id"] for d in report["recovered_deletes"]))
        _log.info("namespace %s: committed store format %d at seq %d in %d ms; "
                  "rebuilding the local index from it", self.namespace, STORE_FORMAT, fold,
                  int((time.monotonic() - t0) * 1000))
        self._migrated_t0 = t0

    def _plan_legacy(self, ops: list[dict], t0: float | None = None) -> dict:
        """What migrating this format-1 namespace does, computed without
        changing anything: the folded records ("kept"), the ops the new
        segment carries ("out", "deferred") at seq "fold", and the report
        (see migration_report). _migrate_legacy commits it; a dry run
        (StorageEngine.migration_report) only reads it."""
        t0 = time.monotonic() if t0 is None else t0
        m = self.manifest
        base = m.wal_base_seq
        frames = self._legacy_wal_frames()
        # what the older segments hold, read once for every kind of evidence
        holders: dict[str, list[dict]] = {}
        versions, carried, _ = (self._load_checkpoints(where="migrate-segment", holders=holders)
                                if m.segments else ({}, [], 0))
        top_fold = max((int(s.get("fold_seq", 0)) for s in m.segments), default=0)
        events, how, top = _legacy_events(frames, ops, base, max(m.seq, top_fold),
                                          prior=set(versions))
        idx = self._legacy_index_rows()
        evidence, unproven = self._legacy_index_evidence(ops, frames, versions, carried, idx)
        _log.info("namespace %s: migration read the local index: %d lost delete/supersede "
                  "op(s) kept, %d ms so far", self.namespace, len(evidence),
                  int((time.monotonic() - t0) * 1000))
        intents, led = self._legacy_audit_deletes(ops, frames, versions, carried, holders, idx)
        # both go LAST in history (a delete wins over any write it may have
        # followed) and are folded with the logs, so a record still in the
        # WAL is dropped from the new segment rather than kept in it
        for i, op in enumerate(evidence + intents, 1):
            op["seq"] = top + i
            events.append((op["seq"], op))
        fold = top + len(evidence) + len(intents)
        kept, _pending, _unq, folded, deferred = _fold_events({}, events, now_ms(), force=False)
        out = _carry_forward(folded, kept)
        _log.info("namespace %s: migration folded %d WAL frames and %d ops into %d "
                  "records (%s order) in %d ms", self.namespace, len(frames), len(ops),
                  len(kept), how, int((time.monotonic() - t0) * 1000))
        served = {r.id for r in kept} - set(deferred)
        recovered = {d["id"] for d in led["recovered_deletes"]}
        report = {
            "format_from": m.format,
            "format_to": STORE_FORMAT,
            "order": how,
            "records": len(served),
            "wal_frames": len(frames),
            "ops": len(ops),
            "local_index": idx is not None,
            "index_evidence": len(evidence),
            "recovered_deletes": led["recovered_deletes"],
            "ambiguous_deletes": led["ambiguous_deletes"],
            "legacy_losses": {
                # batch deletes and forget() logged a count, not ids
                "count_only_deletes": led["count_only_deletes"],
                # the old local index had no row for them (warm only): a
                # hard delete an older version lost looks like this - and so
                # does an interrupted rebuild, so they are served
                "served_without_old_index_row": sorted(i for i in unproven
                                                       if i in served and i not in recovered),
                "ledger_entries_past_chain_break": led["unverified_entries"],
            },
            "ledger": led["ledger"],
        }
        return {"kept": kept, "out": out, "deferred": deferred, "fold": fold, "top": top,
                "base": base, "report": report}

    def _legacy_wal_frames(self) -> list[tuple[int | None, list[MemoryRecord]]]:
        """A format-1 WAL as (stamp or None, records) per frame, in log order.
        The rest of a write that a power cut or a kill tore ends it, as a
        format-1 open truncated it. Other bytes that do not read refuse the
        migration, which deletes the log."""
        data = self.store.get(self.wal_key) or b""
        out: list[tuple[int | None, list[MemoryRecord]]] = []
        for at, end, payload, recs in self._walk_wal(data):
            if payload is None:
                if self._unacked(data, at) is None:
                    raise self._gap_refusal(data, at, end, "WAL")
                break
            out.append((_wal_seq(payload), recs))
        return out

    def _legacy_index_rows(self) -> tuple[int, dict[str, tuple]] | None:
        """The format-1 local index this node kept -> (applied_seq, id ->
        (deleted, superseded_by, invalidated_at)), or None without one (a
        cold node, or an index no fold ever stamped)."""
        try:
            applied = int(self.index.get_meta("applied_seq") or 0)
        except ValueError:
            applied = 0
        if applied <= 0:
            return None
        with self.index._lock:
            rows = self.index._con.execute(
                "SELECT id, deleted, superseded_by, invalidated_at FROM records").fetchall()
        return applied, {r[0]: (r[1], r[2], r[3]) for r in rows}

    def _legacy_index_evidence(self, ops: list[dict],
                               frames: list[tuple[int | None, list[MemoryRecord]]],
                               versions: dict[str, tuple[MemoryRecord, int]],
                               carried: list[dict],
                               idx: tuple[int, dict[str, tuple]] | None
                               ) -> tuple[list[dict], set[str]]:
        """Deletes and supersedes the format-1 index proves and its durable
        data lost -> (ops, ids it has no row for).

        A format-1 rotate folded only the WAL, then deleted the ops log: a
        tombstone or supersede whose target already lived in an older
        segment was gone from durable state. The old binary's live index had
        applied it, so its warm open kept hiding the record while a cold
        open or a rebuild served it again. Where this index reflects the
        segment holding an id's newest copy (fold_seq <= its applied_seq)
        and no durable op or frame touches that id, a row it marks deleted
        or superseded is taken at its word - a delete wins. Only such
        restrictions count: a MISSING row proves nothing (an interrupted
        rebuild leaves the watermark over an emptied index), so those ids
        are only returned, for the migration report.

        Every released format-1 build (v0.1.x through v0.2.0) recorded a
        hard delete in its index by DELETING the row - no tombstone, no
        purge marker survives in that SQLite file. So when the old binary was
        killed between a rotate's ops-log delete and its re-append of the
        pending hard deletes, the index cannot tell: the audit ledger can
        (_legacy_audit_deletes). A row the old index still marks deleted -
        the tombstone that precedes every hard delete, where the row removal
        never ran - is kept as a delete here."""
        if idx is None or not versions:
            return [], set()
        applied, rows = idx
        touched = ({_op_target(o) for o in carried + ops}
                   | {r.id for _, recs in frames for r in recs})
        seg = {rid: rec for rid, (rec, held) in versions.items()
               if held <= applied and rid not in touched}
        now = now_ms()
        out: list[dict] = []
        for rid, rec in seg.items():
            row = rows.get(rid)
            if row is None:
                continue
            deleted, sup, inv = row
            at = int(inv) if inv is not None else now
            if deleted:
                out.append({"op": "tombstone", "id": rid, "at": at})
            elif sup is not None and sup != rid and not rec.time.superseded_by:
                out.append({"op": "supersede", "old": rid, "new": sup, "at": at})
        return out, {rid for rid in seg if rid not in rows}

    # A ledger delete is applied only on unambiguous evidence (see
    # _legacy_audit_deletes); these name the entries it reads.
    _LEDGER_DELETES = ("hard_delete", "delete")
    _LEDGER_COUNT_ONLY = ("delete_batch", "hard_delete_batch", "forget")
    _LEDGER_RESTORE_MARKERS = ("import", "restore")
    _LEDGER_FUTURE_SLACK_MS = 5 * 60 * 1000

    def _legacy_audit_deletes(self, ops: list[dict],
                              frames: list[tuple[int | None, list[MemoryRecord]]],
                              versions: dict[str, tuple[MemoryRecord, int]],
                              carried: list[dict],
                              holders: dict[str, list[dict]],
                              idx: tuple[int, dict[str, tuple]] | None
                              ) -> tuple[list[dict], dict]:
        """Deletes the namespace's audit ledger records that format-1
        durable data lost, as ops for the migration to apply last (a delete
        wins) -> (ops, report).

        The old facade appended `hard_delete` / `delete` (target: the record
        id) to the audit ledger after the ops were durable. A hard delete a
        format-1 fold lost (killed between deleting the ops log and
        re-appending the pending hard deletes) survives nowhere else - the
        old index removed the row. But a ledger entry is weaker evidence than
        durable data, and deleting a record the user still has is worse than
        serving one they deleted, so the newest delete entry for an id that
        durable data still holds is applied (a tombstone, and for a hard
        delete a purge due now) only if ALL of these hold:

          (c) the hash chain verifies up to it (nothing past a break counts);
          (a) it is this namespace's: its own `ns` field says so, or - no
              released build wrote one, and v0.1 filed every namespace's
              entries in the facade default namespace's ledger - no other
              namespace under the data root holds the id;
          (b) nothing shows the id was written after it: no later ledger
              entry for it (an add, a remember) and no restore/import marker
              after it; no copy ingested after it; no copy in the current
              WAL (the fold that lost the delete deleted the WAL before the
              ops log, so every frame there was written after it); no copy
              in a segment a rotate wrote after it; the old local index does
              not still serve it; and it is not dated in the future - nor
              after the logs were last reset (the ops log holds an op older
              than it, or the fold that set the current base predates it):
              no fold since could have lost it;
          and durable data no longer has a delete op for the id - if it does,
          nothing was lost, and replaying it in its place in history keeps
          a restore that followed it.

        Anything else is ambiguous: the record is kept, logged as a warning
        with its id and listed in the migration report. Batch and forget
        entries carry a count, not ids, and an entry a crash lost from the
        buffered ledger (flush_every > 1) is gone: neither can be recovered
        (the report lists the former)."""
        from memd.storage.audit import read_verified

        rep: dict = {"recovered_deletes": [], "ambiguous_deletes": [],
                     "count_only_deletes": [], "unverified_entries": 0,
                     "ledger": {"readable": True}}
        key = f"{self.prefix}/audit"
        try:
            led = read_verified(self.store, key, self.envelope)
        except Exception as ex:  # noqa: BLE001 - an unreadable ledger: nothing to apply
            if not self._PREVIEW:
                _log.error("namespace %s: audit ledger unreadable (%s): no deletes recovered "
                           "from it", self.namespace, type(ex).__name__)
                METRICS.inc("memd_migration_audit_unverified_total",
                            help="migrations whose audit ledger failed hash-chain verification",
                            ns=self.namespace)
            rep["ledger"] = {"readable": False, "error": type(ex).__name__}
            return [], rep
        entries = led.entries
        rep["ledger"] = {"readable": True, "entries": led.total, "verified_entries": len(entries),
                         "chain_intact": led.ok}
        rep["unverified_entries"] = led.total - len(entries)
        if not led.ok and not self._PREVIEW:
            _log.error(
                "namespace %s: audit ledger hash chain BROKEN after entry %d of %d "
                "(tampered, or forked by an older build): deletes recorded past the "
                "break are NOT applied by this migration - review them", self.namespace,
                len(entries), led.total)
            METRICS.inc("memd_migration_audit_unverified_total",
                        help="migrations whose audit ledger failed hash-chain verification",
                        ns=self.namespace)
        # the newest delete entry per id since its last write, in chain order
        newest: dict[str, tuple[int, dict, bool]] = {}  # id -> (index, entry, any hard)
        wrote: dict[str, str] = {}   # id -> a write the ledger records after its delete
        marker = -1                  # index of the newest restore/import marker
        for i, e in enumerate(entries):
            act, rid = e.get("action"), e.get("target")
            if act in self._LEDGER_COUNT_ONLY:
                detail = e.get("detail") if isinstance(e.get("detail"), dict) else {}
                rep["count_only_deletes"].append({
                    "action": act, "ts": e.get("ts"),
                    "count": detail.get("count", detail.get("deleted"))})
                continue
            if act in self._LEDGER_RESTORE_MARKERS:
                marker = i
            if not isinstance(rid, str) or not rid:
                continue
            ns = e.get("ns")
            if ns is not None and ns != self.namespace:
                continue  # another namespace's entry
            if act in self._LEDGER_DELETES:
                hard = act == "hard_delete" or (rid in newest and rid not in wrote
                                                and newest[rid][2])
                newest[rid] = (i, e, hard)
                wrote.pop(rid, None)
            elif rid in newest and act != "search":
                wrote[rid] = act
        # entries past a break name deletes this migration will not apply
        past = [e for e in led.unverified
                if e.get("action") in self._LEDGER_DELETES and isinstance(e.get("target"), str)]
        if not newest and not past:
            return [], rep
        # every durable copy of an id: (record, where) - where is "wal" or a segment entry
        copies: dict[str, list[tuple[MemoryRecord, dict | None]]] = {}
        for rid, (rec, _) in versions.items():
            copies.setdefault(rid, []).append((rec, None))
        for _s, recs in frames:
            for r in recs:
                copies.setdefault(r.id, []).append((r, {"name": "wal"}))
        deleted_ops = {_op_target(o) for o in carried + ops
                       if o.get("op") in ("tombstone", "hard_delete")}
        scheduled = {o.get("id") for o in carried + ops if o.get("op") == "hard_delete"}
        now = now_ms()
        # When the logs were last reset: a delete after that still has its
        # ops in them, so only a delete before it can have been lost. The
        # ops log holds nothing older than the fold that reset it, and the
        # newest segment dates that fold if it wrote the current base.
        oldest_op = min((a for a in map(_op_at, ops) if a is not None), default=None)
        last = max(self.manifest.segments, key=lambda g: int(g.get("fold_seq", 0)), default=None)
        last_fold = None
        if last is not None and int(last.get("fold_seq", 0)) == self.manifest.wal_base_seq:
            try:
                last_fold = ulid_ts_ms(str(last.get("name", ""))[4:])
            except ValueError:
                pass

        def ambiguous(rid: str, e: dict, why: str) -> None:
            rep["ambiguous_deletes"].append({"id": rid, "action": e.get("action"),
                                             "ts": e.get("ts"), "reason": why})

        for e in past:
            rid = e["target"]
            if rid in copies and rid not in deleted_ops and rid not in newest:
                ambiguous(rid, e, "recorded past a break in the ledger's hash chain")
        cands: list[tuple[str, int, dict, bool, int, list]] = []
        for rid, (i, e, hard) in newest.items():
            held = copies.get(rid)
            if not held or rid in deleted_ops:
                continue  # nothing durable holds it, or durable history still deletes it
            try:
                ts = int(e.get("ts"))
            except (TypeError, ValueError):
                ambiguous(rid, e, "the entry has no usable time")
                continue
            cands.append((rid, i, e, hard, ts, held))
        # (a): an entry without a namespace of its own may be another's
        elsewhere = self._ids_elsewhere({c[0] for c in cands if c[2].get("ns") is None})
        for rid, i, e, hard, ts, held in cands:
            why: list[str] = []
            if e.get("ns") is None and rid in elsewhere:
                why.append("the entry names no namespace and namespace(s) "
                           f"{', '.join(elsewhere[rid])} also hold the id")
            # (b): anything that says the id was written after it
            if rid in wrote:
                why.append(f"the ledger records a later {wrote[rid]} of it")
            if marker > i:
                why.append("the ledger records a restore/import after it")
            if any(r.time.t_ingested > ts for r, _ in held):
                why.append("a copy was ingested after it")
            if any(w is not None and w["name"] == "wal" for _, w in held):
                why.append("a copy was written to the WAL after the fold that lost it")
            if any(_rotated_after(h, ts) for h in holders.get(rid, ())):
                why.append("a copy was folded into a segment a rotate wrote after it")
            if oldest_op is not None and oldest_op < ts:
                why.append("no fold since could have lost it (the ops log holds an older op)")
            elif last_fold is not None and last_fold < ts:
                why.append("no fold since could have lost it (the newest fold predates it)")
            if ts > now + self._LEDGER_FUTURE_SLACK_MS:
                why.append("the entry is dated in the future")
            if (idx is not None and rid in idx[1] and not idx[1][rid][0]
                    and rid in versions and versions[rid][1] <= idx[0]):
                why.append("the old local index still serves it")
            if why:
                ambiguous(rid, e, "; ".join(why))
            else:
                rep["recovered_deletes"].append({"id": rid, "action": e.get("action"),
                                                 "ts": ts, "hard": hard})
        if rep["ambiguous_deletes"] and not self._PREVIEW:
            _log.warning(
                "namespace %s: the audit ledger records %d delete(s) of records durable data "
                "still holds that this migration did NOT apply (the evidence is ambiguous, "
                "so they stay live - review them with `memd migrate --report`): %s",
                self.namespace, len(rep["ambiguous_deletes"]),
                "; ".join(f"{d['id']} ({d['reason']})" for d in rep["ambiguous_deletes"]))
            METRICS.inc("memd_migration_ambiguous_deletes_total",
                        len(rep["ambiguous_deletes"]),
                        help="ledger deletes a migration kept live on ambiguous evidence",
                        ns=self.namespace)
        out: list[dict] = []
        for d in rep["recovered_deletes"]:
            out.append({"op": "tombstone", "id": d["id"], "at": d["ts"]})
            if d["hard"] and d["id"] not in scheduled:
                out.append({"op": "hard_delete", "id": d["id"], "deadline": now})
        return out, rep

    def _ids_elsewhere(self, ids: set[str]) -> dict[str, list[str]]:
        """Which of `ids` another namespace under this store holds -> id ->
        namespaces. Every durable object there is searched (WAL, ops log,
        every segment); one this node cannot read counts as holding them all
        - it cannot be ruled out."""
        found: dict[str, set[str]] = {}
        if not ids:
            return {}
        try:
            keys = self.store.list("ns/")
        except Exception:  # noqa: BLE001 - nothing can be ruled out
            return {rid: ["?"] for rid in ids}
        for key in keys:
            parts = key.split("/")
            if len(parts) != 3 or parts[1] == self.namespace:
                continue
            other, name = parts[1], parts[2]
            if name not in ("wal", "ops") and not name.startswith("seg-"):
                continue
            try:
                text = self._plaintext_of(other, name, self.store.get(key) or b"")
            except Exception:  # noqa: BLE001 - unreadable: cannot be ruled out
                text = None
            for rid in ids:
                if text is None or rid.encode() in text:
                    found.setdefault(rid, set()).add(other)
        return {rid: sorted(v) for rid, v in found.items()}

    def _plaintext_of(self, ns: str, name: str, blob: bytes) -> bytes | None:
        """Another namespace's WAL, ops log or segment, decrypted with ITS
        key (None: it has none this node can use)."""
        env = self.envelope
        if not env.enabled or blob[:1] == b"{":
            return blob
        if not env.has_key(ns):
            return None  # never mint a key for a namespace just to read it
        if name.startswith("seg-"):
            return env.decrypt(ns, blob)
        return b"\n".join(env.decrypt(ns, fr) for fr in _frame_iter(blob))

    # ------------------------------------------------------- migration report

    @staticmethod
    def _report_key(namespace: str) -> str:
        return f"ns/{namespace}/migration-report.json"

    def _write_migration_report(self, report: dict) -> None:
        self._refuse_if_read_only("writing a migration report")
        data = json.dumps(report, sort_keys=True).encode()
        if self.envelope.enabled:
            data = self.envelope.encrypt(self.namespace, data)
        key = self._report_key(self.namespace)
        if not hasattr(self.store, "put_if_match"):
            self.store.put(key, data)
            return
        # conditional like every in-place rewrite: on the version this
        # migration started from (read at open, under the fresh lease)
        try:
            self.store.put_if_match(key, data, getattr(self, "_report_ver", None))
        except PreconditionFailed as ex:
            self._lose_ownership(ex)

    @classmethod
    def read_migration_report(cls, store: ObjectStore, namespace: str,
                              envelope: KeyEnvelope | None = None) -> dict | None:
        """The report the format-1 migration of `namespace` wrote, or None
        (created by this version, or migrated before reports existed)."""
        raw = store.get(cls._report_key(namespace))
        if not raw:
            return None
        if raw[:1] != b"{" and envelope is not None and envelope.enabled:
            raw = envelope.decrypt(namespace, raw)
        return json.loads(raw)

    def _log_bytes(self, key: str) -> bytes:
        """A log, without what a failed append left at its end (_cut_log_back)."""
        return (self.store.get(key) or b"")[:self._log_cuts.get(key)]

    def _read_ops(self, repair: bool = False, data: bytes | None = None) -> list[dict]:
        """The ops log, parsed (see _scan_ops). repair=True - open, before
        this session appends anything - also cuts a damaged tail off,
        durably, the way the WAL's torn tail is: an op appended behind a torn
        record was invisible to every reader and lost at the next rotate.
        Format 2: an op at or below wal_base_seq is one a checkpoint already
        folded (left by a fold or migration that crashed after its commit).

        A record skipped as damaged, or a tail about to be cut, must be a
        torn one: a COMPLETE frame there that does not read is an op under
        another key (see KeyCustodyError), a ciphertext read with encryption
        off, or damage - and every fold deletes this log - so it is refused
        here, whether or not this read repairs (see _frame_fault). `data`:
        the log as the caller already read it."""
        if data is None:
            data = self._log_bytes(self.ops_key)
        ops, good_end, kept, torn = self._sound_ops(data, repair or self._PREVIEW)
        if torn:
            self._ops_cut_seq = torn[0]["seq"]
        if repair and kept and self._has_log_writer():
            first, last = _op_batch(kept[-1])
            if last != kept[-1]["seq"]:
                self._ops_shortened = first, last
        if repair and good_end < len(data):
            self.store.truncate(self.ops_key, good_end)
            METRICS.inc("memd_ops_log_repairs_total",
                        help="ops logs whose damaged tail was cut off at open",
                        ns=self.namespace)
            _log.warning("namespace %s: cut %d damaged byte(s) off the ops log tail",
                         self.namespace, len(data) - good_end)
        if self.manifest.format >= STORE_FORMAT:
            base = self.manifest.wal_base_seq
            ops = [o for o in ops if int(o.get("seq", 0)) > base]
        return ops

    def _sound_ops(self, data: bytes, cut: bool, start: int = 0, base: int = 0
                   ) -> tuple[list[dict], int, list[dict], list[dict]]:
        """The ops log from byte `start` of `data` on (which begins at byte
        `base` of the log), vetted -> (ops, where they end, the same as they
        were logged, those of a torn append). With `cut`, an append that is
        torn, or that the writer is still at work on, ends the log before it."""
        damaged: list[tuple[int, int]] = []
        spans: list[tuple[int, dict]] = []
        ops, good_end = self._scan_ops(data, damaged, spans, start)
        torn = self._torn_batch(data, spans, damaged, good_end, base) if cut else None
        kept = len(spans)
        if torn is None:
            damaged.append((good_end, len(data)))
        else:
            good_end, hole = torn
            kept = sum(at < good_end for at, _ in spans)
            ops = ops[:kept]
            damaged = [d for d in damaged if d[0] < hole]   # (no power cut did that)
        self._vet_ops(data, damaged, spans)
        logged = [op for _at, op in spans]
        return ops, good_end, logged[:kept], logged[kept:]

    def _vet_ops(self, data: bytes, unread: list[tuple[int, int]], spans: list[tuple[int, dict]]) -> None:
        """Refuse a part of the ops log that did not read (`unread`) if it
        can hold ops that were acknowledged (see _gap_refusal).

        An older build did not cut off an op that a power cut tore: it went
        on behind it. Such a part has an op of an older build (one without
        "batch") behind it, starts as an op (_starts_a_frame) and is cut
        short. If it starts with zeros up to the end of a sector, only these
        and the end of the op that began in them are there. A refusal
        protects nothing then. _scan_ops logs and counts such a part, and it
        is not cut."""
        newest_old = -1
        if self._has_log_writer():   # (else no op has a "batch", and no append is torn)
            newest_old = max((s for s, op in spans if "batch" not in op), default=-1)
        for a, b in unread:
            if a < b <= newest_old:
                zeros = _zeros_end(data, a, b)
                if zeros == b:
                    continue
                hole = zeros - a >= 4   # (fewer can be the start of a length)
                if hole:   # it ends with a sector: what is behind that is vetted
                    a = max(a, zeros // 512 * 512)
                if (_frame_end(data, a) > b and (hole or self._starts_a_frame(data, a, b))
                        and self._op_in(data[a + 4 : b]) is None):
                    continue   # (one that reads as a whole has only a damaged length)
            if a < b:
                raise self._gap_refusal(data, a, b, "ops")

    def _parse_op(self, data: bytes, i: int) -> tuple[dict, int] | None:
        """The op framed at offset i -> (op, end offset), or None."""
        if i + 4 > len(data):
            return None
        end = i + 4 + int.from_bytes(data[i : i + 4], "big")
        if end == i + 4 or end > len(data):
            return None
        op = self._op_in(data[i + 4 : end])
        return None if op is None else (op, end)

    def _op_in(self, frame: bytes) -> dict | None:
        try:
            op = json.loads(self._decrypt_frame(frame))
        except (ValueError, KeyCustodyError):  # JSONDecodeError, UnicodeDecodeError, no auth
            # (_read_ops decides whether a complete frame that does not
            # decrypt is damage; resynchronizing probes arbitrary offsets)
            return None
        if not isinstance(op, dict) or not isinstance(op.get("seq"), int):
            return None
        # One flipped bit in the name of a field leaves valid JSON. memd never
        # logs an op without these: such a frame is damaged.
        kind = op.get("op")
        return op if isinstance(kind, str) and all(k in op for k in _OP_NEEDS.get(kind, ())) else None

    def _torn_batch(self, data: bytes, spans: list[tuple[int, dict]],
                    damaged: list[tuple[int, int]], good_end: int, base: int = 0
                    ) -> tuple[int, int] | None:
        """If a power cut (or a write cut short) tore the last append to the
        ops log: (where to cut the log, where the torn part starts). None if
        none did. (`data` begins at byte `base` of the log.)

        One append is one fsync, and a delete of many records is one append
        of many ops: a part of them on the disk is a delete that was never
        acknowledged, half applied. Each op of such a batch names its first
        and last seq and the offset where it starts ("batch"), so an
        incomplete one goes as a whole.

        But only if something is torn. A batch without its last ops at the
        end of a log that reads to its last byte can also be one of which an
        operator removed the damaged last op, as SECURITY.md says, and its
        deletes were acknowledged. Nothing tells the two apart, so its ops
        stay, and the open closes it off (_close_off_ops).

        An op that reads behind the hole proves that all before its own
        append was durable. If the hole starts there, it is damage, for
        _vet_ops. So is a complete record without a hole."""
        if not self._has_log_writer() or _plaintext(data):
            return None
        n = len(data)

        def torn_from(op: dict, at: int) -> bool:
            """Can `at` be in the same append as `op`, which is behind it?"""
            b = op.get("batch")
            return isinstance(b, list) and len(b) == 3 and int(b[2]) <= base + at

        def begin(k: int, at: int) -> int:
            """`at`, or the start of the batch of spans[k] if ops of it are
            missing behind it."""
            if k < 0 or _op_batch(spans[k][1])[1] == spans[k][1]["seq"]:
                return at
            return min(s for s, op in spans if _op_batch(op) == _op_batch(spans[k][1]))

        cut = None
        for a, b in damaged + [(good_end, n)]:
            if a >= b or not (self._first_torn(data, a, b)
                              and all(torn_from(op, a) for s, op in spans if s >= b)):
                continue
            cut = begin(sum(s < a for s, _ in spans) - 1, a), a
            break
        return None if cut is None or base + cut[0] < self._proven.get(self.ops_key, 0) else cut

    def _close_off_ops(self, first: int, last: int) -> None:
        """(open) The ops log ends with a part of the append of the ops
        `first` to `last`, and it stays (see _torn_batch). Put an op that
        does nothing behind it. Then a later append that a power cut tears
        does not make this one look torn, and cut it off with its deletes.
        The file is replaced as a whole: an append here could itself be the
        one that is torn."""
        data = self.store.get(self.ops_key) or b""
        self.manifest.seq += 1
        seq = self.manifest.seq
        op = {"op": "ignored", "seq": seq, "batch": [seq, seq, len(data)]}
        payload = json.dumps(op, separators=(",", ":")).encode()
        self.store.put(self.ops_key, data + _frame_encode(self.envelope.encrypt(self.namespace, payload)))
        METRICS.inc("memd_ops_log_short_appends_total",
                    help="opens that found an append to the ops log without its last ops, and kept it",
                    ns=self.namespace)
        _log.warning("namespace %s: the last append to the ops log (%d op(s), from seq %d) is not complete: "
                     "its last op(s) are missing, and nothing is damaged. A power cut interrupted a delete, or "
                     "a damaged frame was removed. The ops that are there stay in effect; do the last delete "
                     "again", self.namespace, last - first + 1, first)

    def _first_torn(self, data: bytes, a: int, b: int) -> bool:
        """Whether the record at `a`, the first of data[a:b], which do not
        read, is torn: cut short by the end of the log, or with a hole."""
        size = int.from_bytes(data[a : a + 4], "big")
        end = a + 4 + size
        if end > b or a + 4 > b:
            # (no length starts with a "{": what is left of a one-blob log. And
            # an op that is all there has a damaged length.)
            return (b == len(data) and data[a] != 0x7B and self._starts_a_frame(data, a, b)
                    and self._op_in(data[a + 4 : b]) is None)
        if not size:   # (the hole took the length)
            return self._hole(data, a, min(b, ((a + 3) // 512 + 1) * 512))
        # A length that leads to another record is right, and an op can be
        # shorter than 256 bytes: three zero bytes are then no hole
        leads = end == b or (data[end : end + 2] == b"\0\0" and any(data[end + 2 : end + 4]))
        return self._hole(data, a, end, 3 if leads else 2)

    def _starts_a_frame(self, log: bytes, at: int, stop: int) -> bool:
        """Whether log[at:stop], whose length leads past its end, starts as
        every frame does: with `{"` behind the length, in plaintext or
        decrypted. A torn write keeps its first bytes. Only those tell nothing
        that are in a sector that it lost (zeros), or that the cut took - and
        then what is left is shorter than any frame."""
        head = log[at + 4 : min(at + 18, stop)]   # (a nonce, and two bytes)

        def lost(i: int) -> bool:
            sector = i // 512 * 512
            return not any(log[max(at, sector) : min(stop, sector + 512)])
        if all(got == want or lost(at + 4 + i) for i, (got, want) in enumerate(zip(head, b'{"'))):
            return True
        env, ns = self.envelope, self.namespace
        return env.enabled and env.has_key(ns) and (
            len(head) < 14 or lost(at + 4) or lost(at + 17) or env.open_as_objects(ns, [head])[0])

    def _scan_ops(self, data: bytes, damaged: list[tuple[int, int]] | None = None,
                  spans: list[tuple[int, dict]] | None = None, start: int = 0) -> tuple[list[dict], int]:
        """Parse an ops log -> (ops, end of the last op that parsed).

        A record that does not parse - a torn append, garbage - is skipped by
        resynchronizing on the next offset that parses as a LATER op. Older
        versions never repaired this log, so after a torn append they kept
        appending (and acking) ops behind it; stopping at the tear, as the
        length framing alone would, hid those acked deletes and the next
        rotate dropped them. A torn tail has nothing behind it and ends the
        log. `damaged`, if given, collects the (start, end) of every record
        skipped that way, and `spans` the (start, op) of every one that reads."""
        if data[:1] == b"{":  # legacy single blob
            try:
                return [_usable_op(json.loads(self._decrypt_frame(data)))], len(data)
            except (ValueError, KeyCustodyError):
                pass   # what is left of a damaged op can start with a "{" too
        ops: list[dict] = []
        i = good_end = start
        last = 0
        while i < len(data):
            got = self._parse_op(data, i)
            if got is None:
                METRICS.inc("memd_storage_parse_errors_total", where="ops-replay", ns=self.namespace)

                def later(frame: bytes, past: int = last) -> dict | None:
                    op = self._op_in(frame)
                    return op if op is not None and op["seq"] > past else None
                found = find_frame(data, i + 1, self.envelope, self.namespace, later)
                if found is None:
                    break  # nothing behind it parses: a torn tail
                j, end, op = found
                got = op, end
                if damaged is not None:
                    damaged.append((i, j))
                METRICS.inc("memd_ops_log_salvaged_total",
                            help="ops recovered from behind a damaged ops-log record",
                            ns=self.namespace)
                _log.warning("namespace %s: ops log damaged at byte %d; "
                             "resynchronized at byte %d", self.namespace, i, j)
                i = j
            if spans is not None:
                spans.append((i, got[0]))
            op, i = got
            ops.append(_usable_op(op))
            last = max(last, op["seq"])
            good_end = i
        return ops, good_end

    def _load_checkpoints(self, applied: int = 0, where: str = "segment-load",
                          holders: dict[str, list[dict]] | None = None,
                          unreadable: list[dict] | None = None,
                          segments: list[dict] | None = None,
                          missing: list[dict] | None = None,
                          ) -> tuple[dict[str, tuple[MemoryRecord, int]], list[dict], int]:
        """Segment state for a fold -> (versions, carried ops, max fold_seq).

        versions maps id -> (record, fold_seq) for the NEWEST segment holding
        it, over segments an index at `applied` does not reflect yet (all of
        them when applied is 0). carried = ops earlier rotates could not
        retire; the headers of already-reflected segments are read too when
        they hold hard deletes, because those are the purge schedule.
        `holders`, if given, collects id -> every segment entry holding it.

        A segment that cannot be read is skipped and counted, and
        `unreadable`, if given, collects its entry so a compaction KEEPS it
        (quarantined in place) instead of replacing - deleting - it. That
        includes one that does not authenticate once the key in hand is
        proven to be this data's (see _verify_key): damage, or an object that
        before that - a preview, which proves nothing - it
        raises KeyCustodyError instead.

        `segments` replaces the manifest's list (a read replica loads the
        ones it has not caught up on); `missing`, if given, collects a
        referenced segment the store does not have - for a replica the sign
        that a fold committed and deleted it meanwhile. For the namespace's
        writer it is damage like any other (a partial restore, a lost
        object): counted, logged and `unreadable`. Skipping it with no sign
        let the next compaction drop the reference, and garbage collection
        then delete the file once it was restored."""
        versions: dict[str, tuple[MemoryRecord, int]] = {}
        src_fold: dict[str, int] = {}  # newest segment wins, by fold_seq
        carried: list[dict] = []
        max_fold = 0
        for seg in self.manifest.segments if segments is None else segments:
            data = self.store.get(f"{self.prefix}/{seg['name']}")
            if data is None:
                if missing is not None:
                    missing.append(seg)
                    continue
                METRICS.inc("memd_storage_parse_errors_total",
                            where=where, ns=self.namespace, detail="missing")
                _log.warning("namespace %s: segment %s is missing from the store; its records are "
                             "not served, and its reference is kept: restore the object from a "
                             "backup", self.namespace, seg["name"])
                if unreadable is not None:
                    unreadable.append(seg)
                continue
            fold = int(seg.get("fold_seq", 0))
            max_fold = max(max_fold, fold)
            reflected = applied > 0 and fold <= applied
            if reflected and not seg.get("purges"):
                continue  # already reflected in this index
            # NOTE: segment parsing returns a TUPLE. A site that once iterated
            # it directly raised AttributeError on every segment, was silently
            # swallowed, and fresh-cache recovery recovered NOTHING from
            # segments. Unpack explicitly; parse failures degrade per-segment.
            try:
                recs, _fold_seq, ops, before = self._segment_parse(data, header_only=reflected)
            except Exception as ex:  # noqa: BLE001 - corrupt segment: skip, count, survive
                if isinstance(ex, KeyCustodyError) and not getattr(self, "_key_ok", False):
                    raise self._custody_refusal("segment", (
                        f"namespace {self.namespace!r}: segment {seg['name']} does not decrypt "
                        "with this process's data key - the key is not the one it was written "
                        "with. Refusing to read past it; nothing was truncated or deleted")) from ex
                METRICS.inc("memd_storage_parse_errors_total",
                            where=where, ns=self.namespace,
                            detail=type(ex).__name__)
                _log.warning("namespace %s: segment %s is damaged (%s: %s); skipped, and kept",
                             self.namespace, seg["name"], type(ex).__name__,
                             "does not authenticate under the verified data key"
                             if isinstance(ex, KeyCustodyError) else "does not parse")
                if unreadable is not None:
                    unreadable.append(seg)
                continue
            carried.extend(ops)
            for rec in recs:
                if holders is not None:
                    holders.setdefault(rec.id, []).append(seg)
                if src_fold.get(rec.id, -1) <= fold:
                    src_fold[rec.id] = fold
                    versions[rec.id] = (rec, _held(rec.id, fold, before))
        return versions, carried, max_fold

    def _read_frame(self, frame: bytes) -> tuple[bytes, list[MemoryRecord]] | None:
        """A WAL frame as (payload, records); None if it does not read."""
        if not frame:
            return None   # memd writes no empty frame
        try:
            payload = self._decrypt_frame(frame)
        except KeyCustodyError:   # (a key provider that does not answer is no damage)
            return None
        try:
            return payload, records_from_jsonl(payload)
        except Exception:  # noqa: BLE001 - JSON, UTF-8, schema: _frame_fault tells
            return None

    def _walk_wal(self, wal: bytes, start: int = 0
                  ) -> Iterator[tuple[int, int, bytes | None, list[MemoryRecord]]]:
        """The WAL from the frame at `start` on, without a hole: each part as
        (start, end, payload, records). A part that does not read has None for
        its payload. This is the ONE way to read the log.

        The length in front of a frame can be damaged like any other byte. So
        a frame that does not read is not skipped by its length: the part ends
        where the next frame that reads begins, or with the log. Only if the
        lengths lead exactly there, each frame on the way is a part of its
        own: their lengths are right, and their contents are damaged.

        What such a part is, the caller decides: _unacked (the rest of a write
        that nobody acknowledged) or _gap_refusal (damage)."""
        if start == 0 and _plaintext(wal):   # a legacy single blob
            got = self._read_frame(wal)
            yield 0, len(wal), *(got or (None, []))
            return
        at = start
        while at < len(wal):
            end = _frame_end(wal, at)
            got = self._read_frame(wal[at + 4 : end]) if at + 4 < end <= len(wal) else None
            if got is None:
                found = find_frame(wal, at + 1, self.envelope, self.namespace, self._read_frame)
                end = found[0] if found else len(wal)
                yield from ((a, b, None, []) for a, b in self._parts(wal, at, end))
                if found is None:
                    return
                at, end, got = found
            yield at, end, *got
            at = end

    @staticmethod
    def _parts(log: bytes, at: int, end: int) -> list[tuple[int, int]]:
        """log[at:end], which does not read, frame by frame if the lengths in
        it are right (they lead to its end), else as a whole."""
        frames, stop = _chain(log[:end], at)
        return frames if frames and stop == end else [(at, end)]

    def _scan_wal(self, wal: bytes, applied: int
                  ) -> tuple[list[tuple[int, list[MemoryRecord]]], int, int, int, tuple[int, int] | None]:
        """Frames past the watermark -> (frames, good_end, n_frames, last_seq,
        gap). `gap` is the first part that does not read (see _walk_wal), and
        good_end where it starts; None if there is none.

        Seqs grow along the log, so the first frame past `applied` is found by
        bisection: a warm open decrypts O(log n) frames instead of all of them.
        The bisection goes by the lengths. Behind a damaged one they lead to
        garbage, and the bisection finds that: it reads the last frame, or one
        past `applied`, from which on all is read. A frame that it reads was
        found by right lengths. (If the lengths lead to the end of the log,
        they are right: a frame up to `applied` then need not parse.)"""
        frames, stop = _chain(wal)
        lo, hi, last_seq = 0, len(frames), 0
        while lo < hi:
            mid = (lo + hi) // 2
            frame = wal[frames[mid][0] + 4 : frames[mid][1]]
            try:
                payload = self._decrypt_frame(frame)
            except KeyCustodyError:
                break   # it, or one between it and the last one that read
            if stop < len(wal) and self._read_frame(frame) is None:
                break
            seq = _frame_seq(payload)
            if seq <= applied:
                lo, last_seq = mid + 1, seq
            else:
                hi = mid
        good_end = frames[lo - 1][1] if lo else 0
        n = lo
        out: list[tuple[int, list[MemoryRecord]]] = []
        for at, end, payload, recs in self._walk_wal(wal, good_end):
            if payload is None:
                return out, good_end, n, last_seq, (at, end)
            last_seq = _frame_seq(payload)
            if last_seq > applied:
                out.append((last_seq, recs))
            good_end, n = end, n + 1
        return out, good_end, n, last_seq, None

    def _never_durable(self, wal: bytes) -> int | None:
        """Where the part of a WAL file that no fsync ever covered begins,
        when a power cut left it with holes; None when nothing shows that.
        Looks only at frames with zeros in them and at the last one, so that
        it finds a hole also where a warm open does not read (_unacked tells
        a hole from damage)."""
        n = len(wal)
        if not n or _plaintext(wal) or not self._has_log_writer():
            return None
        if n <= self._proven.get(self.wal_key, 0):
            return None   # (the last clean close saw all of it durable)
        zeros = wal.find(bytes(8))   # (frames without any are not looked at)
        i = 0
        while i + 4 <= n:
            end = _frame_end(wal, i)
            if end > n:
                return None   # cut short, or a damaged length: _scan_wal finds it
            if end == i + 4 or end == n or 0 <= zeros < end:
                if self._torn_by_hole(wal, i) and self._read_frame(wal[i + 4 : end]) is None:
                    break
                if end == i + 4:
                    return None
                zeros = wal.find(bytes(8), end)
            i = end
        else:
            return None
        whole = self._unacked(wal, i)
        if whole is None:
            return None
        METRICS.inc("memd_wal_torn_writes_total",
                    help="opens that found an unacknowledged write torn by a power cut in the WAL",
                    ns=self.namespace)
        _log.warning("namespace %s: the WAL has a hole at byte %d that no later write shows to have been "
                     "fsynced: a write that a power cut tore. The last %d byte(s) are dropped, with %d "
                     "complete frame(s) behind the hole", self.namespace, i, n - i, whole)
        return i

    def _torn_by_hole(self, wal: bytes, at: int) -> bool:
        """Whether the frame at `at`, whose length fits, lost a sector."""
        end = _frame_end(wal, at)
        if end == at + 4:   # (the hole took the length)
            return self._hole(wal, at, min(len(wal), ((at + 3) // 512 + 1) * 512))
        if self._hole(wal, at, end):
            return True
        # Only the first 1 to 3 bytes of the length were in the lost sector.
        # They are zero in most frames. In a large one they are not: the
        # length is then too short, and what is left of it still tells where
        # the log ends.
        head = 512 - at % 512
        size, left = len(wal) - at - 4, end - at - 4
        return (head < 4 and not any(wal[at : at + head]) and size > left
                and size % (1 << 8 * (4 - head)) == left)

    def _unacked(self, wal: bytes, at: int, base: int = 0) -> int | None:
        """Whether wal[at:], which begins with a part that does not read, can
        be what a power cut or a kill left of writes that nobody acknowledged:
        the number of complete frames in it, else None - it is damage, and may
        hold acknowledged writes. (`wal` begins at byte `base` of the log, at
        the start of a sector.)

        The kernel writes the pages of a file in any order, and its size
        before them. So a power cut can leave the frames that waited for
        their fsync cut short, or at their full length with zeros for the
        sectors that did not make it. Such a frame was never acknowledged, nor
        was one behind it: the fsync that an acknowledgment waits for covers
        all that is before it. Nothing else that does not read is torn: a
        frame with another content, or a length that leads elsewhere.

        A sector that a disk lost AFTER its fsync reads the same, and what
        it held was acknowledged. Three things tell it apart: the last clean
        close noted that it was durable (_note_durable), a later frame names
        an fsynced offset past it (_WAL_SYNCED; the start of a frame is
        enough for that), or a later frame names none (an older build's). In
        the last group commit of the log - the frames that one fsync covered,
        which all name the offset of the fsync before it - nothing in the log
        tells them apart, and all of it from the hole on counts as torn."""
        n, env, ns = len(wal), self.envelope, self.namespace
        if not self._has_log_writer():
            return None   # (each append is an object that is there as a whole)
        if base + at < self._proven.get(self.wal_key, 0):
            return None
        end = _frame_end(wal, at)
        short = at + 4 > n or end > n
        if not short:
            if not self._torn_by_hole(wal, at):
                return None
        elif wal[at] == 0x7B or not self._starts_a_frame(wal, at, n):
            return None   # no length: what is left of a one-blob log, or garbage
        elif (self._read_frame(wal[at + 4 :]) or (b"", []))[1]:   # (some bytes of a nonce read as no record)
            # All of the frame is there, so its length is damaged. A
            # ciphertext proves that. The first lines of a torn batch in
            # plaintext can read too, and so can a frame without the newline
            # that ends it: there, the length must be one bit off.
            says, is_ = end - at - 4, n - at - 4
            if not _plaintext(wal[at + 4 :]) or (wal[-1:] == b"\n" and (says ^ is_).bit_count() == 1):
                return None
        whole, past = 0, at + 1
        for a, b in frame_heads(wal, at + 1, env, ns, torn=True):
            if a < past:
                continue   # (in a frame that read)
            got = self._read_frame(wal[a + 4 : b]) if b <= n else None
            if got is None:   # its start can read all the same
                head = wal[a + 4 : a + 100]
                synced = _wal_synced(head if head[:1] == b"{" else env.peek(ns, head, 84))
                if synced is not None and (short or synced > base + at):
                    return None   # (nothing is behind a frame that is cut short)
                continue
            synced = _wal_synced(got[0])
            if short or synced is None or synced > base + at:
                return None
            whole, past = whole + 1, b
        return whole

    def _drop_unlogged(self, versions: dict, tail: list[tuple[int, list[MemoryRecord]]],
                       wal: bytes) -> None:
        """(open) Remove the index rows newer than its watermark that no log
        and no segment holds. `versions` and `tail` are what is past the
        watermark, `wal` is the part of the WAL that reads.

        A write reaches the index before the fsync of its frame. After a
        power cut the index file can hold the row of a frame that the log
        lost - or a row whose record a fold has since deleted, with the
        delete that the index file lost. No replay removes either: the
        index served a record that export, and every rebuild, did not have.

        Rows of an older build can look newer than the watermark and are not
        (see rows_past_mark), so a row goes only when all durable data was
        read and none of it holds the id."""
        logged = set(versions) | {r.id for _seq, recs in tail for r in recs}
        gone = [rid for rid in self.index.rows_past_mark() if rid not in logged]
        if gone:   # (rare: after a power cut, a kill or an older build)
            skipped: list[dict] = []
            logged = set(self._load_checkpoints(unreadable=skipped)[0])
            frames, _end, _n, _seq, gap = self._scan_wal(wal, self.manifest.wal_base_seq)
            if skipped or gap is not None:   # (a damaged frame that the watermark is past)
                return
            logged |= {r.id for _seq, recs in frames for r in recs}
            gone = [rid for rid in gone if rid not in logged]
        if gone:
            self.index.drop_unlogged(gone)
            self._replayed_at_open = True
            _log.warning("namespace %s: removed %d record(s) from the local index that the log does "
                         "not hold (writes that a power cut interrupted)", self.namespace, len(gone))

    def _sync_logs(self) -> None:
        """(open) What this open read from the logs is about to go under the
        watermark of the index. Some of it may be a killed process's last
        write, which no fsync covered yet: a power cut could still take it
        from the log and leave it in the index."""
        if not self._has_log_writer() or self.read_only:
            return
        for key in (self.wal_key, self.ops_key):
            if self.store.size(key):
                w = self.store.open_log(key)
                try:
                    w.sync()
                finally:
                    w.close()

    def _wal_events(self, where: str, skipped: list[dict] | None = None
                    ) -> list[tuple[int, list[MemoryRecord]]]:
        """Every WAL frame past wal_base_seq as (seq, records) (fold paths,
        not the torn-tail repair). Bytes that do not read raise
        KeyCustodyError, wherever they are and whatever their length says:
        every fold deletes the log it read, and skipping them destroyed them
        and, behind a damaged length, all that followed (see _walk_wal).

        `skipped` - export, which deletes nothing - leaves damaged bytes
        out instead (one a single damaged frame made the recovery path
        refuse), warns with their byte offset and collects them there as
        {"log", "at", "fault"}. A frame under a key this process may not
        hold ("key") is still refused: every frame would read that way, and
        the export would come out empty."""
        base = self.manifest.wal_base_seq
        out: list[tuple[int, list[MemoryRecord]]] = []
        data = self._log_bytes(self.wal_key)
        for at, end, payload, recs in self._walk_wal(data):
            if payload is None:
                fault = self._gap_fault(data, at, end, "WAL")
                if fault != "key":
                    METRICS.inc("memd_storage_parse_errors_total", where=where, ns=self.namespace)
                if skipped is None or fault == "key" or _plaintext(data):
                    # every fold deletes the log it read: never past bytes
                    # that do not read
                    raise self._gap_refusal(data, at, end, "WAL")
                skipped.append({"log": self.wal_key, "at": at, "fault": fault})
                METRICS.inc("memd_export_frames_skipped_total",
                            help="unreadable WAL frames an export left out (nothing deleted)",
                            ns=self.namespace)
                _log.warning("namespace %s: export skipped %d byte(s) of the WAL (at byte %d of "
                             "%s) that do not read (%s): the records they hold are not in this "
                             "export. Nothing was truncated or deleted; see \"Recovering from an "
                             "unreadable log frame\" in SECURITY.md",
                             self.namespace, end - at, at, self.wal_key, fault)
                continue
            s = _frame_seq(payload)
            if s > base:
                out.append((s, recs))
        return out

    def _replay_into_index(self, versions: dict[str, tuple[MemoryRecord, int]],
                           events: list[tuple[int, object]]) -> None:
        """The index side of _fold_events: checkpoint copies first, then the
        events strictly in seq order, skipping what a newer checkpoint of the
        same id already reflects. Consecutive frames still go in one
        upsert_batch; ops use the same index calls the write path made."""
        self._apply_to_index([rec for rec, _ in versions.values()], [], from_replay=True)
        held = {rid: fold for rid, (_, fold) in versions.items()}
        recs: list[MemoryRecord] = []
        ops: list[dict] = []
        for seq, ev in events:
            if isinstance(ev, dict):
                if held.get(_op_target(ev), -1) >= seq:
                    continue
                if recs:
                    self._apply_to_index(recs, [], from_replay=True)
                    recs = []
                ops.append(ev)
            else:
                fresh = [r for r in ev if held.get(r.id, -1) < seq]
                if fresh and ops:
                    self._apply_to_index([], ops, from_replay=True)
                    ops = []
                recs.extend(fresh)
        self._apply_to_index(recs, ops, from_replay=True)  # at most one is non-empty

    # ------------------------------------------------------- segment blob format
    #
    # v2 blob (one put() payload):
    #   line 1: {"_seg": {"fold_seq": N, "ops": [...]}}   <- header, enables orphan adoption
    #   lines 2+: resolved record JSONL
    # "ops" (optional) holds the ops a fold could not retire, at their
    # original seqs (see _carry_forward); the manifest entry counts them
    # ("carried") and the hard deletes among them ("purges"). "before"
    # (optional) maps an id whose bytes a not-yet-due hard delete keeps to
    # that delete's seq: the copy precedes it, so replay still applies it.
    # The whole payload is envelope-encrypted when encryption is enabled
    # (segments are the durable source of truth - they must satisfy the same
    # at-rest guarantee as the WAL). Legacy v1 blobs are bare plaintext JSONL;
    # _segment_records falls back for them so old stores keep reading.

    @staticmethod
    def _segment_blob(kept: list[MemoryRecord], fold_seq: int, carried: list[dict] = (),
                      before: dict[str, int] | None = None, gen: int | None = None) -> bytes:
        seg: dict = {"fold_seq": fold_seq}
        if gen is not None:
            seg["gen"] = gen
        if carried:
            seg["ops"] = list(carried)
        if before:
            seg["before"] = dict(before)
        header = json.dumps({"_seg": seg}, separators=(",", ":"))
        body = records_to_jsonl(kept)
        return header.encode() + b"\n" + body if body.strip() else header.encode() + b"\n"

    def _write_segment(self, name: str, kept: list[MemoryRecord], fold_seq: int,
                       carried: list[dict] = (), before: dict[str, int] | None = None) -> bytes:
        self._refuse_if_read_only("writing a segment")
        # stamped with the manifest generation it was written under: older
        # than the checkpoint that replaces it, never older than one a
        # writer committed before writing it (see _collect_segments)
        data = self._segment_blob(kept, fold_seq, carried, before, gen=self.manifest.version)
        if self.envelope.enabled:
            data = self.envelope.encrypt(self.namespace, data)
        self.store.put(f"{self.prefix}/{name}", data)
        return data

    @staticmethod
    def _segment_entry(name: str, kept: list, fold_seq: int, reason: str, carried: list[dict]) -> dict:
        entry = {"name": name, "records": len(kept), "fold_seq": fold_seq, "reason": reason}
        if carried:
            entry["carried"] = len(carried)
            purges = sum(1 for op in carried if op.get("op") == "hard_delete")
            if purges:
                entry["purges"] = purges
        return entry

    def _segment_records(self, data: bytes) -> tuple[list[MemoryRecord], int]:
        """Parse a segment blob -> (records, fold_seq). Tolerates legacy
        plaintext blobs and encrypted v2 blobs; fold_seq defaults to 0 when
        absent (legacy), which disables that blob's orphan eligibility."""
        recs, fold_seq, _ops, _before = self._segment_parse(data)
        return recs, fold_seq

    def _segment_parse(self, data: bytes, header_only: bool = False
                       ) -> tuple[list[MemoryRecord], int, list[dict], dict[str, int]]:
        """_segment_records plus the header's carried ops and "before" map."""
        raw = self._decrypt_frame(data)
        first_nl = raw.find(b"\n")
        head = raw[:first_nl] if first_nl != -1 else b""
        fold_seq = 0
        ops: list[dict] = []
        before: dict[str, int] = {}
        recs_data = raw
        if head.startswith(b"{"):
            try:
                h = json.loads(head)
                if isinstance(h.get("_seg"), dict):
                    fold_seq = int(h["_seg"].get("fold_seq", 0))
                    ops = [_usable_op(op) for op in h["_seg"].get("ops") or [] if isinstance(op, dict)]
                    before = {str(k): int(v) for k, v in (h["_seg"].get("before") or {}).items()}
                    recs_data = raw[first_nl + 1 :]
            except (ValueError, TypeError, AttributeError):
                pass  # legacy single-record blob starting with '{'
        return ([] if header_only else records_from_jsonl(recs_data)), fold_seq, ops, before

    def _adopt_orphan_segments(self, versions: dict, carried: list[dict], applied: int, max_fold: int) -> int:
        """Re-reference the segment the manifest names as its newest
        checkpoint if the segment list lost it.

        Adoption takes POSITIVE evidence. It used to adopt any unreferenced
        seg-* blob whose fold_seq beat every referenced one - and after a
        compaction whose output was empty nothing is referenced, so a crash
        before that compaction deleted the old segments re-adopted all of
        them on the next cold open and served everything it had deleted.
        Every rotate, compaction and migration commits its checkpoint's name
        in the same manifest put as the segment list ("" when it wrote
        nothing), so an unreferenced blob is either that checkpoint or
        residue: a fold's uncommitted output (the logs it would have
        replaced are still there) or segments a committed fold replaced.
        Residue is never read."""
        name = self.manifest.checkpoint
        if not name or any(s["name"] == name for s in self.manifest.segments):
            return max_fold
        data = self.store.get(f"{self.prefix}/{name}")
        if not data:
            return max_fold
        try:
            recs, fold_seq, ops, before = self._segment_parse(data)
        except KeyCustodyError as ex:
            if not self._key_ok:
                raise self._custody_refusal("segment", (
                    f"namespace {self.namespace!r}: its newest checkpoint {name} does not "
                    "decrypt with this process's data key - the key is not the one it was "
                    "written with. Refusing to open without it; nothing was changed")) from ex
            return max_fold  # damaged under the verified key: nothing to adopt (it is kept)
        except Exception:  # noqa: BLE001 - unreadable: nothing to adopt
            return max_fold
        if fold_seq != self.manifest.checkpoint_seq:
            return max_fold  # not the blob the manifest committed
        if fold_seq > applied:  # an index at `applied` already reflects it
            for rec in recs:
                versions[rec.id] = (rec, _held(rec.id, fold_seq, before))
        carried.extend(ops)
        self.manifest.segments.append(
            self._segment_entry(name, recs, fold_seq, "orphan-adopted", ops))
        METRICS.inc("memd_orphan_segments_adopted_total", amount=1, ns=self.namespace)
        self._persist_manifest()
        return max(max_fold, fold_seq)

    def _frame_fault(self, frame: bytes, what: str) -> str | None:
        """Why a length-COMPLETE log frame cannot be read, or None if it
        reads. "key": it looks like a ciphertext, does not decrypt,
        and nothing has proven the key in hand (or there is none);
        "damaged": it does not decrypt under a proven key, or decrypts - or
        passes as plaintext - and does not parse; "sealed": encryption is off
        and it looks like a ciphertext. `what` is "WAL" or "ops"."""
        if not frame:
            return "damaged"   # memd writes no empty frame
        try:
            payload = self._decrypt_frame(frame)
        except KeyCustodyError:
            return "damaged" if self._key_proven or not _looks_sealed(frame) else "key"
        try:
            if what == "ops":
                op = json.loads(payload)
                if isinstance(op, dict) and isinstance(op.get("seq"), int):
                    return None
            else:
                records_from_jsonl(payload)
                return None
        except Exception:  # noqa: BLE001 - JSON, UTF-8, schema: it does not parse
            pass
        if not self.envelope.enabled and len(frame) >= _SEALED_MIN and not _plaintext(frame):
            return "sealed"
        return "damaged"

    def _gap_fault(self, log: bytes, at: int, end: int, what: str) -> str:
        """Why log[at:end], a part that does not read, does not: as
        _frame_fault for one complete frame, else "framing" (or "key" and
        "sealed", for what looks like ciphertexts and must not be removed)."""
        if _frame_end(log, at) == end > at + 4:
            return self._frame_fault(log[at + 4 : end], what) or "damaged"
        if _looks_sealed(log[at:end]):
            if not self.envelope.enabled:
                return "sealed"
            if not self._key_proven:
                return "key"
        return "framing"

    def _gap_refusal(self, log: bytes, at: int, end: int, what: str) -> KeyCustodyError:
        """The refusal to cut off, or to fold away, log[at:end], a part that
        does not read (see _walk_wal, _scan_ops). It may hold acknowledged
        writes, also under a key that this process does not have, and to cut
        it would destroy them for good. The message names exactly the bytes to
        remove: a frame, whose length is right, or their number."""
        n = len(log)
        at, end = self._parts(log, at, end)[0]
        fault = self._gap_fault(log, at, end, what)
        size = end - at
        if _frame_end(log, at) == end > at + 4:
            size = 0   # (the frame tells it)
        elif log[0] == 0x7B and size == n and self.manifest.format < STORE_FORMAT:
            fault = "blob"
        elif fault == "framing":
            key = self.wal_key if what == "WAL" else self.ops_key
            if not any(log[at:end]):
                fault = "zeros"
            elif end == n < self._proven.get(key, 0) and _frame_end(log, at) > n:
                fault = "short"
        return self._frame_refusal(what, fault, at=at, size=size, last=end == n)

    def _frame_refusal(self, what: str, fault: str | None = None,
                       at: int | None = None, size: int = 0, last: bool = False) -> KeyCustodyError:
        ns = self.namespace
        fault = fault or ("damaged" if self._key_proven else "key")
        log = self.wal_key if what == "WAL" else self.ops_key
        frame = (f"a part of the {what} ({size} byte(s) at byte {at} of {log})" if size else
                 f"a complete {what} frame" + (f" (at byte {at} of {log})" if at is not None else ""))
        recovery = ('see "Recovering from an unreadable log frame" in SECURITY.md')
        if fault == "sealed":
            msg = (f"namespace {ns!r}: {frame} does not parse as plaintext and looks like a "
                   "ciphertext: the namespace was written with encryption on, and this process "
                   "opened it with encryption off. Open it with encryption on and the keys it was "
                   "written with (if it was never encrypted, the frame is damaged: "
                   f"{recovery}). Refusing; nothing was truncated or deleted")
        elif fault == "short":
            msg = (f"namespace {ns!r}: the last {what} frame (at byte {at} of {log}) is cut short, and "
                   f"the log is shorter than at the last clean close ({self._proven.get(log, 0)} bytes): "
                   "the end of it is lost, with acknowledged writes. Refusing to cut the rest off as a "
                   f"torn tail. Nothing was truncated or deleted; {recovery}")
        elif fault == "framing":
            behind = ("a frame that reads is behind them" if not last else
                      "no power cut leaves the end of a log like that" if self._has_log_writer() else
                      "no write to this store is ever cut short (but one in a copy of a local log can be)")
            msg = (f"namespace {ns!r}: {size} byte(s) (at byte {at} of {log}) are no {what} frame, and "
                   f"{behind}: the log is damaged. Refusing to cut them off - "
                   "they may stand for acknowledged writes. Nothing was truncated or deleted; "
                   f"{recovery}")
        elif fault == "blob":
            msg = (f"namespace {ns!r}: the {what} log ({log}) is one blob of an old version, and it does "
                   "not parse: the log is damaged. Refusing to migrate without it - it holds "
                   "acknowledged writes. Restore it from a backup, or correct the damaged line. Nothing was "
                   "truncated or deleted")
        elif fault == "zeros":
            msg = (f"namespace {ns!r}: {size} zero byte(s) (at byte {at} of {log}) are where {what} "
                   "frames must be: the log is damaged. Refusing to cut them off - they may stand for "
                   f"acknowledged writes. Nothing was truncated or deleted; {recovery}")
        elif fault == "damaged":
            why = ("although the data key in hand is the right one (the manifest's key check "
                   "matches, or other data of the namespace decrypts with it)"
                   if self.envelope.enabled and self._key_proven else "(it does not parse)")
            msg = (f"namespace {ns!r}: {frame} is unreadable {why}: the frame is damaged. "
                   "Refusing to cut it off - only a frame cut short by its length prefix is a torn "
                   "tail, and this one may hold acknowledged writes. Nothing was truncated or "
                   f"deleted; {recovery}")
        else:
            msg = (f"namespace {ns!r}: {frame} does not decrypt with this process's data key, "
                   "and no data of the namespace has proven that key - the key does not match: "
                   "it is not the one the data was written with (lost, replaced, or restored "
                   "from another deployment). Restore the keys it was written with. Refusing; "
                   "nothing was truncated or deleted")
        return self._custody_refusal(what, msg)

    def _decrypt_frame(self, frame: bytes) -> bytes:
        """A frame (or segment blob) decrypted - or as it is, when it is
        legacy plaintext written before encryption was on, or too short to be
        a ciphertext. Anything else that does not decrypt raises
        KeyCustodyError, never passes as data that merely fails to parse:
        a log frame is then never cut off or folded away, and a segment is
        refused - or, once the key is proven (_verify_key), skipped and kept
        as damage (_load_checkpoints). This used to swallow the failure and
        hand back the ciphertext, so a wrong key read as corruption
        everywhere and the data was skipped, cut off and compacted away."""
        if len(frame) <= 12 or not self.envelope.enabled or _plaintext(frame):
            return frame
        if not self.envelope.has_key(self.namespace):
            # encrypted, and no key here: minting one would orphan the data
            raise KeyCustodyError(f"namespace {self.namespace!r} has encrypted data but no data "
                                  "key here: the key is lost or held elsewhere")
        plain = self.envelope.decrypt(self.namespace, frame)
        self._key_proven = True   # it authenticated: the key in hand is this data's
        return plain

    def _apply_to_index(self, records: list[MemoryRecord], ops: list[dict], from_replay: bool = False) -> None:
        # (a new record or op was checked before it was logged)
        if from_replay and (any(_index_fault(r) for r in records) or any(
                textnorm.lone_surrogate(json.dumps(op, ensure_ascii=False)) >= 0 for op in ops if op)):
            records, ops = self._skip_unindexable(records, ops)
        items = [(r, None, "") for r in records]
        qflags = {r.id: bool(r.meta.get("quarantined")) for r in records}
        if items:
            self.index.upsert_batch(items, qflags)
        for op in ops:
            kind = op.get("op")
            # ignore malformed self-supersede: it would brick the record
            if kind == "supersede" and op.get("old") == op.get("new"):
                continue
            if kind == "tombstone":
                self.index.tombstone(op["id"], op.get("at", now_ms()))
            elif kind == "hard_delete":
                self.index.hard_delete(op["id"])
            elif kind == "supersede":
                self.index.mark_superseded(op["old"], op["new"], op.get("at", now_ms()))
            elif kind == "quarantine":
                self.index.mark_quarantined(op["id"], bool(op.get("flag", True)))
            elif kind == "set_vector":
                # Applied when a log carries one, but nothing in memd writes
                # it: vectors are derived state. The embed
                # worker and reembed() put them straight into the index and
                # never log them, and no fold keeps this op (a record holds
                # no vector). Its vector then lives only in the index cache
                # and its snapshot; an open without them - or with a vector
                # of another model than the embedder's - re-derives it from
                # the record's raw text (the vector-lane self-heal,
                # Memory._report_vector_health). See test_pass47.
                import numpy as np

                vec = np.frombuffer(bytes.fromhex(op["vec_hex"]), dtype=np.float32)
                self.index.set_vector(op["id"], vec, op.get("model", ""))

    def _skip_unindexable(self, records: list[MemoryRecord], ops: list[dict]
                          ) -> tuple[list[MemoryRecord], list[dict]]:
        """The records and ops the index can hold. One it cannot (see
        _index_fault) - in a log that a build without the append check
        wrote - is left out of the index, logged and counted, never raised:
        a raise here made every open of the namespace fail. The log keeps
        it (export still holds it); every open skips it again."""
        good, good_ops = [], []
        bad: dict[str, list[str]] = {}
        for r in records:
            fault = _index_fault(r)
            if fault is None:
                good.append(r)
            else:
                bad.setdefault(fault[0], []).append(f"{ascii(r.id)} ({fault[1]})")
        for op in ops:
            if not op or textnorm.lone_surrogate(json.dumps(op, ensure_ascii=False)) < 0:
                good_ops.append(op)
            else:
                bad.setdefault("lone_surrogate", []).append(
                    f"{ascii(op.get('id') or op.get('old'))} (an op with a lone surrogate)")
        self._report_left_out(bad)
        return good, good_ops

    def _new_index(self, path: str) -> NamespaceIndex:
        """Open the index file at `path`, and report the rows of an older
        build that this removed from it."""
        try:
            index = NamespaceIndex(path)
        except sqlite3.DatabaseError as ex:
            if getattr(ex, "sqlite_errorcode", 0) & 0xFF not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            # it is a cache: never a reason for a namespace not to open
            METRICS.inc("memd_index_cache_corrupt_total",
                        help="local index files found damaged at open and rebuilt", ns=self.namespace)
            _log.warning("namespace %s: the local index is damaged (%s); it is deleted and rebuilt "
                         "from the log and the segments", self.namespace, ex)
            _unlink_index(path)
            index = NamespaceIndex(path)
        index._ns_hint = self.namespace
        if index.left_out:
            self._report_left_out({"time_out_of_range": [
                f"{ascii(rid)} (field 'time.{column}' is no time in integer milliseconds)"
                for rid, column in index.left_out]})
        return index

    def _report_left_out(self, bad: dict[str, list[str]]) -> None:
        """Count and log records the index does not hold: {reason: which}."""
        for reason, what in bad.items():
            METRICS.inc("memd_replay_records_skipped_total", len(what),
                        help="logged records and ops left out of the index: it cannot hold a value of theirs",
                        ns=self.namespace, reason=reason)
            _log.error("namespace %s: %d logged record(s) or op(s) hold a value the index cannot "
                       "store and are left out of it: %s", self.namespace, len(what), ", ".join(what[:10]))

    def _persist_manifest(self, fence: bool = True) -> None:
        """The commit point, as a compare-and-swap on the version this
        process last read or wrote. A conflict means another writer committed
        (a successor that took over while this process was paused): fence,
        never overwrite (see _lose_ownership). `fence=False` only for the
        takeover claim, which re-reads and retries instead.

        Stamps the data key's fingerprint (key_check) once the key in hand
        is proven to be this data's (see _verify_key)."""
        self._refuse_if_read_only("a manifest commit")
        if self._lost:
            raise LeaseLostError(f"namespace {self.namespace!r}: ownership was lost")
        # Until the put below succeeds. A commit that raised (a full disk, a
        # timeout) used to leave both unset: close() then committed nothing
        # and collected garbage by the new, uncommitted segment list - it
        # deleted every segment the manifest on disk still referenced. The
        # new view is kept, not rolled back: on S3 a put that timed out may
        # have landed, so the durable state is unknown until a commit succeeds.
        self._manifest_dirty = True
        self._uncommitted = True
        lb = getattr(self.store, "log_bound", None)
        if callable(lb):
            for name, key in self._log_keys().items():
                hw = lb(key)
                if hw and hw > self.manifest.log_hw.get(name, 0):
                    self.manifest.log_hw[name] = int(hw)
        m, env = self.manifest, self.envelope
        if (self._key_ok and not m.key_check and env.enabled
                and env.has_key(self.namespace)):   # never mint a key to stamp it
            m.key_check = env.key_check(self.namespace)
        self.manifest.version += 1
        data = json.dumps(self.manifest.to_dict()).encode()
        cas = getattr(self.store, "put_if_match", None)
        if cas is None:
            self.store.put(self.manifest_key, data)
        else:
            if self._manifest_tried:
                # an earlier commit raised: if it landed all the same, it is
                # the version to swap from - not another writer's
                got = self.store.get_versioned(self.manifest_key)
                if got is not None and content_version(got[0]) in self._manifest_tried:
                    self._manifest_ver = got[1]
            self._manifest_tried.add(content_version(data))
            try:
                self._manifest_ver = cas(self.manifest_key, data, self._manifest_ver, fence=fence)
            except PreconditionFailed as ex:
                if not fence:
                    raise
                self._lose_ownership(ex)
            self._manifest_tried.clear()
        self._manifest_dirty = False
        self._uncommitted = False
        METRICS.inc("memd_manifest_writes_total", ns=self.namespace)

    # ------------------------------------------------------------------ write path

    def _ensure_open(self) -> None:
        refuse_after_fork(self._pid)
        if self._closed:
            if getattr(self, "_evicted", False):
                raise NamespaceClosedError(
                    f"namespace {self.namespace!r} was closed (or evicted from the open cache); "
                    "re-resolve it via the engine")
            raise RuntimeError(f"namespace {self.namespace!r} destroyed")
        if self._owner_fd is not None and self.lease_lost():
            self._lose_ownership(LeaseLostError(
                f"its lock file {self._owner_path} was deleted or replaced"))

    def mark_destroyed(self) -> None:
        """Lifecycle hook: block new operations before teardown begins."""
        self._closed = True

    def append(self, records: list[MemoryRecord]) -> int:
        """Durable append + synchronous index apply (read-your-writes).

        Group commit: the caller's bytes are written (OS-visible) under the
        write lock; durability waits for an fsync that started after those
        bytes, so concurrent appenders share fsyncs instead of serializing.

        The wait happens OUTSIDE the namespace lock deliberately. Holding that
        lock across `_durably_written` meant no two appenders were ever inside
        the sync-owner election at once, so the coalescing this docstring
        describes could never happen and the non-owner branch was dead code -
        measured at 200 fsyncs for 200 appends across 8 writer threads.
        Correctness is unchanged: the frame is already OS-visible before the
        lock is released, `my_gen` makes a concurrent rotate a no-wait (the
        frame is then in an atomically-put segment), and the derived index is
        rebuildable, so a crash between the index upsert and the fsync loses
        only bytes that were never acked.

        An OSError from the write leaves nothing of it in the log. One from
        the fsync means the outcome is unknown: the frame is in the log and
        the index, but was never confirmed durable (see _durably_written).
        """
        self._refuse_if_read_only("an append")
        if not records:
            return self.manifest.wal_size
        payload = _encode_storable(records)
        with self._lock:
            self._ensure_open()
            self._heal_wal()
            seq = self.manifest.seq + 1  # the frame's place in history, stamped in it
            frame = _frame_encode(self.envelope.encrypt(
                self.namespace, _wal_stamp_synced(_wal_stamp(payload, seq), self._log_synced())))
            my_end, my_gen = self._wal_write(frame)
            self._wal_frames += 1
            self.manifest.wal_size = my_end
            self.manifest.seq = seq
            self._manifest_dirty = True
            self._apply_durable(seq, records, [])
            size = self.manifest.wal_size
        self._durably_written(my_end, my_gen)   # ack only after fsync
        frames_over = (not self._has_log_writer()
                       and self._wal_frames >= self.wal_rotate_frames)
        if my_end >= self.wal_rotate_bytes or frames_over:
            with self._lock:
                if not self._closed and (
                        self.manifest.wal_size >= self.wal_rotate_bytes
                        or (not self._has_log_writer()
                            and self._wal_frames >= self.wal_rotate_frames)):
                    self.maintain_rotate("frames" if frames_over else "size")
                size = self.manifest.wal_size
        return size

    def _wal_write(self, frame: bytes) -> tuple[int, int]:
        """Write a frame OS-visible. Returns (end offset, log generation).
        Writer handle acquired under the write lock: rotation seals the old
        handle under the same lock, so a write can never target a closed fd."""
        with self._wlock:
            if not self._has_log_writer():
                # store has no persistent-handle log: durable append per batch
                size = self.store.append(self.wal_key, frame)
                METRICS.inc("memd_wal_frames_total", ns=self.namespace)
                METRICS.inc("memd_wal_bytes_total", len(frame), ns=self.namespace)
                return size, self._log_gen
            self._cut_log_back(self.wal_key)
            w = self._writer()
            good = self._written_pos   # (earlier frames may await their fsync)
            try:
                end = w.write(frame)
            except BaseException:
                # A part of the frame may be in the file. A later frame -
                # acked - behind it would read as part of the torn one, and
                # the next open would cut both off.
                self._log_cuts[self.wal_key] = good
                self._try_cut_logs_back()
                raise
            self._written_pos = end
            gen = self._log_gen
            METRICS.inc("memd_wal_frames_total", ns=self.namespace)
            METRICS.inc("memd_wal_bytes_total", len(frame), ns=self.namespace)
        return end, gen

    def _has_log_writer(self) -> bool:
        """True when the store OVERRIDES open_log (real group-commit support).
        A bare hasattr() is useless here: the ABC defines open_log, so every
        subclass 'has' it and taking that path raised NotImplementedError
        inside append() - breaking writes on any store without a
        persistent-handle log."""
        return getattr(type(self.store), "open_log", None) is not ObjectStore.open_log

    def _writer(self):
        if not self._has_log_writer():
            raise NotImplementedError
        if self._wal_writer is None:
            w = self.store.open_log(self.wal_key)
            pos = w.size()
            # bytes from a prior session may never have been fsynced (crash);
            # one sync makes our baseline unambiguous
            if pos > 0:
                try:
                    w.sync()
                except BaseException:
                    self._wal_suspect = True
                    with contextlib.suppress(Exception):
                        w.close()
                    raise
            self._wal_writer, self._written_pos, self._synced_pos = w, pos, pos
        return self._wal_writer

    def _log_synced(self) -> int | None:
        """The offset up to which the WAL file is fsynced; None on a store
        whose appends are atomic objects."""
        if not self._has_log_writer():
            return None
        with self._wlock:
            if self._wal_writer is None:
                self._cut_log_back(self.wal_key)
                self._writer()
            return self._synced_pos

    def _confirmed(self, my_end: int, my_gen: int) -> bool:
        """(sync lock held) The bytes up to `my_end` of log generation
        `my_gen` are durable: fsynced, or in a log sealed since - its last
        fsync succeeded, whatever becomes of the fold that sealed it. Raises
        OSError when the fsync that had to cover them failed."""
        failed = self._sync_failures.get(my_gen)
        if failed is not None and my_end > failed[0]:
            raise OSError(failed[1].errno, (
                f"namespace {self.namespace!r}: the log could not be fsynced ({failed[1]}); this "
                "write is not acknowledged - it is in the log, but may not survive a crash")
                ) from failed[1]
        return self._log_gen != my_gen or self._synced_pos >= my_end

    def _sync_failed(self, ex: BaseException) -> None:
        """(write and sync locks held) An fsync of the current log failed.
        The kernel may have dropped the pages it could not write, and the
        next fsync of the file then succeeds without them: none is believed
        again. The log is folded before it takes another frame (_heal_wal)."""
        err = ex if isinstance(ex, OSError) else OSError(0, f"{type(ex).__name__}: {ex}")
        # without the traceback, which would keep the caller's frames alive
        self._sync_failures.setdefault(
            self._log_gen, (self._synced_pos, err.with_traceback(None)))
        self._wal_suspect = True
        METRICS.inc("memd_wal_sync_failures_total",
                    help="WAL fsyncs that failed (the writes they had to cover were not acked)",
                    ns=self.namespace)
        _log.error("namespace %s: fsync of the WAL failed (%s); the writes past byte %d were not "
                   "acknowledged", self.namespace, ex, self._synced_pos)

    def _heal_wal(self) -> None:
        """(ns lock held) After a failed fsync: fold the log into a segment -
        new files, new fsyncs - before it takes another frame. Raises, and
        nothing is appended, while that fails too."""
        if self._wal_suspect:
            self.rotate("fsync-failed")

    def _cut_log_back(self, key: str) -> None:
        """Cut off what a failed append left in log `key`; raises while that
        fails, so that nothing is appended behind it."""
        good = self._log_cuts.get(key)
        if good is None:
            return
        if self.store.size(key) > good:
            self.store.truncate(key, good)
        del self._log_cuts[key]

    def _try_cut_logs_back(self) -> None:
        for key in list(self._log_cuts):
            try:
                self._cut_log_back(key)
            except Exception as ex:  # noqa: BLE001 - tried again before the next append
                _log.warning("namespace %s: could not cut a failed append off %s (%s); nothing is "
                             "appended to it until that succeeds", self.namespace, key, ex)

    def _durably_written(self, my_end: int, my_gen: int) -> None:
        """Block until an fsync covering my_end completed (group commit:
        whoever holds the sync lock fsyncs up to the latest written pos), or
        until a rotate sealed the log, which fsyncs it. Raises OSError if
        that fsync failed - in every caller whose bytes it had to cover."""
        if getattr(self.store, "open_log", None) is None or not self._has_log_writer():
            # no persistent-handle log: _wal_write used append(), whose
            # contract is durable-on-return - there is nothing to wait for.
            # (Reaching _writer() here raised NotImplementedError and broke
            # every append on such stores.)
            return
        while True:
            owner = False
            with self._sync_lock:
                if self._confirmed(my_end, my_gen):
                    return
                if not self._sync_busy:
                    self._sync_busy = True
                    owner = True
            if owner:
                try:
                    # Acquire the writer under _wlock and re-check the
                    # generation there. _seal_wal_writer_locked takes the same
                    # lock, and waits for an fsync in flight (_sync_busy), so
                    # this is mutually exclusive with a rotate/compact seal.
                    # Without it, a seal landing in the gap before that would
                    # make _writer() REOPEN the wal handle - and the compaction that
                    # sealed it then unlinks the key underneath, re-creating
                    # the pass-22 ghost-inode data loss by race. The check at
                    # the top of the loop is made before this gap and cannot
                    # close it.
                    with self._wlock:
                        if self._log_gen != my_gen:
                            continue
                        cur = self._writer()
                        covered_to = self._written_pos
                    # Snapshot the write frontier BEFORE the fsync. Reading
                    # _written_pos AFTER it claimed durability for anything
                    # another appender wrote while the fsync was in flight:
                    # measured 160 violations across 8 writers, up to 3108
                    # bytes marked durable that no fsync ever covered, and the
                    # appender waiting on those bytes returned immediately -
                    # an ACK for data that was not on disk. Bytes written
                    # after this read are also covered by the fsync; not
                    # claiming them is merely conservative.
                    cur.sync()
                    with self._sync_lock:
                        self._synced_pos = max(self._synced_pos, covered_to)
                except (OSError, ValueError) as ex:
                    # A real failure: no seal closes the file under an fsync
                    # (it waits for _sync_busy). This used to take it for a
                    # seal's, and acked writes whose fsync had raised EIO.
                    with self._wlock, self._sync_lock:
                        self._sync_failed(ex)
                finally:
                    with self._sync_lock:
                        self._sync_busy = False
            else:
                time.sleep(0.0002)

    def _track_pending_hard(self, rid: str, deadline_ms: int) -> None:
        """Idempotently schedule a physical purge (dedup across rotate
        replays so pending counts stay honest)."""
        if rid in self._pending_hard_ids:
            return
        self._pending_hard_ids.add(rid)
        self._pending_hard.append((rid, deadline_ms))

    def append_op(self, op: dict) -> None:
        self.append_ops([op])

    def append_ops(self, ops: list[dict]) -> None:
        """Persist + apply mutation ops in ONE durable store.append (one fsync
        for the whole batch) and one index application per op row.

        The previous per-op path (append_op called in a loop) issued an
        fsync'd append AND a separate index commit PER OP - O(n) round trips
        on the forget/destructive-sweep request path. Frame format is
        unchanged (one op per frame), so replay is identical."""
        self._refuse_if_read_only("appending an op")
        if not ops:
            return
        _require_unicode_ops(ops)
        # hygiene: a self-supersede is inert everywhere - refuse to persist it
        ops = [op for op in ops if not (op.get("op") == "supersede" and op.get("old") == op.get("new"))]
        if not ops:
            return
        with self._lock:
            self._ensure_open()
            self._cut_log_back(self.ops_key)
            frames = []
            first = self.manifest.seq + 1
            batched = self._has_log_writer()
            start = self.store.size(self.ops_key) if batched else 0
            for op in ops:
                self.manifest.seq += 1
                op["seq"] = self.manifest.seq
                if batched:
                    # all or none of them after a power cut (see _torn_batch).
                    # Also in a single op: one without it is an older build's
                    # (see _vet_ops)
                    op["batch"] = [first, first + len(ops) - 1, start]
                payload = json.dumps(op, separators=(",", ":")).encode()
                frames.append(_frame_encode(self.envelope.encrypt(self.namespace, payload)))
            try:
                size = self.store.append(self.ops_key, b"".join(frames))
            except LeaseLostError:
                raise   # what is there may be the next writer's: not ours to cut
            except BaseException:
                # A failed append may have left part of its frames behind, and
                # the next op - acked - would land after that torn record.
                self._log_cuts[self.ops_key] = self.manifest.ops_size
                self._try_cut_logs_back()
                raise
            self.manifest.ops_size = size
            self._manifest_dirty = True
            # The ops are durable: the purge schedule and the index reflect
            # them BEFORE any maintenance runs. The rotate below used to come
            # first, and one that raised (a damaged WAL frame makes every
            # fold refuse) skipped both: the delete was logged, get() and
            # search still served the record, and its purge was never
            # scheduled.
            for op in ops:
                if op.get("op") == "hard_delete" and op.get("id"):
                    self._track_pending_hard(op["id"], int(op.get("deadline", 0)))
            METRICS.set_gauge("memd_pending_purges", len(self._pending_hard), ns=self.namespace)
            self._apply_durable(ops[0]["seq"], [], ops)
            # rotate is skipped while a rotation is already folding this log:
            # re-entering would fold mid-replay state. The outer fold re-reads
            # everything we just appended.
            if size >= self.wal_rotate_bytes and not self._rotating:
                self.maintain_rotate("ops-size")

    def _apply_durable(self, seq: int, records: list[MemoryRecord], ops: list[dict]) -> None:
        """(ns lock held) Apply events already durable in a log - a WAL frame
        at `seq`, or ops from `seq` on - to the index.

        An apply that raises leaves the index behind the log: _index_owed
        remembers the first event it missed, so the watermark stamped from
        then on (_index_mark) stays below it and the next open replays it,
        and every later apply - and every fold, which retires ops - first
        catches the index up in seq order (_catch_up_index). close() used to
        stamp manifest.seq regardless: an op the index never applied was
        then below the watermark, and no reopen replayed it."""
        if self._index_owed is None:
            try:
                self._apply_to_index(records, ops)
            except BaseException:
                self._index_owed = seq
                raise
            return
        self._catch_up_index()   # this event is durable: the replay applies it too

    def _catch_up_index(self) -> None:
        """(ns lock held) If an apply failed, replay every event past the last
        one the index applied - checkpoints, WAL frames and ops, in the one
        seq order open uses. Raises (the index still owed) if it cannot."""
        if self._index_owed is None:
            return
        applied = self._index_owed - 1
        skipped: list[dict] = []
        versions, carried, _ = self._load_checkpoints(applied, where="segment-replay",
                                                      unreadable=skipped)
        self._set_index_lacks(self._index_lacks() | {
            s["name"] for s in skipped if int(s.get("fold_seq", 0)) > applied})
        frames = [(s, recs) for s, recs in self._wal_events("replay-wal") if s > applied]
        self._replay_into_index(versions, _merge_events(carried + self._read_ops(), frames,
                                                        after=applied))
        self._index_owed = None
        _log.info("namespace %s: index caught up from seq %d", self.namespace, applied + 1)

    def _index_mark(self) -> int:
        """The watermark to stamp: the last seq the index has applied every
        event up to."""
        return self.manifest.seq if self._index_owed is None else self._index_owed - 1

    def has_due_deletes(self, now_ms_: int | None = None) -> bool:
        """True when at least one scheduled physical purge has passed its
        deadline, or a compaction failed in the middle of one (drives
        opportunistic auto-compaction)."""
        now = now_ms_ if now_ms_ is not None else now_ms()
        return self._purge_owed or any(dl <= now for _, dl in self._pending_hard)

    @property
    def pending_hard_deletes(self) -> int:
        return len(self._pending_hard)

    def rotate(self, reason: str = "manual") -> str:
        """Fold *the current wal* (+pending ops) into a new immutable segment.
        Incremental by design: never rescans older segments (O(wal), not
        O(namespace)) - compaction is the one that merges segments.

        Crash ordering: the manifest that references the new segment is
        persisted BEFORE the wal/ops logs are deleted. A crash between the
        two leaves stale logs (replayed idempotently on open) instead of an
        orphaned segment and lost data."""
        self._refuse_if_read_only("a rotate")
        with self._lock:
            self._ensure_open()
            self._cut_log_back(self.wal_key)   # a fold reads - and keeps - what is there
            self._cut_log_back(self.ops_key)
            self._seal_wal_writer_locked()
            self._rotating = True
            try:
                name = self._rotate_locked(reason)
            finally:
                self._rotating = False
            self._maintenance_ok()
            return name

    # automatic maintenance after a failure: the next try waits this long,
    # doubling per consecutive failure up to the cap (a try reads every log)
    MAINT_RETRY_S = 30.0
    MAINT_RETRY_MAX_S = 600.0

    def maintain_rotate(self, reason: str) -> str:
        """rotate() as maintenance - the size-triggered fold after a write, a
        session close's - run once what triggered it is durable and applied.
        One that raises does not fail that write. It used to: once a damaged
        WAL frame made every fold refuse, every write and delete past the
        rotate threshold raised AFTER it was durable, so callers saw errors
        for writes that had landed - and retried them. The failure is now
        logged, metered and surfaced (_maintenance_failed), and no write
        tries again before its backoff has passed; the fold itself still
        refuses until the frame is repaired. Returns the new segment's name,
        or "" when nothing was folded. A closed store and a lost lease still
        raise: those are not maintenance failures."""
        self._refuse_if_read_only("a rotate")
        with self._lock:
            self._ensure_open()
            if time.monotonic() < self._maint_retry_at:
                return ""
            try:
                return self.rotate(reason)
            except LeaseLostError:
                raise
            except Exception as ex:  # noqa: BLE001 - the write stands; surfaced instead
                if self._closed:
                    raise
                self._maintenance_failed("rotate", ex)
                return ""

    def maintain_compact(self) -> CompactionReport | None:
        """compact() as maintenance (a hard delete's purge deadline, off the
        request path): None while a failed fold's backoff runs; one that
        raises is surfaced (_maintenance_failed) and re-raised."""
        self._refuse_if_read_only("a compaction")
        with self._lock:
            if time.monotonic() < self._maint_retry_at:
                return None
        try:
            return self.compact(force=False)
        except LeaseLostError:
            raise
        except Exception as ex:  # noqa: BLE001 - surfaced, then the caller's
            if not self._closed:
                self._maintenance_failed("compact", ex)
            raise

    def _maintenance_failed(self, op: str, ex: BaseException) -> None:
        """Automatic maintenance raised: log and meter it, keep it for
        stats(), status() and /health until a fold succeeds, and hold the
        next automatic try off for a backoff that doubles per consecutive
        failure."""
        with self._lock:
            prev = self._maint_failure or {}
            n = int(prev.get("failures", 0)) + 1
            delay = min(self.MAINT_RETRY_MAX_S, self.MAINT_RETRY_S * 2 ** min(n - 1, 16))
            self._maint_retry_at = time.monotonic() + delay
            t = now_ms()
            self._maint_failure = {
                "op": op, "error": f"{type(ex).__name__}: {ex}", "failures": n,
                "since_ms": int(prev.get("since_ms", t)), "last_ms": t,
                "retry_at_ms": t + int(delay * 1000)}
        METRICS.inc("memd_ns_maintenance_failures_total",
                    help="automatic rotates/compactions that raised (the writes that triggered "
                         "them stand)", ns=self.namespace, op=op)
        METRICS.set_gauge("memd_ns_maintenance_failing", 1,
                          help="1 while an open namespace's automatic maintenance is failing",
                          ns=self.namespace)
        _log.warning("namespace %s: automatic %s failed (%d in a row); the writes that triggered "
                     "it are durable and stay acknowledged; next try in %d s: %s: %s",
                     self.namespace, op, n, int(delay), type(ex).__name__, ex)

    def _maintenance_ok(self) -> None:
        """(ns lock held) A fold succeeded: maintenance is healthy again."""
        if self._maint_failure is not None:
            _log.info("namespace %s: maintenance recovered after %d failure(s)",
                      self.namespace, self._maint_failure.get("failures", 0))
            METRICS.set_gauge("memd_ns_maintenance_failing", 0, ns=self.namespace)
        self._maint_failure = None
        self._maint_retry_at = 0.0

    def maintenance_status(self) -> dict | None:
        """The failing automatic maintenance - op, error, failures (in a
        row), since_ms, last_ms, retry_at_ms - or None while it is healthy."""
        f = self._maint_failure
        return dict(f) if f else None

    def _reset_wal_frames(self) -> None:
        self._wal_frames = 0
        self._wal_suspect = False   # what it held is in a committed segment

    def _seal_wal_writer_locked(self) -> None:
        """Close the persistent WAL handle and void its offsets.

        MUST be called by anything that deletes the wal key. Take BOTH locks so
        an in-flight append finishes its write (wlock) and its fsync (sync
        lock) before the fd closes - otherwise writers hit closed-file errors
        and lose frames.

        `compact()` deleted the wal WITHOUT this and silently lost every
        subsequent write: the LogWriter kept its fd on the now-UNLINKED inode,
        so appends went to a ghost file that no reopen could ever see. The
        record was acked, was visible in-process (the derived index had it),
        and vanished on restart. The durability contract says an ack means a
        durable append; this broke it, and no prior pass caught it because the
        SIGKILL crash-consistency suite never compacts mid-stream.

        The close fsyncs what no appender's fsync has covered yet: the
        appenders still waiting are then done. If it fails, they raise.

        An appender's fsync in flight finishes first. If that one fails, the
        kernel may have dropped the pages, and the fsync here then succeeds
        without them: sealed meanwhile, the log read as durable, and the
        failed write was acked. No frame is written while this waits (the
        callers hold the ns lock, or have closed the store), so it is bounded.
        """
        while True:
            with self._wlock, self._sync_lock:
                if not self._sync_busy:
                    if self._wal_writer is not None:
                        try:
                            self._wal_writer.close()
                        except Exception as ex:  # noqa: BLE001 - the appenders it concerns raise it
                            if self._written_pos > self._synced_pos:
                                self._sync_failed(ex)
                        self._wal_writer = None
                    self._log_gen += 1
                    self._written_pos = 0
                    self._synced_pos = 0
                    return
            time.sleep(0.0002)

    def _rotate_locked(self, reason: str) -> str:
        """Fold body (caller holds the ns lock and set _rotating)."""
        self._catch_up_index()   # the fold retires ops: none the index missed
        METRICS.inc("memd_rotations_total", ns=self.namespace, reason=reason)
        ops = self._read_ops()
        frames = self._wal_events("rotate-wal")
        kept, _pending, unq_ids, folded, deferred = _fold_events(
            {}, _merge_events(ops, frames), now_ms(), force=False)
        # quarantine decay: restore index visibility for expired flags
        for rid_ in unq_ids:
            self.index.mark_quarantined(rid_, False)
        # Ops this partial fold cannot retire ride in the new segment's header
        # at their original seqs - written atomically with it, so no crash
        # between deleting the ops log and re-appending them can lose one.
        # (They used to be dropped, or re-appended at NEW seqs afterwards.)
        carried = _carry_forward(folded, kept)
        name = f"seg-{ulid_new()}"
        if kept or carried:
            self._write_segment(name, kept, self.manifest.seq, carried, deferred)
        self.index.flush()  # rows durable before advancing watermark
        self.index.mark_applied(self.manifest.seq)
        bounds = self._log_bounds()   # what this fold read: all it may delete
        if kept or carried:   # (the manifest changes last: see compact)
            self.manifest.segments.append(
                self._segment_entry(name, kept, self.manifest.seq, reason, carried))
        self.manifest.checkpoint = name if kept or carried else ""
        self.manifest.checkpoint_seq = self.manifest.seq
        self.manifest.checkpoint_gen = self.manifest.version + 1  # the commit's
        # in the same commit: what the logs hold up to here is folded. A power
        # cut can undo the delete of one log below and not of the other, and
        # WAL frames without the ops after them served deleted records again
        self.manifest.wal_base_seq = self.manifest.seq  # next frame = base+1
        self._persist_manifest()
        # truncate logs (object-store friendly: rewrite empty)
        self._drop_log(self.wal_key, bounds[0])
        self._drop_log(self.ops_key, bounds[1])
        self._reset_wal_frames()
        self._persist_manifest()
        # every hard delete stays scheduled - due ones included: their older
        # copies are only purged by the compaction the schedule triggers
        for op in carried:
            if op.get("op") == "hard_delete" and op.get("id"):
                self._track_pending_hard(op["id"], int(op.get("deadline", 0)))
        METRICS.set_gauge("memd_pending_purges", len(self._pending_hard), ns=self.namespace)
        return name

    # ------------------------------------------------------------------ maintenance

    def load_all_records(self) -> tuple[list[MemoryRecord], list[dict]]:
        """RAW durable content: every record copy (newest per id) and the ops
        log, with NO op applied - deleted and hard-deleted records included.
        For inspecting what is physically stored; never serve it (export
        serves _visible_records)."""
        segs = {}
        for seg in self.manifest.segments:
            data = self.store.get(f"{self.prefix}/{seg['name']}")
            if data is None:
                continue
            try:
                recs, _ = self._segment_records(data)
            except Exception:  # damaged (a verified key: see _load_checkpoints)
                METRICS.inc("memd_storage_parse_errors_total", where="segment-load", ns=self.namespace)
                continue
            for rec in recs:
                segs[rec.id] = rec
        live: dict[str, MemoryRecord] = dict(segs)
        ops = self._read_ops()
        wal = self.store.get(self.wal_key) or b""
        for at, end, payload, recs in self._walk_wal(wal):
            if payload is None:
                if self._gap_fault(wal, at, end, "WAL") == "key":
                    raise self._gap_refusal(wal, at, end, "WAL")
                METRICS.inc("memd_storage_parse_errors_total", where="load-wal", ns=self.namespace)
            live.update({r.id: r for r in recs})
        return list(live.values()), ops

    def compact(self, force: bool = False) -> CompactionReport:
        """Fold segments+wal+ops into one segment; enforce hard-delete deadlines.

        Crash ordering: the manifest referencing ONLY the new folded segment
        is persisted BEFORE any old file is deleted. A crash between the two
        leaves the old segments in place (harmless: replay is idempotent and
        the next compaction reclaims them) instead of a manifest that points
        at deleted files."""
        self._refuse_if_read_only("a compaction")
        t0 = time.monotonic()
        rep = CompactionReport(duration_ms=0)
        with self._lock:
            self._ensure_open()
            if not force and self._compaction_is_noop():
                # Nothing to fold and nothing to apply. The unconditional path
                # read every live record and rewrote the whole live set anyway
                # - O(live) I/O for a guaranteed no-op, and compaction is
                # reachable from an authenticated endpoint and from the
                # maintenance thread.
                METRICS.inc("memd_compactions_skipped_total",
                            help="compactions skipped: provably nothing to do",
                            ns=self.namespace)
                rep.segments_in = rep.segments_out = len(self.manifest.segments)
                rep.duration_ms = int((time.monotonic() - t0) * 1000)
                return rep
            self._cut_log_back(self.wal_key)   # a fold reads - and keeps - what is there
            self._cut_log_back(self.ops_key)
            # a damaged segment it cannot read is KEPT, never replaced: it is
            # not folded (nothing of it is known), so it stays referenced -
            # quarantined in place - and no later fold or collection deletes
            # it either. (A wrong key never gets this far: see _verify_key.)
            self._catch_up_index()   # the fold retires ops: none the index missed
            damaged: list[dict] = []
            holders: dict[str, list[dict]] = {}
            versions, carried, _ = self._load_checkpoints(unreadable=damaged, holders=holders)
            ops = self._read_ops()
            frames = self._wal_events("load-wal")
            rep.bytes_before = sum(self.store.size(f"{self.prefix}/{s['name']}") for s in self.manifest.segments)
            rep.segments_in = len(self.manifest.segments)
            now = now_ms()
            pre_ids = set(versions) | {r.id for _, recs in frames for r in recs}
            kept, pending_ops, unq_ids, folded, deferred = _fold_events(
                versions, _merge_events(carried + ops, frames), now, force=force)
            # quarantine decay: restore index visibility for expired flags
            for rid_ in unq_ids:
                self.index.mark_quarantined(rid_, False)
            # A fold that could not read a segment does not see every copy: an
            # op whose target is not in its output may still apply to a copy
            # in that segment - as for a rotate (see _carry_forward). Retiring
            # it served the record again once the segment was repaired, a
            # hard-deleted one included, while the purge counted as done. Such
            # ops ride on in the output's header at their original seqs, and
            # a hard delete among them stays pending until a fold that can
            # read the segment purges its copy there too.
            pend_seqs = {int(op.get("seq", 0)) for op in pending_ops}
            held_ops = ([op for op in _carry_forward(folded, kept)
                         if int(op.get("seq", 0)) not in pend_seqs] if damaged else [])
            held_hard = {op["id"] for op in held_ops if op.get("op") == "hard_delete" and op.get("id")}
            header_ops = sorted(pending_ops + held_ops, key=lambda op: int(op.get("seq", 0)))
            purged_ids = pre_ids - {r.id for r in kept}
            rep.records_purged = len(purged_ids)
            rep.hard_deleted_purged = len({op["id"] for op in folded
                                           if op.get("op") == "hard_delete" and op.get("id") in purged_ids
                                           and op["id"] not in held_hard})
            # write folded segment; the one fold that sees every copy retires
            # every op except the not-yet-due hard deletes, which keep their
            # original seqs in its header (atomic with it - never re-appended)
            quarantined = [dict(s, unreadable=True) for s in damaged]
            kept_names = {s["name"] for s in quarantined}
            replaced = {f"{self.prefix}/{s['name']}" for s in self.manifest.segments
                        if s["name"] not in kept_names}
            if quarantined:
                METRICS.inc("memd_segments_quarantined_total", len(quarantined),
                            help="damaged segments a compaction could not read and kept",
                            ns=self.namespace)
                _log.warning("namespace %s: compaction kept %d damaged segment(s) it could not "
                             "read: %s", self.namespace, len(quarantined), sorted(kept_names))
            if held_ops:
                _log.warning("namespace %s: %d delete(s) kept pending (%d hard): the damaged "
                             "segment(s) may hold copies of their records; a compaction that "
                             "reads them again finishes them", self.namespace, len(held_ops),
                             len(held_hard))
            name = f"seg-{ulid_new()}"
            if kept or header_ops:
                self._write_segment(name, kept, self.manifest.seq, header_ops, deferred)
            # everything that can fail before the commit runs before the
            # manifest changes: a full disk under the index then leaves the
            # old segment list in place, not one no commit ever confirmed.
            #
            # nothing this fold deleted is served (and a purged row goes
            # before the scrub below erases what it left in the file), and
            # what it superseded or quarantined is served as such
            self._settle_index(purged_ids, folded, kept)
            # a segment the index was built without reads again: this fold
            # merges it, so no open would find it - or its records - later
            lacks = self._index_lacks()
            back = lacks - {s["name"] for s in damaged}
            if back:
                again = [r for r in kept if r.id not in deferred
                         and any(s["name"] in back for s in holders.get(r.id, ()))]
                have = {r.id for r in self.index.get_many([r.id for r in again])}
                self._apply_to_index([r for r in again if r.id not in have], [], from_replay=True)
                self._set_index_lacks(lacks - back)
            self.index.flush()  # rows durable before advancing the watermark
            self.index.mark_applied(self.manifest.seq)
            bounds = self._log_bounds()   # what this fold read: all it may delete
            self.manifest.segments = quarantined + (
                [self._segment_entry(name, kept, self.manifest.seq, "compact", header_ops)]
                if kept or header_ops
                else []
            )
            # an empty output is committed explicitly too ("" at this seq): the
            # old segments it replaces must never read as lost checkpoints
            self.manifest.checkpoint = name if kept or header_ops else ""
            self.manifest.checkpoint_seq = self.manifest.seq
            self.manifest.checkpoint_gen = self.manifest.version + 1  # the commit's
            # This fold retires every op it applied: a record they deleted is
            # now simply absent. The index image referenced so far predates
            # that, and nothing replayable would delete those records from it
            # again - a cold open served every acked soft delete since it was
            # taken. It is unreferenced in the same commit; the snapshot
            # published below (if the namespace is past the size floor)
            # replaces it.
            self.manifest.compact_seq = self.manifest.seq
            self.manifest.wal_base_seq = self.manifest.seq  # as in _rotate_locked
            stale_snapshots = {self._snapshot_key(n) for n in (
                self.manifest.snapshot_name,
                (self.manifest.vector_snapshot or {}).get("name", "")) if n}
            self.manifest.snapshot_name, self.manifest.snapshot_seq = "", 0
            self.manifest.vector_snapshot = {}
            # a purge of hard-deleted records: every cache of them must follow
            # (also one an earlier compaction began and could not finish: this
            # fold no longer sees its deletes)
            purged = self._purge_owed or (
                sum(1 for op in folded if op.get("op") == "hard_delete") > len(pending_ops))
            self._purge_owed = purged
            self._unswept |= replaced | stale_snapshots
            if purged:
                self.manifest.scrub_seq = self.manifest.seq
            # commit the new-segment-only view BEFORE deleting anything it
            # replaces - see docstring crash-ordering note
            self._persist_manifest()
            # seal the writer BEFORE unlinking the wal it points at - see
            # _seal_wal_writer_locked for what happens otherwise
            self._seal_wal_writer_locked()
            self._drop_log(self.wal_key, bounds[0])
            self._drop_log(self.ops_key, bounds[1])
            # (none of them is in the manifest just committed; segments first:
            # a snapshot that cannot be deleted does not fail the fold)
            for key in sorted(self._unswept, key=lambda k: (k.endswith(".snap"), k)):
                try:
                    self.store.delete(key)
                except Exception:  # noqa: BLE001
                    if not key.endswith(".snap"):
                        raise
                    continue   # an index snapshot, unreferenced now: collected later
                self._unswept.discard(key)
            self._reset_wal_frames()
            # rebuild pending-purge tracking with only still-pending (not-due)
            # ops - and those held for a damaged segment, never due again here
            self._pending_hard = []
            self._pending_hard_ids = set()
            for op in pending_ops:
                if op.get("id"):
                    self._track_pending_hard(op["id"], int(op.get("deadline", 0)))
            for rid in held_hard:
                self._track_pending_hard(rid, _HELD_FOR_QUARANTINE)
            self._persist_manifest()
            self._maintenance_ok()
            self._purge_owed = False
            scrub_seq = self.manifest.scrub_seq if purged else 0
            METRICS.set_gauge("memd_pending_purges", len(self._pending_hard), ns=self.namespace)
            rep.segments_out = len(self.manifest.segments)
            rep.records_folded = len(kept)
            rep.bytes_after = self.store.size(f"{self.prefix}/{name}") if kept or header_ops else 0
            self.index.invalidate_vec_cache()  # fold dead rows out of the scan matrix
            if scrub_seq:
                # announced under the namespace lock: an LRU eviction, which
                # takes it, then sees the scrub and leaves the namespace open
                self._scrub_begin()
        ann_ticket = 0
        if scrub_seq:
            # The text is gone from durable data; now from this cache - OUTSIDE
            # the namespace lock. The scrub waits until no reader holds a
            # snapshot older than it: a snapshot copy's pinned image (aborted),
            # or a reader memd does not control, for as long as that one holds
            # on (D10: it never gives up). Under the lock, every append and
            # close() waited with it - for that reader's whole lifetime. A
            # close interrupts it (the next open finishes it, in the
            # background); the LRU does not evict the namespace meanwhile.
            try:
                if self.index.scrub():
                    self._mark_scrubbed(self.index, scrub_seq)
                # ...and from the ANN sidecar: its files go now (usearch removal
                # only marked the purged vectors), and it is rebuilt from SQLite -
                # after the scrub, whose full VACUUM may renumber rowids
                with self._lock:
                    ann = self.index.ann
                    if ann is not None and not self.index.closing:
                        ann_ticket = ann.purged(scrub_seq)
            finally:
                self._scrub_end()
        if self.index.closing:
            # a close cut the scrub short: no snapshot of this index now (the
            # next open finishes the scrub; close() collects orphans)
            rep.duration_ms = int((time.monotonic() - t0) * 1000)
            return rep
        # Compaction is the natural snapshot point: the index has just been
        # folded and stamped with this manifest.seq, and compaction already
        # costs O(live) and runs off the request path (pass 17), so the
        # snapshot rides along instead of adding a new maintenance schedule.
        #
        # OUTSIDE the namespace lock, deliberately: the snapshot is an
        # O(index bytes) backup + gzip, and taking it under that lock blocked
        # every writer on the namespace for its whole duration (a writer sat
        # 900s on `with self._lock` in append). It reads a consistent image via
        # sqlite's online backup API, so it needs no such exclusion.
        if ann_ticket and self.index.ann is not None:
            # the purge's sidecar rebuild, so the snapshot below carries a
            # sidecar image without the purged vectors (outside the namespace
            # lock: writes go on meanwhile; the old sidecar serves)
            self.index.ann.wait_built(ann_ticket, timeout_s=self.VECTOR_PURGE_REBUILD_WAIT_S)
        self.write_index_snapshot()
        if self.manifest.snapshot_name and self.manifest.snapshot_seq < self._snapshot_floor():
            self._drop_snapshot("predates a purge")  # (publish refuses such an image; belt and braces)
        if purged:
            # Orphans a crash left (a segment or snapshot written but never
            # committed) were written under an older generation than this
            # commit: collect them now, not at the next process start - they
            # may hold the text this purge just removed.
            self._collect_garbage_now(defer_audit=False)
        rep.duration_ms = int((time.monotonic() - t0) * 1000)
        return rep

    def _settle_index(self, dropped: set[str], folded: list[dict], kept: list[MemoryRecord]) -> None:
        """(compaction, ns lock held) Make the index agree with the fold on
        every record an op it retires touched. Ids the fold dropped -
        deleted - that the index still serves: a hard-deleted one's rows
        go, a soft-deleted one is tombstoned. A kept record a supersede or
        quarantine op targets: its index row gets the fold's supersedence
        and quarantine flag. The write path applies every op, so this finds
        nothing - except in a cache an older build left behind an op it
        never applied (a rotate that raised first, a close that stamped the
        watermark past it): no replay applies such an op, and this fold
        retires it."""
        fix = []
        if dropped:
            hard = {op["id"] for op in folded if op.get("op") == "hard_delete" and op.get("id") in dropped}
            at = {_op_target(op): _op_at(op) for op in folded if op.get("op") == "tombstone"}
            for rec in self.index.get_many(sorted(dropped)):
                if rec.id in hard:
                    fix.append({"op": "hard_delete", "id": rec.id})
                elif not rec.deleted:
                    fix.append({"op": "tombstone", "id": rec.id, "at": at.get(rec.id) or now_ms()})
        flagged = {_op_target(op) for op in folded if op.get("op") in ("supersede", "quarantine")}
        want = {r.id: r for r in kept if r.id in flagged}
        flags = []
        for rec in self.index.get_many(sorted(want)):
            w = want[rec.id]
            if w.time.superseded_by and rec.time.superseded_by != w.time.superseded_by:
                flags.append(("supersede", rec.id, w))
            if bool(w.meta.get("quarantined")) != bool(rec.meta.get("quarantined")):
                flags.append(("quarantine", rec.id, w))
        if not fix and not flags:
            return
        METRICS.inc("memd_index_settled_total", len(fix) + len(flags),
                    help="records a compaction found the index serving unlike the log "
                         "(a delete, supersede or quarantine it never applied)",
                    ns=self.namespace)
        _log.warning("namespace %s: the index served %d record(s) unlike the log (%d deleted, "
                     "%d superseded or (un)quarantined); applied the log's state",
                     self.namespace, len(fix) + len(flags), len(fix), len(flags))
        if fix:
            self.index.apply_ops_batch(fix)
        for kind, rid, w in flags:
            if kind == "supersede":
                self.index.mark_superseded(rid, w.time.superseded_by,
                                           w.time.invalidated_at or now_ms())
            else:
                # (clearing scrubs the stored meta flag too, as a decay does)
                self.index.mark_quarantined(rid, bool(w.meta.get("quarantined")))

    def _compaction_is_noop(self) -> bool:
        """True only when folding provably cannot change anything.

        Deliberately conservative - every condition must hold:
          - at most one segment, so there is nothing to merge;
          - an empty WAL and ops log, so there is nothing to apply;
          - no scheduled hard delete, so no purge deadline is waiting;
          - no quarantined rows, so no decay is pending;
          - no earlier compaction failed before it committed and deleted
            what it replaced.
        Any doubt falls through to the real compaction.
        """
        try:
            if len(self.manifest.segments) > 1:
                return False
            if self._pending_hard or self._uncommitted or self._unswept or self._purge_owed:
                return False
            if self.store.size(self.wal_key) or self.store.size(self.ops_key):
                return False
            if self.index.stats().get("quarantined"):
                return False
        except Exception:
            return False
        return True

    def drop_missing_segments(self) -> list[str]:
        """Give up on the referenced segments the store does not have, and
        return their names. For an operator who knows the objects are lost
        for good: no fold does this by itself, because a dropped reference
        cannot be restored - a file put back later is garbage. A compaction
        follows, which finishes the deletes that were held for them. Segments
        that exist but do not read are kept."""
        self._refuse_if_read_only("dropping a segment")
        with self._lock:
            self._ensure_open()
            gone = [s["name"] for s in self.manifest.segments
                    if not self.store.exists(f"{self.prefix}/{s['name']}")]
            if not gone:
                return []
            self.manifest.segments = [s for s in self.manifest.segments if s["name"] not in gone]
            if self.manifest.checkpoint in gone:
                self.manifest.checkpoint = ""
            self._persist_manifest()
            self._set_index_lacks(self._index_lacks())
        METRICS.inc("memd_segments_dropped_total", len(gone),
                    help="missing segments an operator gave up on", ns=self.namespace)
        _log.warning("namespace %s: dropped the references to %d missing segment(s): %s",
                     self.namespace, len(gone), gone)
        if self._audit_sink is not None:
            for name in gone:
                self._audit_sink("segment_dropped", name, {"reason": "missing"})
        self.compact()
        return gone

    def rebuild_index(self) -> int:
        # a replica rebuilds itself from durable data whenever it must (see
        # memd.storage.replica): it is not rebuilt in place on request
        self._refuse_if_read_only("rebuild_index")
        # lock: same completeness requirement as export - a concurrent
        # rotate/compact must not delete segments mid-replay, and concurrent
        # searches must never observe a wiped (partial) index
        with self._lock:
            self._ensure_open()
            skipped: list[dict] = []
            versions, carried, _ = self._load_checkpoints(unreadable=skipped)
            ops = self._read_ops()
            frames = self._wal_events("load-wal")
            self.index.wipe()
            self._set_index_lacks({s["name"] for s in skipped})
            # the same ordered replay as open (applying every op after every
            # record deleted re-adds and resurrected WAL-resident deletes)
            self._replay_into_index(versions, _merge_events(carried + ops, frames))
            self._index_owed = None
            self.index.flush()
            if self._wal_writer is not None:
                # frames whose appenders still wait for their fsync: the
                # watermark must not outlive them
                self._durably_written(self._written_pos, self._log_gen)
            self.index.mark_applied(self.manifest.seq)
        return len(set(versions) | {r.id for _, recs in frames for r in recs})

    # ------------------------------------------------------------------ exports / stats

    def export_jsonl_iter(self):
        """Streaming anti-lock-in export: yields one NDJSON line at a time.

        Why streaming: the previous formulation built the ENTIRE namespace
        as a single bytes blob before the first byte left the process -
        O(namespace) memory on a request path, gigabytes at hosted scale.
        This generator holds O(live records) as objects and O(1) line-sized
        serialization buffers (the residual object residency is inherent to
        in-process fold state; an external sort would be needed to go lower).
        Lock held only for the segment read phase - same completeness
        guarantee as before (a concurrent rotate/compact cannot delete
        segments mid-read), never across caller consumption.

        Exports what a read can see (_visible_records). It used to dump the
        raw stored copies with no op applied: records deleted - soft or hard,
        acked - came back out of every export until a compaction purged them,
        and superseded facts lost their supersedence.

        A WAL frame that does not read is left out, not refused (it used to
        make the recovery path itself refuse), and so is a segment that is
        damaged or missing: last_export_skipped says where it is (see
        _visible_records)."""
        recs, _skipped = self.export_records()
        for r in recs:
            yield self.export_line(r)

    def export_records(self) -> tuple[list[MemoryRecord], list[dict]]:
        """The fold export_jsonl_iter streams, done now: (every record a read
        can see, in export order; the WAL frames and segments it left out -
        this export's, whatever another export sets last_export_skipped to
        meanwhile). A streaming surface learns from it, before its first
        byte, whether the export is complete (see Memory.export_stream)."""
        refuse_after_fork(self._pid)
        with self._lock:
            recs = self._visible_records()
            skipped = list(self.last_export_skipped)
        recs.sort(key=lambda r: (r.time.t_ingested, r.id))
        return recs, skipped

    @staticmethod
    def export_line(rec: MemoryRecord) -> bytes:
        """One export NDJSON line. A NaN or infinity that an earlier version
        stored goes out as null: the bare token is not JSON."""
        d = rec.to_dict()
        try:
            line = json.dumps(d, separators=(",", ":"), allow_nan=False)
        except ValueError:
            line = json.dumps(finite_or_null(d), separators=(",", ":"))
        return line.encode() + b"\n"

    def _visible_records(self) -> list[MemoryRecord]:
        """Every record a read can see, folded from durable state in the one
        seq order open and compaction use. Soft- and hard-deleted records are
        left out - a hard-deleted one also while its purge is pending and its
        bytes still sit in a segment. Superseded and quarantined records stay
        (history; the flags travel with them).

        last_export_skipped lists what does not read as {"log", "at",
        "fault"}: a WAL frame (see _wal_events), or a whole segment - its
        object key, at 0, "missing" or "damaged"."""
        lost: list[dict] = []
        versions, carried, _ = self._load_checkpoints(where="export-segment", unreadable=lost)
        skipped = [self._lost_segment(s) for s in lost]
        frames = self._wal_events("export-wal", skipped=skipped)
        self.last_export_skipped = skipped
        kept, _pending, _unq, _folded, deferred = _fold_events(
            versions, _merge_events(carried + self._read_ops(), frames), now_ms(), force=False)
        return [r for r in kept if r.id not in deferred]

    def _lost_segment(self, seg: dict) -> dict:
        key = f"{self.prefix}/{seg['name']}"
        return {"log": key, "at": 0, "fault": "damaged" if self.store.exists(key) else "missing"}

    def export_jsonl(self) -> bytes:
        # buffered variant for CLI/SDK callers that want one blob
        return b"".join(self.export_jsonl_iter())

    def stats(self) -> dict:
        st = self.index.stats()
        st["segments"] = len(self.manifest.segments)
        st["wal_bytes"] = self.manifest.wal_size
        # real on-disk bytes (was: a record count mislabeled as bytes)
        st["segment_bytes"] = sum(
            self.store.size(f"{self.prefix}/{s['name']}") for s in self.manifest.segments
        )
        st["segments_collected"] = self.segments_collected
        st["snapshots_collected"] = self.snapshots_collected
        # failing automatic maintenance (None while healthy): writes succeed
        # meanwhile, and the logs grow until a fold succeeds
        st["maintenance"] = self.maintenance_status()
        return st

    def close(self) -> None:
        """Commit, collect, and let go of everything. The log handle, the
        index and the namespace's lock or lease are released whatever fails
        before them: a lock left behind kept every other process out until
        this one ended. A manifest commit that failed is raised after that:
        no acked write is lost with it (the logs are durable, and the next
        open replays them). An interrupted close (Ctrl-C) can be repeated;
        after a finished one this does nothing: the namespace may be another
        writer's by then, and its garbage is not ours to collect."""
        if self._pid != os.getpid():
            return   # a forked child: all of it is the parent's
        with self._close_mutex:
            if not self._released:
                self._close_and_release()

    def _close_and_release(self) -> None:
        with self._lock:
            if not self._closed:
                # closed - not destroyed - from here on: a caller still
                # holding this store (a forwarded call that outlived the
                # close's drain) gets NamespaceClosedError, never a log
                # reopened after the namespace's lock was released
                self._closed = True
                self._evicted = True
        failed: Exception | None = None
        committed = False
        try:
            if not self._lost and self.lease_lost():
                self._lost = True   # fenced: another node reclaimed the lease
            if not self._lost:
                with self._lock:
                    self._try_cut_logs_back()
                    if self._manifest_dirty:
                        try:
                            self._persist_manifest()
                        except LeaseLostError:
                            pass   # fenced by the write itself: nothing of ours to persist
                        except Exception as ex:  # noqa: BLE001 - raised below
                            failed = ex
                            METRICS.inc("memd_close_commit_failures_total",
                                        help="namespace closes whose manifest commit failed",
                                        ns=self.namespace)
                            _log.error("namespace %s: the manifest commit at close failed (%s: %s); "
                                       "the next open replays the log", self.namespace,
                                       type(ex).__name__, ex)
                    committed = not self._uncommitted
                if not self._lost and self.lease_lost():
                    self._lost = True
            if not self._lost:
                # a clean close collects what a crash orphaned, while this
                # process still holds the namespace; the engine audits it
                # (take_collected). Nothing is collected after a failed commit
                self._collect_garbage_now(defer_audit=True)
                if self._maint_failure is not None:
                    # the gauge counts OPEN namespaces failing maintenance
                    METRICS.set_gauge("memd_ns_maintenance_failing", 0, ns=self.namespace)
        finally:
            try:
                # (sealed, not just closed: an append still waiting for its
                # fsync learns from the seal whether it is durable)
                self._seal_wal_writer_locked()
                if not self._lost:
                    # fold the index watermark so the next open only replays
                    # the tail (and an event the index failed to apply:
                    # _index_mark)
                    try:
                        self.index.flush()
                        self.index.mark_applied(self._index_mark())
                        self._note_durable()
                    except Exception:  # noqa: BLE001 - closed/deleted index; replay covers it
                        pass
                self._close_index(quiet=self._lost or failed is not None)
            finally:
                if self._lost:
                    # another writer owns it: persist nothing, collect nothing
                    # (the engine then drops this node's copy - see
                    # _close_claimed), and the lease is not ours to release
                    self._owner_lease = None
                # not a clean end while a commit may still land: the next
                # holder of an S3 lease then fences the logs first
                self._release_ownership(clean=committed)
                self._released = True
        if failed is not None:
            raise failed

    def _close_index(self, quiet: bool = True) -> None:
        """Close the index - which interrupts a purge scrub waiting for its
        readers - and let an open's background scrub thread end with it;
        then release the cache lock."""
        try:
            self.index.close()
        except Exception:
            if not quiet:
                raise
        finally:
            t = self._scrub_thread
            if t is not None and t is not threading.current_thread():
                t.join(timeout=5.0)
            self._release_cache_lock()

    def _release_cache_lock(self) -> None:
        fd, self._cache_lock = getattr(self, "_cache_lock", None), None
        _unlock_cache(fd)

    def _release_ownership(self, *, clean: bool = True, discard: bool = False) -> None:
        if self._owner_guard is not None:
            # not self._owner_guard(): it is spent before it runs, and after an
            # interrupt the next close() would have nothing left to call
            _release_owner(self._owner_fd, self._owner_guard)
            self._owner_guard = self._owner_path = self._owner_fd = None
        if self._owner_lease is not None:
            try:
                self.store.release_owner(self._owner_lease, clean=clean, discard=discard)
            except TypeError:
                self.store.release_owner(self._owner_lease)   # a store without the modes
            except Exception:
                pass  # a lease expires on its own; never fail teardown on it
            self._owner_lease = None


class _MigrationPreview(NamespaceStore):
    """A format-1 namespace read WITHOUT opening it: the inputs of
    _plan_legacy only. No owner lock, no index cache created (a node's old
    index is read read-only if it has one), nothing written - what a report
    before the upgrade needs."""

    _PREVIEW = True

    def __init__(self, namespace: str, store: ObjectStore, envelope: KeyEnvelope | None,
                 cache_dir: str):
        self.namespace = namespace
        self.store = store
        self.envelope = envelope or NullKeyEnvelope()
        if self.envelope.enabled and not self.envelope.has_key(namespace):
            # nothing of it can be encrypted, and a key must not be minted
            self.envelope = NullKeyEnvelope()
        self.prefix = f"ns/{namespace}"
        self.wal_key = f"{self.prefix}/wal"
        self.ops_key = f"{self.prefix}/ops"
        self.manifest_key = f"{self.prefix}/manifest.json"
        raw = store.get(self.manifest_key)
        self.manifest = Manifest.from_dict(json.loads(raw)) if raw else Manifest()
        self._index_path = os.path.join(cache_dir, f"{namespace.replace('/', '__')}.sqlite")

    def _legacy_index_rows(self) -> tuple[int, dict[str, tuple]] | None:
        import sqlite3

        if not os.path.exists(self._index_path):
            return None
        # read-only, and without creating the -wal/-shm files a WAL-mode
        # reader otherwise leaves behind - unless a live -wal holds rows
        mode = "mode=ro" if os.path.exists(self._index_path + "-wal") else "immutable=1"
        try:
            con = sqlite3.connect(f"file:{self._index_path}?{mode}", uri=True)
        except sqlite3.Error:
            return None
        try:
            row = con.execute("SELECT v FROM meta WHERE k='applied_seq'").fetchone()
            applied = int(row[0]) if row and row[0] else 0
            if applied <= 0:
                return None
            rows = con.execute(
                "SELECT id, deleted, superseded_by, invalidated_at FROM records").fetchall()
        except (sqlite3.Error, ValueError):
            return None
        finally:
            con.close()
        return applied, {r[0]: (r[1], r[2], r[3]) for r in rows}

    def preview(self) -> dict:
        return self._plan_legacy(self._read_ops())["report"]


class _ReplicaOpen:
    """A replica open running in the background (StorageEngine.
    _replica_within_wait)."""

    __slots__ = ("started", "done", "rep", "error")

    def __init__(self):
        self.started = time.monotonic()
        self.done = threading.Event()
        self.rep = None
        self.error: BaseException | None = None


class StorageEngine:
    """Manages namespaces over an ObjectStore. Stateless compute: any process
    can open any namespace by replaying the object-store log."""

    def __init__(
        self,
        root: str,
        envelope: KeyEnvelope | None = None,
        store: ObjectStore | None = None,
        cache_dir: str | None = None,
        wal_rotate_bytes: int = DEFAULT_WAL_ROTATE_BYTES,
        wal_rotate_frames: int = DEFAULT_WAL_ROTATE_FRAMES,
        max_open_namespaces: int = 64,
        lexical: dict | None = None,
        vector_index: dict | None = None,
        cache_sweep_s: float | None = None,
        read_only: bool = False,
        replica_refresh_s: float | None = None,
        max_replicas: int | None = None,
        replica_idle_s: float | None = None,
        replica_max_staleness_s: float | None = None,
        replica_refresh_wait_s: float | None = None,
        replica_connect_timeout_s: float | None = None,
        replica_read_timeout_s: float | None = None,
        replica_max_attempts: int | None = None,
    ):
        self._pid = os.getpid()   # see refuse_after_fork
        self.root = root
        # {"backend": "fts5"|"tantivy", "commit_ms", "commit_docs"}
        self.lexical = dict(lexical or {})
        # {"mode": "flat"|"auto"|"usearch", ...}: the vector lane's ANN sidecar
        self.vector_index = dict(vector_index or {})
        self.store = store or LocalObjectStore(root)
        self.envelope = envelope
        self.cache_dir = cache_dir or os.path.join(root, "_cache")
        self.wal_rotate_bytes = wal_rotate_bytes
        self.wal_rotate_frames = wal_rotate_frames
        # LRU-bounded open-namespace table. Every open NamespaceStore pins a
        # SQLite connection + WAL handle + manifest; the tenant mix is
        # "many tiny, heavy tail, mostly idle", so an unbounded table
        # leaks fds/RAM in proportion to tenants EVER touched, not tenants
        # ACTIVE. Idle stores close cleanly: all state is durable blobs +
        # manifest; reopen replays the tail. Pinned namespaces (the facade's
        # default) are never evicted.
        self._namespaces: "OrderedDict[str, NamespaceStore]" = OrderedDict()
        self._pinned: set[str] = set()
        self.max_open_namespaces = max(1, int(max_open_namespaces))
        self._lock = threading.RLock()
        self._closed = False   # set by close(): nothing opens after it
        # ns -> [lock, users]: serializes opening (and destroying) ONE
        # namespace without holding the engine lock (see namespace())
        self._opening: dict[str, list] = {}
        # audit_hook(ns, action, target, detail): where engine-initiated events
        # (segment collection at open) are audited. The Memory facade routes
        # them into the ledger it owns; without one they are appended to the
        # namespace's ledger directly.
        self.audit_hook = None
        # open_hook(ns, store): called (outside every lock) after a namespace
        # is opened. The Memory facade schedules the purges that are due at
        # open there - a hard delete whose deadline passed while the process
        # was down, or one the migration recovered - instead of leaving the
        # text on disk until the next write happens to check.
        self.open_hook = None
        # close_hook(ns, lost): called before a namespace store is closed (LRU
        # eviction, engine close) - while its lease is still held - or after
        # it was dropped because another writer took it over (lost=True).
        # The Memory facade flushes and drops its per-namespace state there:
        # buffered audit entries must be written under the lease, and a later
        # tenure must not start from this one's ledger tail or search cache.
        self.close_hook = None
        # Hard delete: on a store with leases (several nodes on one bucket) this node
        # drops its local copy of every namespace another node has taken
        # over since it last served it - at startup, then every
        # cache_sweep_s (see sweep_stale_caches). 0: never.
        if cache_sweep_s is None:
            cache_sweep_s = float(os.environ.get("MEMD_CACHE_SWEEP_S") or DEFAULT_CACHE_SWEEP_S)
        self.cache_sweep_s = float(cache_sweep_s)
        self._sweep_stop = threading.Event()
        self._sweeper: threading.Thread | None = None
        # Read replicas (memd.storage.replica): namespaces this
        # engine follows WITHOUT their lease, in a table of their own (LRU,
        # max_replicas), refreshed every replica_refresh_s by one thread, and
        # closed - their caches deleted - once unread for replica_idle_s. A
        # read-only engine (Memory(read_only=True)) opens EVERY namespace
        # that way and writes nothing at all.
        self.read_only = bool(read_only)

        def _env(name, default):
            v = os.environ.get(name)
            return float(v) if v not in (None, "") else default

        self.replica_refresh_s = float(replica_refresh_s if replica_refresh_s is not None
                                       else _env("MEMD_REPLICA_REFRESH_S", 2.0))
        self.max_replicas = max(1, int(max_replicas if max_replicas is not None
                                       else _env("MEMD_MAX_REPLICAS", 64)))
        self.replica_idle_s = float(replica_idle_s if replica_idle_s is not None
                                    else _env("MEMD_REPLICA_IDLE_S", 300.0))
        if replica_max_staleness_s is None:
            ms = _env("MEMD_REPLICA_MAX_STALENESS_MS", None)
            replica_max_staleness_s = ms / 1000.0 if ms is not None else 3 * max(self.replica_refresh_s, 0.5)
        self.replica_max_staleness_s = float(replica_max_staleness_s)
        # a stale replica's read waits at most this long for a refresh (the
        # one in flight, or one it starts) - never on a refresh stuck longer
        # than that - then fails over (see ReplicaStore.ensure_fresh); and so
        # long for the replica's open (see replica(backoff=True))
        if replica_refresh_wait_s is None:
            ms = _env("MEMD_REPLICA_REFRESH_WAIT_MS", None)
            replica_refresh_wait_s = ms / 1000.0 if ms is not None else 1.0
        self.replica_refresh_wait_s = max(0.0, float(replica_refresh_wait_s))
        # what a replica's store and key provider calls may take (its own
        # clients: see S3ObjectStore.read_view, KeyEnvelope.read_view)
        self.replica_io = {
            "connect_timeout_s": float(replica_connect_timeout_s if replica_connect_timeout_s is not None
                                       else _env("MEMD_REPLICA_CONNECT_TIMEOUT_S", 2.0)),
            "read_timeout_s": float(replica_read_timeout_s if replica_read_timeout_s is not None
                                    else _env("MEMD_REPLICA_READ_TIMEOUT_S", 5.0)),
            "max_attempts": max(1, int(replica_max_attempts if replica_max_attempts is not None
                                       else _env("MEMD_REPLICA_MAX_ATTEMPTS", 2))),
        }
        self._replica_backend_: tuple | None = None
        # ns -> (retry at (monotonic), backoff s, the error): replica opens
        # that failed (see replica(backoff=True))
        self._replica_failed: "OrderedDict[str, tuple]" = OrderedDict()
        self._replicas: "OrderedDict[str, object]" = OrderedDict()
        self._replica_opening: dict[str, list] = {}
        # ns -> _ReplicaOpen: opens running in the background for reads that
        # stopped waiting for them (see _replica_within_wait)
        self._replica_bg: dict[str, _ReplicaOpen] = {}
        self._replica_path: str | None = None
        self._replica_lock_fd: int | None = None
        self._replica_lock_path: str | None = None
        self._replica_stop = threading.Event()
        self._refresher: threading.Thread | None = None
        self.replica_refresh_workers = 8
        # replica_hook(ns, store, records): a replica was opened (records
        # None) or applied records (the Memory facade derives their vectors)
        self.replica_hook = None
        if (self.cache_sweep_s > 0 and not self.read_only
                and callable(getattr(self.store, "try_acquire_owner", None))):
            self._sweeper = threading.Thread(target=self._sweep_loop, name="memd-cache-sweep",
                                             daemon=True)
            self._sweeper.start()

    def _closing(self, ns: str, lost: bool = False) -> None:
        if self.close_hook is not None:
            try:
                self.close_hook(ns, lost)
            except Exception:  # noqa: BLE001 - a hook never blocks a close
                METRICS.inc("memd_close_hook_failures_total",
                            help="namespace-close hooks that raised", ns=ns)

    def pin_namespace(self, ns: str) -> None:
        """Mark a namespace as process-resident (never LRU-evicted). The
        Memory facade pins its default because it holds a direct reference
        that must stay valid across unrelated namespace churn."""
        ns = _validate_ns(ns)
        with self._lock:
            self._pinned.add(ns)
            if ns in self._namespaces:
                self._namespaces.move_to_end(ns)

    def _evict_locked(self) -> list[tuple[str, "NamespaceStore", list]]:
        """Pick least-recently-used stores past the cap and take them out of
        the table. A store whose ns-lock cannot be taken without blocking has
        an operation in flight - skip it this round rather than yank its
        index out from under the caller. Each victim is write-closed and
        returned with its ns lock and open lock held: the caller closes it
        with _close_claimed OUTSIDE the engine lock. Its clean close lists
        and collects the namespace's objects (_collect_garbage_now), an
        O(namespace objects) store round trip that stalled every other
        namespace's open while it ran under the engine lock; the open lock
        keeps a reopen of the same namespace waiting until it is done."""
        victims: list[tuple[str, NamespaceStore, list]] = []
        while len(self._namespaces) > self.max_open_namespaces:
            evicted_any = False
            for name in list(self._namespaces):  # oldest first (LRU order)
                if len(self._namespaces) <= self.max_open_namespaces:
                    return victims
                if name in self._pinned:
                    continue  # process-resident: never evicted
                victim = self._namespaces[name]
                if not victim._lock.acquire(blocking=False):
                    continue  # in-flight op on this store; retry next pass
                if victim.scrubbing:
                    # a purge's scrub (outside the namespace lock) may be
                    # waiting for a reader of the index: a close would cut
                    # it short and leave it to the next open - skip it
                    victim._lock.release()
                    continue
                ent = self._claim_open_locked(name)
                if ent is None:  # being destroyed: that closes it
                    victim._lock.release()
                    continue
                # write-close BEFORE close(): a straggler holding an old
                # reference must fail fast instead of appending alongside
                # the store's reopened successor (forked WAL/seq state)
                victim._closed = True
                victim._evicted = True
                del self._namespaces[name]
                victims.append((name, victim, ent))
                METRICS.inc("memd_ns_evictions_total",
                            help="open namespace stores closed by the LRU cap")
                evicted_any = True
            if not evicted_any:
                return victims  # everything pinned or busy: cap exceeded by design
        return victims

    def _claim_open_locked(self, ns: str) -> list | None:
        """Take `ns`'s open lock without blocking (the caller holds the engine
        lock, which may not wait on it): None if an open or destroy holds it."""
        ent = self._opening.setdefault(ns, [threading.Lock(), 0])
        if not ent[0].acquire(blocking=False):
            return None
        ent[1] += 1
        return ent

    def _close_claimed(self, name: str, nstore: "NamespaceStore", ent: list,
                       held: bool) -> list[tuple[str, dict]]:
        """Close a store taken out of the table (outside the engine lock),
        then release its claim; `held`: this thread holds its ns lock too.
        Returns what its clean close collected, for the caller to audit."""
        try:
            self._closing(name)
            try:
                nstore.close()  # flushes manifest + index watermark durably
            except Exception as ex:  # noqa: BLE001 - it released everything all the same
                _log.warning("namespace %s: closed with an error (%s: %s)", name,
                             type(ex).__name__, ex)
                METRICS.inc("memd_ns_evict_close_errors_total",
                            help="errors while closing an evicted namespace store")
            finally:
                if held:
                    nstore._lock.release()
            if nstore._lost:
                # another node took it over: this node's copy is stale - and
                # may hold text that node hard-deletes. The open lock is
                # still held: nothing reopens it meanwhile.
                self._drop_if_superseded(name, "lease_lost")
            return [(name, d) for d in nstore.take_collected()]
        finally:
            self._release_claim(name, ent)

    def _release_claim(self, name: str, ent: list) -> None:
        """Release an open lock taken with _claim_open_locked."""
        ent[0].release()
        with self._lock:
            ent[1] -= 1
            if ent[1] == 0 and self._opening.get(name) is ent:
                del self._opening[name]

    def _drop_if_superseded(self, ns: str, reason: str | None = None) -> bool:
        """(ns open lock held, ns not open here) Delete this node's local
        copy of `ns` (_drop_cache_files) if another tenure superseded it
        (_cache_superseded) and no other process serves from it. `reason`
        (a metric label) defaults to why it is stale.

        Decided and done under the namespace's cache lock held exclusively,
        taken without waiting (_lock_cache): a process sharing the cache
        directory that has the caches open - or is opening them - holds it
        shared, and the copy is then left to the next sweep. Checking that
        no process had the index open and deleting after let one open it in
        between and lose its live files; and with the .sqlite missing (an
        open rebuilding it) the tantivy copy and the sidecar were deleted as
        orphaned with no check at all."""
        lock_path = _cache_lock_path(self.cache_dir, ns)
        lock = _lock_cache(lock_path, exclusive=True)
        if lock is None:
            return False   # in use by another process (or engine) sharing the directory
        dropped = False
        try:
            try:
                why = self._cache_superseded(ns)
            except Exception as ex:  # noqa: BLE001 - the next sweep retries
                METRICS.inc("memd_index_cache_sweep_failures_total",
                            help="local cache sweeps that failed", detail=type(ex).__name__)
                return False
            if why is None:
                return False
            try:
                dropped = _drop_cache_files(self.cache_dir, ns, if_unused=True)
            except Exception as ex:  # noqa: BLE001 - the next sweep or open retries
                _log.warning("namespace %s: could not drop the local index cache (%s)", ns, ex)
                return False
        finally:
            # the lock file goes with the caches it guarded (an opener
            # waiting on it then takes a new one - see _lock_cache)
            _unlock_cache(lock, lock_path if dropped and not _cache_left(self.cache_dir, ns) else None)
        if dropped:
            METRICS.inc("memd_index_cache_drops_total",
                        help="local index caches dropped: another node took the namespace over",
                        reason=reason or why)
            _log.info("namespace %s: local index cache dropped (%s)", ns, reason or why)
        return dropped

    @contextlib.contextmanager
    def _ns_open_lock(self, ns: str):
        """Hold `ns`'s open lock (not the engine lock). Taken before the
        engine lock, never while holding it."""
        with self._lock:
            ent = self._opening.setdefault(ns, [threading.Lock(), 0])
            ent[1] += 1
        try:
            with ent[0]:
                yield
        finally:
            with self._lock:
                ent[1] -= 1
                if ent[1] == 0 and self._opening.get(ns) is ent:
                    del self._opening[ns]

    def _refuse_if_closed(self) -> None:
        """A namespace opened after close() held its lock until the process
        ended, and every other process waited for a writer that was gone."""
        if self._closed:
            raise NamespaceClosedError("this Memory is closed")

    def namespace(self, ns: str) -> NamespaceStore:
        refuse_after_fork(self._pid)
        ns = _validate_ns(ns)
        self._refuse_if_closed()
        if self.read_only:
            return self.replica(ns)
        evicted: list[tuple[str, NamespaceStore, list]] = []
        opened = False
        stale = None
        with self._lock:
            nstore = self._namespaces.get(ns)
            if nstore is not None and ns not in self._pinned and (nstore._lost or nstore.lease_lost()):
                # fenced: another node reclaimed its lease. Its in-memory
                # state is stale, so drop it WITHOUT persisting anything, and
                # reopen - which re-acquires, or raises NamespaceBusyError
                # while the other node holds it
                del self._namespaces[ns]
                stale, nstore = nstore, None
                stale._closed = True
                stale._evicted = True
            if nstore is not None:
                self._namespaces.move_to_end(ns)
        if stale is not None:
            self._drop_stale(ns, stale)
        if nstore is None:
            # Opened under this namespace's own lock, not the engine's. An
            # open replays the namespace, and the first one after an upgrade
            # migrates it too - 25 s at 120K records - and holding the engine
            # lock for that stopped every OTHER namespace (their opens,
            # destroys, evictions) for as long. A second opener of the same
            # namespace waits here and then finds it in the table.
            with self._ns_open_lock(ns):
                with self._lock:
                    nstore = self._namespaces.get(ns)
                if nstore is None and stale is not None:
                    # the store just dropped lost its lease: another node
                    # took the namespace over, and this node's copy of it
                    # is stale - whether or not the reopen below wins
                    self._drop_if_superseded(ns, "lease_lost")
                if nstore is None:
                    nstore = NamespaceStore(
                        ns, self.store, self.cache_dir, self.envelope, self.wal_rotate_bytes,
                        self.wal_rotate_frames, lexical=self.lexical,
                        vector_index=self.vector_index,
                    )
                    opened = True
                    with self._lock:
                        closed = self._closed   # (closed while it opened)
                        if not closed:
                            self._namespaces[ns] = nstore
                            evicted = self._evict_locked()
                    if closed:
                        nstore.close()
                        self._refuse_if_closed()
        notes: list[tuple[str, dict]] = []
        for name, victim, ent in evicted:  # outside the engine lock (see _evict_locked)
            notes += self._close_claimed(name, victim, ent, held=True)
        with self._lock:
            collected = nstore.take_collected()
            if nstore._audit_sink is None:
                nstore._audit_sink = lambda action, target, detail, _ns=ns: self._audit(
                    _ns, action, target, detail)
        # outside the engine lock: the hook takes its own
        for name, ev in notes + [(ns, ev) for ev in collected]:
            self._audit(name, ev["action"], ev["target"], ev)
        if opened:
            # this node now writes the namespace: its replica of it (if any)
            # is redundant - and the leader serves every read better
            with self._lock:
                rep = self._replicas.pop(ns, None)
            if rep is not None:
                self._close_replica(rep)
        if opened and self.open_hook is not None:
            try:
                self.open_hook(ns, nstore)
            except Exception:  # noqa: BLE001 - scheduling maintenance never fails an open
                METRICS.inc("memd_open_hook_failures_total",
                            help="namespace-open hooks (due purges) that raised", ns=ns)
        return nstore

    def _drop_stale(self, ns: str, stale: NamespaceStore) -> None:
        """(taken out of the table) A store fenced after another writer
        reclaimed its lease: closed without persisting anything."""
        METRICS.inc("memd_ns_fenced_drops_total",
                    help="open namespaces dropped after losing their lease")
        self._closing(ns, lost=True)
        stale._seal_wal_writer_locked()   # (a local store holds the log open)
        stale._owner_lease = None       # not ours to release any more
        stale._release_ownership()      # the local flock, if any
        stale._close_index()

    def drop_lost(self, ns: str) -> bool:
        """Drop `ns`'s open store if it lost its lease - a pinned one too
        (namespace() keeps returning a pinned store, which the facade holds
        a reference to): the next namespace() opens it again, or finds it
        held. True if one was dropped."""
        ns = _validate_ns(ns)
        with self._lock:
            nstore = self._namespaces.get(ns)
            if nstore is None or not (nstore._lost or nstore.lease_lost()):
                return False
            del self._namespaces[ns]
            nstore._closed = True
            nstore._evicted = True
        self._drop_stale(ns, nstore)
        with self._ns_open_lock(ns):
            self._drop_if_superseded(ns, "lease_lost")
        return True

    def _audit(self, ns: str, action: str, target: str, detail: dict) -> None:
        try:
            if self.audit_hook is not None:
                self.audit_hook(ns, action, target, detail)
            else:
                from memd.storage.audit import AuditLog

                AuditLog(self.store, f"ns/{ns}/audit", self.envelope).append(
                    actor="maintenance", action=action, target=target, detail=detail)
        except Exception as ex:  # noqa: BLE001 - the deletion itself already happened
            METRICS.inc("memd_audit_flush_failures_total", ns=ns, detail=type(ex).__name__)

    def peek_namespace(self, ns: str) -> "NamespaceStore | None":
        """Existing open store, or None - NEVER materializes one.

        Derived-lane writers (background embedding) must use this instead of
        namespace(): a by-name lookup that re-creates a popped store can
        resurrect a namespace mid-destroy and replay its not-yet-deleted WAL
        into a ghost index. If the target is gone (destroyed OR LRU-evicted),
        the work is dropped - the vector lane heals via reembed(), records
        were shredded on purpose."""
        ns = _validate_ns(ns)
        if self.read_only:
            return self.peek_replica(ns)
        with self._lock:
            nstore = self._namespaces.get(ns)
            if nstore is not None:
                self._namespaces.move_to_end(ns)
            return nstore

    def open_namespaces(self) -> list[str]:
        """Namespaces open in this process right now (for a cluster node:
        the ones whose writer lease it holds; for a read-only engine: its
        replicas)."""
        refuse_after_fork(self._pid)
        with self._lock:
            return list(self._replicas if self.read_only else self._namespaces)

    def stop_waiting(self) -> None:
        """A close is coming: every open namespace's purge scrub stops
        waiting for readers of its index (NamespaceIndex.stop_waiting), so
        maintenance in flight can finish before the close."""
        with self._lock:
            stores = list(self._namespaces.values()) + list(self._replicas.values())
        for nstore in stores:
            nstore.index.stop_waiting()

    def maintenance_failing(self) -> dict[str, dict]:
        """Open namespaces whose automatic maintenance is failing -> its
        status (NamespaceStore.maintenance_status). Touches no LRU order."""
        with self._lock:
            stores = list(self._namespaces.items())
        out = {}
        for name, nstore in stores:
            st = nstore.maintenance_status()
            if st:
                out[name] = st
        return out

    def _sweep_loop(self) -> None:
        while not self._sweep_stop.is_set():
            try:
                self.sweep_stale_caches()
            except Exception as ex:  # noqa: BLE001 - the next sweep retries
                METRICS.inc("memd_index_cache_sweep_failures_total",
                            help="local cache sweeps that failed", detail=type(ex).__name__)
            if self._sweep_stop.wait(self.cache_sweep_s):
                return

    def sweep_stale_caches(self) -> list[str]:
        """Drop this node's local copy of every namespace it does not have
        open that another node has taken over since this node last served
        it. Returns the namespaces dropped.

        The copy - SQLite index, tantivy copy, ANN sidecar, all plaintext -
        stayed until this node opened the namespace again: a record another
        node hard-deleted, and purged, since stayed on this node's disk. A
        copy is superseded once the namespace's manifest names another
        tenure's lineage than the one the copy was brought up to date in (the
        test an open applies, _stale_cache), or the namespace is gone.
        Kept: a copy of the tenure that opened the namespace last - this
        node's, when nobody took it since, so its reopen stays warm - and
        that of a namespace still to be migrated (its old local index is
        evidence the migration reads) or of an older build's manifest (its
        open decides), and any copy another process has open (several
        processes sharing one cache directory serve from the same files).
        Each check holds that namespace's open lock - one an open or
        destroy holds is left to the next sweep - and costs one manifest
        read."""
        try:
            names = os.listdir(self.cache_dir)
        except FileNotFoundError:
            return []
        cached = set()
        for fn in names:
            for suffix in _CACHE_SUFFIXES:
                ns = fn[:-len(suffix)]
                if fn.endswith(suffix) and _NS_RE.fullmatch(ns):
                    cached.add(ns)
        dropped = []
        for ns in sorted(cached):
            if self._sweep_stop.is_set():
                break
            with self._lock:
                if ns in self._namespaces:
                    continue
                ent = self._claim_open_locked(ns)
            if ent is None:
                continue
            try:
                with self._lock:
                    if ns in self._namespaces:
                        continue
                if self._drop_if_superseded(ns):
                    dropped.append(ns)
            finally:
                self._release_claim(ns, ent)
        return dropped

    def _cache_superseded(self, ns: str) -> str | None:
        """Why this node's copy of `ns` (not open here) is stale for good -
        a metric label - or None to keep it (see sweep_stale_caches)."""
        path = os.path.join(self.cache_dir, f"{ns.replace('/', '__')}.sqlite")
        if not os.path.exists(path):
            # a tantivy or sidecar directory with no index beside it: an
            # index created from now on gets a new lineage, so nothing ever
            # reads them again
            return "orphaned"
        raw = self.store.get(f"ns/{ns}/manifest.json")
        if not raw:
            return "namespace_gone"
        m = Manifest.from_dict(json.loads(raw))
        if m.format < STORE_FORMAT or not m.lineage:
            return None
        stamped = _cache_lineages(path)
        if stamped is None or m.lineage in stamped:
            return None
        return "taken_over"

    def has_namespace(self, ns: str) -> bool:
        """True if `ns` is open here or has a manifest; never materializes it."""
        refuse_after_fork(self._pid)
        ns = _validate_ns(ns)
        with self._lock:
            if ns in self._namespaces:
                return True
        return self.store.exists(f"ns/{ns}/manifest.json")

    def list_namespaces(self) -> list[str]:
        out = []
        for k in self.store.list("ns/"):
            parts = k.split("/")
            if len(parts) >= 3 and parts[2] == "manifest.json":
                out.append(parts[1])
        return sorted(out)

    def destroy_namespace(self, ns: str) -> bool:
        """Crypto-shred: remove prefix + destroy per-namespace key + purge
        the local derived-index cache (a stale index must never resurrect
        shredded data). The namespace is marked closed FIRST so in-flight
        operations fail cleanly instead of hitting torn state."""
        refuse_after_fork(self._pid)
        ns = _validate_ns(ns)
        if self.read_only:
            raise ReadOnlyError(f"namespace {ns!r}: a read-only engine never destroys a namespace")
        self._refuse_if_closed()
        with self._ns_open_lock(ns):  # an open in flight completes first
            return self._destroy_namespace(ns)

    def _destroy_namespace(self, ns: str) -> bool:
        existed = False
        with self._lock:
            nstore = self._namespaces.pop(ns, None)
            if nstore is not None:
                # lifecycle flag blocks NEW operations, then the ns lock
                # serializes teardown against already-in-flight ones (an
                # export that started before destroy completes its read)
                nstore.mark_destroyed()
                with nstore._lock:
                    if self.store.exists(f"ns/{ns}/manifest.json"):
                        existed = True
                    # never persist state after shred (close() would
                    # otherwise rewrite a dirty manifest post-removal)
                    nstore._manifest_dirty = False
            # release handles BEFORE file removal so nothing re-writes them
            if nstore is not None:
                try:
                    nstore.close()
                except Exception:
                    pass
        n = self.store.remove_prefix(f"ns/{ns}")
        # purge the derived caches (rebuildable data tied to the shredded ns):
        # the index, the tantivy copy (the same text, tokenized) and the ANN
        # sidecar (its vectors) - whoever else has them open; their lock
        # file too, unless someone does (see _lock_cache)
        lock_path = _cache_lock_path(self.cache_dir, ns)
        lock = _lock_cache(lock_path, exclusive=True)
        try:
            _drop_cache_files(self.cache_dir, ns)
        finally:
            _unlock_cache(lock, lock_path)
        if self.envelope is not None:
            self.envelope.destroy(ns)
        return existed or n > 0

    def close(self) -> None:
        if self._pid != os.getpid():
            return   # a forked child: all of it is the parent's
        with self._lock:
            self._closed = True
        self._sweep_stop.set()
        if self._sweeper is not None and self._sweeper is not threading.current_thread():
            self._sweeper.join(timeout=10.0)
        self._close_replicas()
        # opens in flight finish (and land in the table) before it is closed
        with self._lock:
            opening = [ent[0] for ent in self._opening.values()]
        for lock in opening:
            with lock:
                pass
        # Claimed under the engine lock, closed OUTSIDE it: a clean
        # close lists and collects the namespace's objects, and that must
        # not hold every other namespace's open (see _evict_locked). Each
        # keeps its open lock until it is closed, so it is not reopened
        # meanwhile; one a destroy is claiming stays for the destroy.
        # It leaves the table only once closed: a close() that is interrupted
        # (Ctrl-C) can then be repeated, and finds what is still open.
        with self._lock:
            names = list(self._namespaces)
        notes: list[tuple[str, dict]] = []
        for name in names:
            with self._lock:
                nstore = self._namespaces.get(name)
                ent = self._claim_open_locked(name) if nstore is not None else None
            if ent is None:
                continue
            # (its close waits for an operation in flight on it)
            notes += self._close_claimed(name, nstore, ent, held=False)
            with self._lock:
                if self._namespaces.get(name) is nstore:
                    del self._namespaces[name]
        # ANN sidecars save in the background at close (evictions included):
        # let those saves land before the process may exit
        from memd.index import ann_usearch

        ann_usearch.settle_all()
        for name, d in notes:  # outside the engine lock, as at open
            self._audit(name, d["action"], d["target"], d)

    # ------------------------------------------------------------ read replicas

    @contextlib.contextmanager
    def _replica_open_lock(self, ns: str):
        with self._lock:
            ent = self._replica_opening.setdefault(ns, [threading.Lock(), 0])
            ent[1] += 1
        try:
            with ent[0]:
                yield
        finally:
            with self._lock:
                ent[1] -= 1
                if ent[1] == 0 and self._replica_opening.get(ns) is ent:
                    del self._replica_opening[ns]

    def _replica_dir(self) -> str:
        """This engine's replica cache directory, created (and dead engines'
        swept) on first use: `<cache_dir>/replicas/<pid>-<token>/`, held by
        an exclusive flock on `<...>.lock` for the engine's life."""
        with self._lock:
            if self._replica_path is not None:
                return self._replica_path
            root = os.path.join(self.cache_dir, "replicas")
            os.makedirs(root, exist_ok=True)
            for dead in _sweep_dead_replica_dirs(root):
                _log.info("deleted the replica caches %s left by an engine that is gone", dead)
            inc = f"{os.getpid()}-{secrets.token_hex(4)}"
            lock_path = os.path.join(root, inc + ".lock")
            fd = _lock_cache(lock_path, exclusive=True)
            path = os.path.join(root, inc)
            os.makedirs(path, exist_ok=True)
            self._replica_path, self._replica_lock_fd, self._replica_lock_path = path, fd, lock_path
            return path

    def _replica_backend(self) -> tuple:
        """(store, envelope) replicas open with: views of this engine's own
        with short timeouts and few attempts (replica_io) - a replica's
        refresh and bootstrap must not hang on a store or key provider that
        accepts connections and never answers. The writer's clients are
        left as they are (see S3ObjectStore.__init__)."""
        with self._lock:
            if self._replica_backend_ is None:
                view = getattr(self.store, "read_view", None)
                store = view(**self.replica_io) if callable(view) else self.store
                env = self.envelope
                if env is not None:
                    env = env.read_view(store, **self.replica_io)
                self._replica_backend_ = (store, env)
            return self._replica_backend_

    # a replica that failed to open is not opened again by an eventual read
    # for this long - doubling with each failure in a row, up to the second
    # value - and those reads fail over at once (see replica(backoff=True))
    REPLICA_OPEN_BACKOFF_S = (5.0, 60.0)
    REPLICA_FAILED_MAX = 4096

    def _replica_backoff(self, ns: str) -> None:
        """(Under self._lock.) ReplicaUnavailableError while `ns`'s last
        replica open failed less than its backoff ago."""
        from memd.storage.replica import ReplicaUnavailableError

        got = self._replica_failed.get(ns)
        if got is None:
            return
        retry_at, _backoff, ex = got
        left = retry_at - time.monotonic()
        if left > 0:
            METRICS.inc("memd_replica_open_backoffs_total",
                        help="eventual reads failed over at once: the replica failed to open recently")
            raise ReplicaUnavailableError(
                f"namespace {ns!r}: its replica failed to open ({type(ex).__name__}: {ex}); "
                f"not tried again for {left:.1f} s") from ex

    def _replica_open_failed(self, ns: str, ex: BaseException) -> None:
        lo, hi = self.REPLICA_OPEN_BACKOFF_S
        with self._lock:
            prev = self._replica_failed.pop(ns, None)
            backoff = lo if prev is None else min(hi, prev[1] * 2)
            self._replica_failed[ns] = (time.monotonic() + backoff, backoff, ex)
            while len(self._replica_failed) > self.REPLICA_FAILED_MAX:
                self._replica_failed.popitem(last=False)
        METRICS.inc("memd_replica_open_failures_total", help="read replicas that failed to open",
                    detail=type(ex).__name__)

    def replica(self, ns: str, *, backoff: bool = False):
        """The read replica of `ns` (memd.storage.replica.ReplicaStore),
        opened - bootstrapped from the bucket - if this engine has none.

        `backoff` (a read that can fail over to the writer): an open that
        failed is remembered per namespace, and for REPLICA_OPEN_BACKOFF_S
        (5 s, doubling to 60 s while it keeps failing) such reads get
        ReplicaUnavailableError at once instead of each paying for another
        open - with the key provider unreachable, that was 12-20 s apiece.
        Such a read also waits for an open at most replica_refresh_wait_s,
        as for a refresh, and the open goes on in the background (see
        _replica_within_wait): a key provider that hangs held the first
        read of every namespace for its timeouts - 10-11 s."""
        refuse_after_fork(self._pid)
        ns = _validate_ns(ns)
        with self._lock:
            rep = self._replicas.get(ns)
            if rep is not None and not rep._closed:
                self._replicas.move_to_end(ns)
                rep.touch()
                return rep
            if backoff:
                self._replica_backoff(ns)
        if backoff:
            return self._replica_within_wait(ns)
        return self._open_replica(ns, backoff=False)

    def _replica_within_wait(self, ns: str):
        """`ns`'s replica opened in the background and waited for at most
        replica_refresh_wait_s - never past that into an open already
        running, like a read waiting for a refresh (ReplicaStore.
        ensure_fresh). ReplicaUnavailableError when it fails or does not
        complete in time; then it goes on, and a later read finds the
        replica open - or its failure remembered for the backoff."""
        from memd.storage.replica import ReplicaUnavailableError

        with self._lock:
            job = self._replica_bg.get(ns)
            if job is None:
                job = self._replica_bg[ns] = _ReplicaOpen()
                threading.Thread(target=self._open_replica_job, args=(ns, job),
                                 name=f"memd-replica-open-{ns}", daemon=True).start()
        now = time.monotonic()
        wait = self.replica_refresh_wait_s
        if not job.done.wait(max(0.0, min(now + wait, job.started + wait) - now)):
            METRICS.inc("memd_replica_open_waits_total",
                        help="eventual reads that went to the writer: the replica was still opening")
            raise ReplicaUnavailableError(
                f"namespace {ns!r}: its replica is still opening "
                f"({int((time.monotonic() - job.started) * 1000)} ms so far)")
        ex = job.error
        if ex is not None:
            why = str(ex) if isinstance(ex, ReplicaUnavailableError) else (
                f"namespace {ns!r}: no replica ({type(ex).__name__}: {ex})")
            raise ReplicaUnavailableError(why) from ex
        return job.rep

    def _open_replica_job(self, ns: str, job: "_ReplicaOpen") -> None:
        try:
            job.rep = self._open_replica(ns, backoff=True)
        except BaseException as ex:  # noqa: BLE001 - handed to the reads waiting for it
            job.error = ex
        finally:
            with self._lock:
                if self._replica_bg.get(ns) is job:
                    del self._replica_bg[ns]
            job.done.set()

    def _open_replica(self, ns: str, *, backoff: bool):
        from memd.storage.replica import ReplicaStore

        with self._replica_open_lock(ns):
            with self._lock:
                rep = self._replicas.get(ns)
                if rep is not None and not rep._closed:
                    self._replicas.move_to_end(ns)
                    rep.touch()
                    return rep
                if self._replica_stop.is_set():
                    raise RuntimeError("the storage engine is closed")
                if backoff:
                    # (an open this read waited for may just have failed)
                    self._replica_backoff(ns)
            d = self._replica_dir()
            store, env = self._replica_backend()
            try:
                rep = ReplicaStore(ns, store, d, env, lexical=self.lexical,
                                   vector_index=self.vector_index, on_applied=self._replica_applied,
                                   refresh_wait_s=self.replica_refresh_wait_s)
            except BaseException as ex:
                with contextlib.suppress(Exception):
                    _drop_cache_files(d, ns)
                if isinstance(ex, Exception):
                    self._replica_open_failed(ns, ex)
                raise
            with self._lock:
                self._replica_failed.pop(ns, None)
            with self._lock:
                stopped = self._replica_stop.is_set()   # (closed while it opened)
                victims = []
                if not stopped:
                    self._replicas[ns] = rep
                while not stopped and len(self._replicas) > self.max_replicas:
                    name = next((n for n in self._replicas if n not in self._pinned and n != ns), None)
                    if name is None:
                        break
                    victims.append(self._replicas.pop(name))
            if stopped:
                self._close_replica(rep)
                raise RuntimeError("the storage engine is closed")
            for v in victims:
                METRICS.inc("memd_replica_evictions_total",
                            help="replicas closed (their caches deleted) by the LRU cap or idleness",
                            reason="lru")
                self._close_replica(v)
            METRICS.set_gauge("memd_replicas_open", float(len(self._replicas)),
                              help="read replicas open in this process")
            self._start_refresher()
        if self.replica_hook is not None:
            try:
                self.replica_hook(ns, rep, None)
            except Exception:  # noqa: BLE001 - a hook never fails an open
                METRICS.inc("memd_replica_hook_failures_total", ns=ns)
        return rep

    def peek_replica(self, ns: str):
        """The open replica of `ns`, or None - never opens one."""
        ns = _validate_ns(ns)
        with self._lock:
            rep = self._replicas.get(ns)
            return rep if rep is not None and not rep._closed else None

    def open_replicas(self) -> list[str]:
        with self._lock:
            return list(self._replicas)

    def holds(self, ns: str) -> bool:
        """`ns` is open here as its writer, with its lease (not fenced)."""
        refuse_after_fork(self._pid)
        with self._lock:
            nstore = self._namespaces.get(ns)
        return (nstore is not None and not nstore._closed and not nstore._lost
                and not nstore.lease_lost())

    def reader(self, ns: str, max_staleness_s: float | None = None, *, wrap_errors: bool = True):
        """Where an EVENTUALLY consistent read of `ns` is served -> (store,
        info): the namespace's writer store when it is open here (always the
        freshest), else this engine's replica of it, refreshed first if it
        is staler than `max_staleness_s` (default replica_max_staleness_s) -
        waiting at most replica_refresh_wait_s for that (ReplicaStore.
        ensure_fresh). info: {"served_by", "applied_seq", "age_ms"}. A
        replica that cannot serve it raises ReplicaUnavailableError
        (`wrap_errors`: whatever stopped it - key custody, a store error - is
        wrapped in one, so a router can send the read to the writer instead;
        and an open that failed is not retried by such reads for a backoff,
        see replica(backoff=True))."""
        from memd.storage.replica import ReplicaUnavailableError

        refuse_after_fork(self._pid)
        ns = _validate_ns(ns)
        if not self.read_only and self.holds(ns):
            nstore = self.peek_namespace(ns)
            if nstore is not None:
                return nstore, {"served_by": "leader", "applied_seq": nstore.manifest.seq, "age_ms": 0}
        bound = self.replica_max_staleness_s if max_staleness_s is None else max(0.0, max_staleness_s)
        try:
            # a read with a writer to fall back to does not retry an open that
            # just failed (an embedded read-only engine's reads have none:
            # each tries, and sees the error itself)
            rep = self.replica(ns, backoff=wrap_errors)
            rep.ensure_fresh(bound)
        except ReplicaUnavailableError:
            raise
        except Exception as ex:
            if not wrap_errors:
                raise
            raise ReplicaUnavailableError(
                f"namespace {ns!r}: no replica ({type(ex).__name__}: {ex})") from ex
        # (as of the freshness check: a read brings it up to the state it is
        # admitted to - ReplicaStore.reading, Memory._serving)
        return rep, rep.serving_info()

    def _replica_applied(self, ns: str, rep, records) -> None:
        hook = self.replica_hook
        if hook is not None:
            hook(ns, rep, records)

    def _close_replica(self, rep) -> None:
        try:
            rep.close()
        except Exception as ex:  # noqa: BLE001 - closing never fails the caller
            METRICS.inc("memd_replica_close_errors_total", help="errors closing a read replica")
            _log.warning("namespace %s: closing the replica failed (%s)", rep.namespace, ex)

    def _start_refresher(self) -> None:
        with self._lock:
            if self._refresher is not None or self.replica_refresh_s <= 0 or self._replica_stop.is_set():
                return
            self._refresher = threading.Thread(target=self._refresh_loop, name="memd-replica-refresh",
                                               daemon=True)
            self._refresher.start()

    def _refresh_loop(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=self.replica_refresh_workers,
                                  thread_name_prefix="memd-replica")
        try:
            while not self._replica_stop.is_set():
                t0 = time.monotonic()
                try:
                    self._refresh_round(pool)
                except Exception as ex:  # noqa: BLE001 - the next round retries
                    METRICS.inc("memd_replica_round_failures_total",
                                help="replica refresh rounds that raised", detail=type(ex).__name__)
                # every replica_refresh_s from round start to round start
                # (the staleness bound); a round that overran starts the next
                # one at once, but never busy-loops
                left = self.replica_refresh_s - (time.monotonic() - t0)
                if self._replica_stop.wait(max(left, 0.01)):
                    return
        finally:
            pool.shutdown(wait=True)

    def _refresh_round(self, pool) -> None:
        now = time.monotonic()
        idle = []
        with self._lock:
            reps = list(self._replicas.items())
            for name, rep in reps:
                if name not in self._pinned and now - rep.last_read > self.replica_idle_s:
                    if self._replicas.get(name) is rep:
                        del self._replicas[name]
                    idle.append(rep)
        for rep in idle:
            METRICS.inc("memd_replica_evictions_total", reason="idle")
            self._close_replica(rep)
        live = [rep for _name, rep in reps if rep not in idle]
        for fut in [pool.submit(self._refresh_replica, rep) for rep in live]:
            fut.result()

    def _refresh_replica(self, rep) -> None:
        if rep._closed:
            return
        try:
            rep.refresh()
        except Exception as ex:  # noqa: BLE001 - recorded on the replica; reads see its age
            if not rep._closed and (rep.failures in (1, 10, 100) or rep.failures % 1000 == 0):
                _log.warning("namespace %s: replica refresh failed (%d in a row): %s",
                             rep.namespace, rep.failures, ex)

    def _close_replicas(self) -> None:
        self._replica_stop.set()
        t = self._refresher
        if t is not None and t is not threading.current_thread():
            t.join(timeout=30.0)
        with self._lock:
            reps = list(self._replicas.values())
            self._replicas.clear()
            path, fd, lock_path = self._replica_path, self._replica_lock_fd, self._replica_lock_path
            self._replica_path = self._replica_lock_fd = self._replica_lock_path = None
        for rep in reps:
            self._close_replica(rep)
        if path is not None:
            shutil.rmtree(path, ignore_errors=True)
            _unlock_cache(fd, lock_path)

    def migration_report(self) -> dict:
        """What the format-1 upgrade did - or, for a namespace not migrated
        yet, would do - per namespace, as JSON-ready data (`memd migrate
        --report`): its store format, whether its migration is pending, the
        ids whose ledger delete was not applied because the evidence was
        ambiguous (kept live, with the reason), the deletes recovered from
        the ledger and applied, and the losses an older version left that
        cannot be recovered (batch/forget deletes logged as a count; records
        served that the old local index had no row for; ledger entries past
        a chain break). Read-only: a pending namespace is previewed from its
        durable data and this node's old local index, never migrated."""
        out: dict[str, dict] = {}
        for ns in self.list_namespaces():
            try:
                out[ns] = self._migration_entry(ns)
            except Exception as ex:  # noqa: BLE001 - report the others
                out[ns] = {"error": f"{type(ex).__name__}: {ex}"}
        return {"store_format": STORE_FORMAT, "namespaces": out}

    def _migration_entry(self, ns: str) -> dict:
        raw = self.store.get(f"ns/{ns}/manifest.json")
        fmt = Manifest.from_dict(json.loads(raw)).format if raw else STORE_FORMAT
        pending = fmt < STORE_FORMAT
        if pending:
            rep = _MigrationPreview(ns, self.store, self.envelope, self.cache_dir).preview()
        else:
            env = self.envelope
            if env is not None and env.enabled and not env.has_key(ns):
                env = None  # never mint a key to read a report
            rep = NamespaceStore.read_migration_report(self.store, ns, env)
        entry: dict = {"format": fmt, "pending_migration": pending, "preview": pending}
        rep = dict(rep or {})
        entry["ambiguous_deletes"] = rep.pop("ambiguous_deletes", [])
        entry["recovered_deletes"] = rep.pop("recovered_deletes", [])
        entry["legacy_losses"] = rep.pop("legacy_losses", {})
        entry["migration"] = rep or None  # None: created by this version (nothing migrated)
        return entry


_NS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_ns(ns: str) -> str:
    # fullmatch: with re.match, `$` also matches before a trailing newline,
    # so "alpha\n" passed and became a namespace (and a directory name)
    if not ns or not _NS_RE.fullmatch(ns):
        raise ValueError(f"invalid namespace {ns!r}: must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}")
    return ns

"""Append-only, hash-chained audit log per namespace.

Nearly free on immutable segments; exportable for SIEM. Each entry commits
to the previous entry's digest: tampering breaks the chain.

The chain is KEYED when the namespace is encrypted: each digest is an
HMAC-SHA256 under a key derived from the namespace's envelope data key, and
the entry says so (`"alg": "hmac-sha256"`). A plain SHA-256 chain proves
nothing against someone who can write the store - they re-chain a forged
entry, or put a plaintext ledger where the encrypted one was, and it
verifies - and older versions acted on ledger entries (the format-1
migration's recovered deletes). Without encryption there is no key to use,
so the chain stays unkeyed SHA-256: tamper-EVIDENT against damage and naive
edits only. Ledgers written before this (every entry without "alg") still
verify by the unkeyed rule; once a keyed entry is in the chain, an unkeyed
one after it is a break (a downgrade), and so is a plaintext ledger object
in an encrypted namespace, which no version ever wrote.
"""
from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import logging
import threading
from typing import Callable, Iterator, NamedTuple

from memd.core.schema import now_ms
from memd.metrics import METRICS
from memd.storage.crypto import _SEALED_MIN, find_frame
from memd.storage.objectstore import ObjectStore, PreconditionFailed, unwritten

_log = logging.getLogger(__name__)

_UNKNOWN = object()   # a sidecar version not read yet

CHAIN_KEYED = "hmac-sha256"
_CHAIN_LABEL = b"memd/audit-chain/v1"


def chain_key(envelope, ns: str) -> bytes | None:
    """The key `ns`'s ledger chains with: derived from its envelope data key,
    or None when encryption is off (plain SHA-256)."""
    if envelope is None or not getattr(envelope, "enabled", False):
        return None
    return hmac.new(envelope.data_key(ns), _CHAIN_LABEL, hashlib.sha256).digest()


# built once: json.dumps() with an option builds an encoder for every call
_SORTED = json.JSONEncoder(sort_keys=True)
_COMPACT = json.JSONEncoder(separators=(",", ":"))


def _body(e: dict) -> bytes:
    return _SORTED.encode({k: v for k, v in e.items() if k != "h"}).encode()


def _verified_prefix(entries: list[dict], start: str,
                     key: Callable[[], bytes | None], plain_at: int | None = None) -> int:
    """How many leading entries chain from `start`: each `prev` is its
    predecessor's digest and its own digest matches its body - HMAC for a
    keyed entry, SHA-256 for an unkeyed one before any keyed entry. Entries
    from `plain_at` on came from a plaintext object in an encrypted
    namespace and do not count."""
    prev, keyed, k = start, False, None
    end = len(entries) if plain_at is None else min(plain_at, len(entries))
    for n, e in enumerate(entries[:end]):
        if e.get("prev") != prev:
            return n
        alg = e.get("alg")
        if alg == CHAIN_KEYED:
            if k is None:
                k = key()
            if k is None or not hmac.compare_digest(
                    str(e.get("h")), hmac.new(k, _body(e), hashlib.sha256).hexdigest()):
                return n
            keyed = True
        elif alg is None and not keyed:
            if e.get("h") != hashlib.sha256(_body(e)).hexdigest():
                return n
        else:
            return n  # an unknown rule, or an unkeyed entry after a keyed one
        prev = e["h"]
    return end


class AuditLog:
    # Ledgers grow ~200 bytes per operation and nothing ever reclaimed them:
    # a namespace serving 1000 req/s accrued ~17GB/day. Sealed segments keep
    # the live object bounded; read()/verify() walk segments then the tail.
    ROTATE_BYTES = 64 * 1024 * 1024
    KEEP_SEGMENTS = 16
    # class-level defaults so read()/verify() work on a hand-built instance
    # (tests construct one via __new__ to feed the chain a forged ledger)
    _segments = 0
    _pruned = 0
    # Hash the RETAINED window chains back to. Retention is bounded, so the
    # oldest surviving entry's `prev` points at a segment that no longer
    # exists; verifying from 0*64 therefore failed forever once the ring
    # engaged (4000 appended -> 800 readable -> verify() False, permanently).
    # Tamper-evidence is a property of the window you still hold, not of
    # history you deliberately discarded.
    _chain_start = "0" * 64
    rotate_bytes = ROTATE_BYTES
    # where a torn tail (or what a failed append left) starts, until _repair
    # cuts it off
    _cut: int | None = None
    _cut_own = False    # it is what an append of this object left
    # the size up to which the live ledger is fsynced, stamped in each entry
    # ("synced"): proof that what is before it was durable (see _torn_at).
    # None on an object store, where an append is whole or absent
    _synced: int | None = None
    # the ledger is shorter than its sidecar proves that it was
    _short = False
    # (an object store) the parts below this bound are in a sealed segment, and
    # their delete failed, maybe half way: it is done before the next rotation
    _sealed: int | None = None
    # the entry of an append to an object store that failed, and maybe landed
    _unsure: bytes | None = None

    def __init__(self, store, key: str, envelope=None, rotate_bytes: int | None = None):
        self.store = store
        self.key = key
        self.envelope = envelope
        self.rotate_bytes = int(rotate_bytes if rotate_bytes is not None else self.ROTATE_BYTES)
        self._segments = 0
        self._pruned = 0
        self._chain_start = "0" * 64
        self._lock = threading.Lock()
        self._tail_hash = "0" * 64
        self._state_ver: "str | None | object" = _UNKNOWN   # the sidecar's, as last seen
        self._load_tail()

    # ---------------------------------------------------------------- framing

    def _state_key(self) -> str:
        return self.key + ".state"

    def _seg_key(self, n: int) -> str:
        return f"{self.key}.{n:05d}"

    def _first_prev(self, seg_key: str) -> str | None:
        """`prev` digest of the first entry in a sealed segment."""
        try:
            data = self._decode(self.store.get(seg_key) or b"")
            for line in data.decode(errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if isinstance(e, dict) and isinstance(e.get("prev"), str):
                    return e["prev"]
                return None
        except Exception:
            return None
        return None

    def _maybe_rotate(self, size: int | None = None) -> None:
        """Seal the live ledger into a numbered segment when it grows past
        `rotate_bytes`.

        Copy, then count the segment, then empty the live ledger: a crash or
        an error in between leaves entries in BOTH the segment and the live
        object, and read() de-duplicates on the entry hash, which a hash
        chain gives us for free. The count comes before the delete because a
        delete can remove some entries and then fail: a segment that is not
        counted is not read, and the next rotation overwrites it.
        """
        try:
            if self._sealed is not None:
                self.store.delete_log(self.key, self._sealed)
                self._sealed, size = None, None
                self._checkpoint()
            size = self._size() if size is None else size
            if size < self.rotate_bytes:
                return
            self.store.copy(self.key, self._seg_key(self._segments))
            self._segments += 1
            # (-1: no open may trust it. A prune is still to come, and this
            # one would match the emptied ledger with the anchor from before)
            prunes = self._segments > self.KEEP_SEGMENTS
            self._checkpoint(-1 if prunes else 0)
            if prunes:
                self._prune()
                self._checkpoint(0)
            # Empty the live ledger - on a leasing store only of what the copy
            # just sealed (log_bound: the parts this process saw), so a writer
            # paused here and resumed after another node took the namespace
            # over cannot wipe entries that node appended since
            bound_of = getattr(self.store, "log_bound", None)
            bound = bound_of(self.key) if callable(bound_of) else None
            if bound is None:
                self._empty(size)
            else:
                self._sealed = bound
                self.store.delete_log(self.key, bound)
                self._sealed = None
            self._note_synced(0)
            METRICS.inc("memd_audit_rotations_total", help="audit ledger segments sealed")
        except Exception:
            METRICS.inc("memd_audit_rotation_failures_total",
                        help="audit ledger rotations that failed (ledger keeps growing)")

    def _empty(self, size: int) -> None:
        """(rotation) Truncate the live ledger, `size` bytes that a segment holds."""
        try:
            self.store.truncate(self.key, 0)
        except Exception:
            left = self.store.size(self.key)
            if self._is_file() and left >= size:
                # Nothing is gone: the next rotation writes the same segment
                # again, with all of this in it. A new number each time would
                # push the older segments out of the ring.
                self._segments -= 1
                self._checkpoint(left)
            self._note_synced(left)
            raise

    def _prune(self) -> None:
        """Drop the segments that are past the retention bound, the oldest
        first. A prune that failed or was killed leaves one more for the next,
        so each does up to two. (Not all: in a ledger that an older version
        numbered from 0 again, the low numbers can be the newest entries.)"""
        for n in range(self._pruned, self._segments - self.KEEP_SEGMENTS)[:2]:
            # Re-anchor the chain BEFORE dropping the segment: the new oldest
            # surviving entry's `prev` is the digest of the last entry we are
            # about to discard, so it becomes the start of the verifiable window.
            anchor = self._first_prev(self._seg_key(n + 1))
            try:
                self.store.delete(self._seg_key(n))
            except Exception:
                try:   # (the answer can be lost, and the segment gone)
                    if self.store.exists(self._seg_key(n)):
                        return
                except Exception:
                    return
            self._pruned = n + 1
            if anchor:
                self._chain_start = anchor
            METRICS.inc("memd_audit_segments_pruned_total",
                        help="audit segments dropped past the retention bound")

    def _ns(self) -> str:
        return self.key.split("/")[1] if "/" in self.key else ""

    def _chain_key(self) -> bytes | None:
        """This ledger's HMAC key (None: unkeyed), derived once."""
        ck = getattr(self, "_ckey", False)
        if ck is False:
            ck = self._ckey = chain_key(self.envelope, self._ns())
        return ck

    def _seal(self, actor: str, action: str, target: str, detail: dict | None) -> bytes:
        """The next entry, chained to the tail and framed for the store;
        advances the tail. Caller holds the lock."""
        entry = {
            "ts": now_ms(),
            "actor": actor,
            "action": action,
            "target": target,
            "detail": detail or {},
            "prev": self._tail_hash,
        }
        if self._synced is not None:
            entry["synced"] = self._synced
        key = self._chain_key()
        if key is not None:
            entry["alg"] = CHAIN_KEYED
            entry["h"] = hmac.digest(key, _body(entry), "sha256").hex()
        else:
            entry["h"] = hashlib.sha256(_body(entry)).hexdigest()
        payload = _COMPACT.encode(entry).encode() + b"\n"
        if self.envelope is not None and self.envelope.enabled:
            enc = self.envelope.encrypt(self._ns(), payload)
            # frame the CIPHERTEXT length - read() walks [len][ciphertext]
            payload = len(enc).to_bytes(4, "big") + enc
        self._tail_hash = entry["h"]
        return payload

    def _decode(self, data: bytes) -> bytes:
        """Envelope-framed `[len][ciphertext]...` -> plaintext NDJSON."""
        return b"".join(text for text, _plain in self._pieces(data))

    def _pieces(self, data: bytes) -> Iterator[tuple[bytes, bool]]:
        """The ledger as (NDJSON, whether it was plaintext in an encrypted
        namespace). One object can hold both forms: encryption was turned on
        for a namespace that had a ledger. Each entry says itself what it is
        (no frame is so long that its length begins with a '{')."""
        if not (self.envelope is not None and self.envelope.enabled):
            if data:
                yield data, False
            return
        ns = self._ns()
        i = bad = line = 0

        def opens(blob: bytes) -> bytes | None:
            try:
                return self.envelope.decrypt(ns, blob)
            except Exception:  # noqa: BLE001 - no entry, whatever it raises
                return None
        while i < len(data):
            if data[i] == 0x7B:
                end = data.find(b"\n", i) + 1 or len(data)
                yield data[i:end], True
                i = end
                continue
            ln = int.from_bytes(data[i : i + 4], "big")
            chunk = data[i + 4 : i + 4 + ln]
            try:
                text = self.envelope.decrypt(ns, chunk)
            except Exception:
                # A frame cut short by a crash (the tail) is expected and skipped.
                # A COMPLETE frame that does not decrypt is tampering or junk -
                # skipping it silently let appended garbage leave verify() True
                # (the chain has no gap at the end), so count it.
                # Its length can be part of the damage: go on at the next
                # entry that reads, encrypted or plaintext.
                if line <= i:
                    line = data.find(b'{"ts":', i + 1)
                    line = len(data) if line < 0 else line
                try:
                    got = find_frame(data, i + 1, self.envelope, ns, opens, stop=line)
                except Exception:  # noqa: BLE001 - no key: no frame reads
                    got = None
                behind = got[0] if got else line
                if behind < len(data) or (len(chunk) == ln and i + 4 <= len(data)):
                    bad += 1
                i = behind
            else:
                yield text, False
                i += 4 + ln
        self._undecryptable_frames = getattr(self, "_undecryptable_frames", 0) + bad

    def _is_file(self) -> bool:
        """Whether the live ledger is a local file, which a power cut tears."""
        return getattr(type(self.store), "open_log", None) not in (None, ObjectStore.open_log)

    def _note_synced(self, size: int | None) -> None:
        self._synced = size if self._is_file() else None

    def _size(self) -> int:
        try:
            return int(self.store.size(self.key))
        except Exception:
            return 0

    def _checkpoint(self, size: int | None = None) -> None:
        """Persist the tail digest next to the ledger.

        Two defects motivate this sidecar, both fixed by it:
          1. O(1) open. __init__ used to `store.get(key)` the WHOLE ledger just
             to learn the last hash - 47.9MB / 143.7MB peak RSS at 200K
             entries, paid on every namespace open (cold-start SLO p90<=1.5s).
          2. Chain integrity across restarts. `_last_hash` parsed the object as
             NDJSON, but an ENCRYPTED ledger is `[len][ciphertext]` frames, so
             the parse always failed and the tail silently reset to 0*64. With
             encryption on (the default) every reopen forked the hash chain and
             verify() returned False forever after - a real tamper became
             indistinguishable from a routine restart.
        The checkpoint is written AFTER the data append: a crash in between
        leaves a stale `bytes` and the reader self-heals via the full-read path.
        """
        if self._sealed is not None:
            size = 0   # (nobody knows what is left of it: this proves nothing)
        try:
            data = json.dumps({"h": self._tail_hash,
                               "bytes": self._size() if size is None else size,
                               "segs": self._segments,
                               "pruned": self._pruned,
                               "chain_start": self._chain_start},
                              separators=(",", ":")).encode()
            cas = getattr(self.store, "put_if_match", None)
            if cas is None:
                put = getattr(self.store, "put_hint", None) or self.store.put
                put(self._state_key(), data)
            else:
                # Rewritten in place, so conditional: never on top of
                # a sidecar someone else wrote since we last read or wrote it.
                # A conflict is not necessarily a lost lease (two ledger
                # handles in one process, briefly), so it skips this write and
                # re-reads the version next time; a writer that DID lose the
                # namespace never gets here - its append above is fenced.
                if self._state_ver is _UNKNOWN:
                    got = self.store.get_versioned(self._state_key())
                    self._state_ver = got[1] if got else None
                try:
                    self._state_ver = cas(self._state_key(), data, self._state_ver,
                                          hint=True, fence=False)
                except PreconditionFailed:
                    self._state_ver = _UNKNOWN
                    METRICS.inc("memd_audit_checkpoint_conflicts_total",
                                help="audit checkpoints skipped: the sidecar changed under us")
        except Exception:
            # Best-effort by construction: the checkpoint is a read-side
            # optimization and the full-read path reproduces it exactly, so a
            # store that cannot put (or an I/O error) must degrade to the slow
            # open - never propagate into the caller's write.
            METRICS.inc("memd_audit_checkpoint_failures_total")

    def _load_tail(self) -> str:
        """Sets self._tail_hash; returns it. Self-heals the sidecar on the
        cold path so the expensive full read is paid at most once per ledger."""
        size = self._size()
        raw = None
        st: dict = {}
        durable, segs = 0, 0   # the sidecar: fsynced up to here, after so many rotations
        try:
            if hasattr(self.store, "get_versioned"):
                got = self.store.get_versioned(self._state_key())
                raw, self._state_ver = (got if got else (None, None))
            else:
                raw = self.store.get(self._state_key())
        except Exception:
            raw = None
        if raw:
            try:
                st = json.loads(raw.decode())
                self._segments = int(st.get("segs", 0) or 0)
                self._pruned = int(st.get("pruned", 0) or 0)
                self._chain_start = str(st.get("chain_start") or "0" * 64)
                segs = self._segments
                if (int(st.get("bytes", -1)) == size and isinstance(st.get("h"), str) and st["h"]
                        # (from before a rotation, and the new ledger has grown to the same size)
                        and not (self._is_file() and self.store.size(self._seg_key(segs)))):
                    self._tail_hash = str(st["h"])  # O(1): no ledger read at all
                    self._note_synced(size)
                    return self._tail_hash
                durable = max(0, int(st.get("bytes", 0) or 0))
            except Exception:
                pass
        # cold path: sidecar absent (first open / upgrade) or stale (crash
        # between append and checkpoint, or a power cut: it is never
        # fsynced). Decode properly so an encrypted ledger yields its real
        # tail instead of resetting the chain.
        self._count_segments()
        if segs != self._segments:
            durable = 0   # it speaks of a ledger that is sealed since
        data = self.store.get(self.key) or b""
        torn, last = self._torn_at(data, durable)
        if torn is not None:
            self._cut = torn
            data = data[:torn]
        # (_repair fsyncs up to the cut before anything is written behind it)
        self._note_synced(len(data) if torn is not None or self._sync(data) else durable)
        live = b"" if last else self._decode(data)
        self._tail_hash = (last or {}).get("h") or self._last_hash(live)
        if len(data) < durable and isinstance(st.get("h"), str) and st["h"] not in ("", self._tail_hash):
            # Entries that the sidecar speaks of are gone, and no crash does
            # that. The next entry chains to the last of them, so that
            # verify() shows the gap from then on, and the sidecar stays as
            # it is until then
            self._short = True
            self._tail_hash = st["h"]
            _log.warning("memd: the audit ledger %s has %d byte(s), and its sidecar says that %d were "
                         "written: entries are missing at its end", self.key, len(data), durable)
        elif self._segments and (self._tail_hash == "0" * 64 or not (durable or self._is_file())):
            # sealed just before: the chain goes on from the last segment.
            # Also if the delete of the parts that it holds stopped half way:
            # what it left can be the oldest entries
            seg = self._decode(self.store.get(self._seg_key(self._segments - 1)) or b"")
            if self._tail_hash == "0" * 64:
                self._tail_hash = self._last_hash(seg)
            elif set(live.splitlines()) <= set(seg.splitlines()):
                self._tail_hash = self._last_hash(seg)
                bound_of = getattr(self.store, "log_bound", None)
                self._sealed = bound_of(self.key) if callable(bound_of) else None
        if data and not self._short and self._cut is None and self._synced in (None, len(data)):
            self._checkpoint(size)  # heal: the next open is O(1)
        return self._tail_hash

    def _sync(self, data: bytes) -> bool:
        """(cold path) Make what this open read durable. It may be the last
        write of a killed process, which no fsync covered, and the sidecar
        and the next entry are about to say that one did."""
        if not data or not self._is_file():
            return True
        try:
            w = self.store.open_log(self.key)
            try:
                w.sync()
            finally:
                w.close()
            return True
        except Exception:  # noqa: BLE001 - then nothing says so
            return False

    def _count_segments(self) -> None:
        """(cold path) Sealed segments the sidecar does not know of. Without
        them the next rotation overwrote one, and its entries were gone."""
        try:
            # (the directory: an object store lists no part of a name)
            names = [k[len(self.key) + 1:] for k in self.store.list(self.key.rsplit("/", 1)[0] + "/")
                     if k.startswith(self.key + ".")]
        except Exception:  # noqa: BLE001 - as many as the sidecar says
            return
        found = sorted(int(n) for n in names if len(n) >= 5 and n.isdigit())
        if not found:
            return
        self._segments = max(self._segments, found[-1] + 1)
        # What retention dropped follows from the count alone: all but the
        # last KEEP_SEGMENTS, and maybe some directly before them (a crash
        # came before their delete, or a power cut undid it; the next copy
        # into this directory makes it final). Any other gap is a segment
        # that somebody took: the anchor stays, and verify() is False.
        first = self._segments - self.KEEP_SEGMENTS
        if first <= self._pruned:
            return
        overdue = [n for n in found if self._pruned <= n < first]
        if overdue and overdue != list(range(overdue[0], first)):
            # Nothing that retention leaves: a version before 0.6.0 that lost
            # its sidecar began again at segment 0, so the low numbers can be
            # the newest entries. All are read, and verify() is False.
            _log.warning("memd: the sealed segments of the audit ledger %s are not one sequence (%d to %d, "
                         "with a gap): all of them are read, and the chain does not verify",
                         self.key, found[0], found[-1])
            return
        first = overdue[0] if overdue else first
        anchor = self._first_prev(self._seg_key(first)) if first > self._pruned else None
        if anchor:
            self._pruned, self._chain_start = first, anchor

    def _torn_at(self, data: bytes, durable: int) -> tuple[int | None, dict | None]:
        """Where a write that a crash or a power cut tore starts at the end
        of the ledger (a local file); None if none did. An entry appended
        behind it did not read, and the chain never verified again.

        Only what no fsync covered may go: an entry cut short, or one with a
        hole (see objectstore.unwritten) that does not read, at or past the
        `durable` bytes, and with no entry behind it that says otherwise - by
        the size that was fsynced when it was sealed ("synced"), or by having
        none (an older version's). Entries of the same flush say nothing:
        one fsync covers them all. Anything else that does not read stays,
        and verify() reports it.

        Also the last entry before that, if this read it (the caller then
        need not decrypt the ledger again)."""
        if not data or not self._is_file():
            return None, None   # an append to an object store is whole or absent
        sealed = self.envelope is not None and self.envelope.enabled
        ns = self._ns()
        if sealed:
            try:
                if not self.envelope.has_key(ns):
                    return None, None
                self.envelope.data_key(ns)
            except Exception:  # noqa: BLE001 - without the key nothing reads, and that proves nothing
                return None, None
        n, i = len(data), 0

        def entry(text: bytes) -> dict | None:
            try:
                e = json.loads(text)
            except ValueError:
                return None
            return e if isinstance(e, dict) and "prev" in e else None

        def reads(blob: bytes) -> dict | None:
            try:
                return entry(self.envelope.decrypt(ns, blob))
            except Exception:  # noqa: BLE001 - no entry, whatever it raises
                return None

        def frames(at: int):
            """The encrypted entries from `at` on, at any offset."""
            while sealed and (got := find_frame(data, at, self.envelope, ns, reads)) is not None:
                yield got
                at = got[1]

        def lines(at: int):
            """The plaintext entries from `at` on, at any offset."""
            while (at := data.find(b'{"ts":', at)) >= 0:
                stop = data.find(b"\n", at) + 1 or n
                e = entry(data[at:stop])
                if e is not None:
                    yield at, stop, e
                at = stop if e is not None else at + 1

        # One ledger can hold both: plaintext lines, then the frames that were
        # written after encryption was turned on. Each says itself what it is.
        proven = False   # (the key: a frame decrypted)
        last: dict | None = None
        while i < n:
            size = int.from_bytes(data[i : i + 4], "big")
            end = i + 4 + size
            if data[i] == 0x7B or not sealed:
                if data[i] != 0x7B and _SEALED_MIN <= size <= n - i - 4 and not unwritten(data, i, end, 4):
                    return None, None   # a ciphertext, and encryption is off
                end = data.find(b"\n", i) + 1
                if not end or b"\0" in data[i:end]:
                    break
                i, last = end, None
                continue
            if end <= n and (got := reads(data[i + 4 : end])) is not None:
                proven, i, last = True, end, got
                continue
            # (while no key is proven, a healthy entry can look like a hole:
            # its last byte alone in a sector, and zero)
            if end > n or unwritten(data, i, end if size else min(n, ((i + 3) // 512 + 1) * 512),
                                    1 if proven else 4):
                break
            # damage, or an entry that an older version cut short and wrote
            # behind: its length then ends inside a healthy entry
            behind = [got[0] for got in (next(frames(i + 1), None), next(lines(i + 1), None)) if got]
            if not behind:
                return None, None
            i = min(behind)
        else:
            return None, last
        if i < durable:
            return None, None
        for _start, _end, later in itertools.chain(frames(i + 1), lines(i + 1)):
            if not (isinstance(later.get("synced"), int) and later["synced"] <= i):
                return None, None
        return i, last

    def _repair(self) -> None:
        """(before this ledger writes - so by the namespace's writer) Cut a
        torn tail off (see _torn_at), or what a failed append left (_write)."""
        if self._cut is not None:
            if self.store.size(self.key) > self._cut:
                self.store.truncate(self.key, self._cut)
                if not self._cut_own:   # (that failure is reported already, maybe for every operation)
                    _log.warning("memd: cut the entries of an interrupted write off the end of the audit "
                                 "ledger %s", self.key)
            self._cut, self._cut_own = None, False

    def _write(self, blob: bytes, last: bool = True) -> None:
        """Append sealed entries. If this raises, none of them counts as
        written, and the same bytes can be written again: what a local file
        kept of them is cut off first. An object store has them whole or not
        at all, and does not always know which; read() leaves out an entry
        that is there twice. Not the `last`: more sealed entries wait. Then
        the sidecar would name a tail that is not there yet, and a rotation
        would part them from the file that they say is durable ("synced")."""
        self._repair()
        start = self.store.size(self.key) if self._is_file() else None
        try:
            size = self.store.append(self.key, blob)
        except BaseException:
            self._cut, self._cut_own = start, start is not None
            raise
        # append() returns the new size, so neither the checkpoint nor the
        # rotate check needs to re-measure it: two extra round trips per
        # flush on a remote store, for a number we were already handed.
        self._note_synced(size)
        if last:
            self._checkpoint(size)
            self._maybe_rotate(size)

    @staticmethod
    def _last_hash(data: bytes) -> str:
        if not data:
            return "0" * 64
        last_line = data.rstrip(b"\n").rsplit(b"\n", 1)[-1]
        try:
            return json.loads(last_line)["h"]
        except Exception:
            return "0" * 64

    def append(self, actor: str, action: str, target: str, detail: dict | None = None) -> None:
        """If this raises, a local ledger does not have the entry. On an
        object store it may be there all the same (a timeout after the PUT),
        and a PUT can even land later. So the next append writes it again
        first, and the chain is whole in every case."""
        with self._lock:
            if self._unsure is not None:
                self._write(self._unsure)
                self._unsure = None
            tail = self._tail_hash
            blob = self._seal(actor, action, target, detail)
            try:
                self._write(blob)
            except BaseException:
                if self._is_file():
                    self._tail_hash = tail   # the next entry chains to what is there
                else:
                    self._unsure = blob
                raise

    def read(self) -> list[dict]:
        return self._read_tagged()[0]

    def _read_tagged(self) -> tuple[list[dict], int | None]:
        """read() -> (entries, index of the first entry read from a plaintext
        object while the namespace is encrypted, or None)."""
        out: list[dict] = []
        seen: set[str] = set()
        plain_at: int | None = None
        # (a pruned segment that a power cut brought back is not read)
        keys = [self._seg_key(n) for n in range(self._pruned, self._segments)] + [self.key]
        for k in keys:
            try:
                blob = self.store.get(k)
            except Exception:
                blob = None
            if not blob:
                continue
            for text, plain in self._pieces(blob):
                if plain and plain_at is None:
                    plain_at = len(out)
                for line in text.decode(errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not (isinstance(e, dict) and "action" in e):
                        continue
                    h = e.get("h")
                    if h in seen:
                        continue  # crash window between copy and truncate
                    if isinstance(h, str):
                        seen.add(h)
                    out.append(e)
        return out, plain_at

    def verify(self) -> bool:
        """Tamper-evidence over the RETAINED window.

        Retention is bounded (KEEP_SEGMENTS), so verification anchors at
        `_chain_start` - the digest the oldest surviving entry chains back to -
        rather than at zero. Anchoring at zero made verify() permanently False
        the moment the ring engaged, which reads as "tampered" when the truth
        is "we pruned on purpose". `_pruned` records that history was dropped
        so a reader can tell the two apart. Keyed entries verify by HMAC
        (see the module docstring).
        """
        self._undecryptable_frames = 0
        entries, plain_at = self._read_tagged()
        if self._short or getattr(self, "_undecryptable_frames", 0):
            return False
        return _verified_prefix(entries, self._chain_start, self._chain_key,
                                plain_at) == len(entries)


class BufferedAuditLog(AuditLog):
    """Audit writer that batches fsyncs: entries chain in memory and flush
    every `flush_every` entries, on rotate/close/compact, or on read.

    Trade-off (documented honestly for the embedded threat model): a hard
    crash can lose the last few audit ENTRIES while losing no memory data.
    Hosted compliance deployments flip this to synchronous via flush_every=1.

    A flush that fails keeps its entries, sealed as they are, and the next
    one writes them: a full disk for a moment costs no entry and no link of
    the chain. While the store stays broken, at most MAX_KEPT entries wait.
    Then the NEWEST are dropped (memd_audit_entries_dropped_total), before
    they are sealed: dropping one that is in the chain already would break it.
    Entries that still wait when the ledger is put away (its namespace closes,
    memd closes) are lost, and counted there too: see discard().
    """

    MAX_KEPT = 4096
    # Waiting entries go to the store in parts of this many (or flush_every):
    # a store that stays broken is not offered all of them at every attempt.
    # An attempt starts at the oldest that waits and never offers fewer than
    # the last one did, so a part that landed all the same is covered.
    WRITE_AT_ONCE = 128

    def __init__(self, store, key: str, envelope=None, flush_every: int = 32):
        super().__init__(store, key, envelope)
        self.flush_every = flush_every
        self._lock = threading.RLock()  # append() nests flush()
        self._buffer: list[bytes] = []
        self._since = 0      # entries since the last attempt to flush
        self._discarded = False

    def append(self, actor: str, action: str, target: str, detail: dict | None = None) -> None:
        with self._lock:
            if self._full() and self._since + 1 >= self.flush_every:
                self.flush()
            self._since += 1     # (after that flush: this entry is not in it)
            if self._full() or self._discarded:
                METRICS.inc("memd_audit_entries_dropped_total", ns=self._ns())
                return
            self._buffer.append(self._seal(actor, action, target, detail))
            if self._since >= self.flush_every:
                self.flush()

    def _full(self) -> bool:
        return len(self._buffer) >= max(self.MAX_KEPT, self.flush_every)

    def flush(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            self._since = 0
            part = max(self.WRITE_AT_ONCE, self.flush_every)
            try:
                while self._buffer:
                    self._write(b"".join(self._buffer[:part]), last=len(self._buffer) <= part)
                    del self._buffer[:part]
            except OSError:
                # availability over tail-durability in embedded mode
                # (documented trade-off): the caller's operation goes on
                METRICS.inc("memd_audit_flush_failures_total")

    def waiting(self) -> int:
        """How many entries are not in the store yet."""
        return len(self._buffer)

    def discard(self) -> None:
        """This object is put away, after its last flush(). What that could
        not write is lost, and counted. A caller that still has this object
        appends nothing more: its entry would chain to a lost one, or wait in
        a buffer that nobody flushes. It is counted as dropped."""
        with self._lock:
            self._discarded = True
            if not self._buffer:
                return
            METRICS.inc("memd_audit_entries_dropped_total", len(self._buffer), ns=self._ns())
            _log.warning("memd: %d audit entries of %s are lost: the store did not take them",
                         len(self._buffer), self.key)
            self._buffer.clear()

    def _read_tagged(self) -> tuple[list[dict], int | None]:
        # flush first so buffered entries are included in the parsed result
        # (the previous formulation computed `store.get(...) or b"" + pending`,
        # which bound the pending bytes to the wrong branch and never used them)
        self.flush()
        return super()._read_tagged()

    def verify(self) -> bool:
        self.flush()
        return super().verify()


class VerifiedLedger(NamedTuple):
    entries: list[dict]     # up to the last valid link of the chain
    ok: bool                # the whole ledger verified
    total: int              # entries read
    unverified: list[dict]  # the entries past the break


def read_verified(store, key: str, envelope=None) -> VerifiedLedger:
    """The ledger at `key`, split at the first break of its hash chain.

    Read-only, unlike AuditLog(): opening one heals the `.state` sidecar,
    which a reader that must not change what it reads (a migration before its
    commit) cannot afford. The window and its anchor come from the sidecar
    (segments, chain_start) exactly as AuditLog reads them, and an encrypted
    ledger is decoded with the namespace's envelope the same way. The chain
    breaks at the first entry whose `prev` is not its predecessor's digest
    or whose own digest does not match its body (HMAC for a keyed entry), at
    an unkeyed entry after a keyed one, and at a plaintext object in an
    encrypted namespace."""
    log = AuditLog.__new__(AuditLog)
    log.store, log.key, log.envelope = store, key, envelope
    log._segments, log._pruned, log._chain_start = 0, 0, "0" * 64
    try:
        raw = store.get(key + ".state")
        if raw:
            st = json.loads(raw.decode())
            log._segments = int(st.get("segs", 0) or 0)
            log._pruned = int(st.get("pruned", 0) or 0)
            log._chain_start = str(st.get("chain_start") or "0" * 64)
    except Exception:  # noqa: BLE001 - no usable sidecar: the live object alone, anchored at zero
        pass
    entries, plain_at = log._read_tagged()
    n = _verified_prefix(entries, log._chain_start, log._chain_key, plain_at)
    return VerifiedLedger(entries[:n], n == len(entries), len(entries), entries[n:])

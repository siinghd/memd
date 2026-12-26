"""Derived index for one namespace: indexes are rebuildable views.

Backing: SQLite (WAL mode) providing
  - BM25 via FTS5 (tantivy-class sparse retrieval without a second service)
  - flat exact vector scan via a cached numpy matrix (namespaces below
    ~20K vectors - the vast majority - get perfect recall here); larger ones
    are served by an optional usearch HNSW sidecar (memd[ann]; see
    memd.index.ann_usearch), a derived view of the vectors table attached by
    the namespace store
  - btree columns for time / entity / scope / validity filtering
  - optionally, a tantivy accelerator for the bm25 lane (memd[fast]; see
    memd.index.tantivy_lexical): a derived view of this index, attached by
    the namespace store; FTS5 stays the synchronous source of truth

Durability contract: the durable append (segments) is the source of truth;
this index is committed synchronously before write-ack to give immediate
read-your-writes, but a lost index commit is always recoverable by replaying
segments (synchronous=NORMAL is therefore correct, not a shortcut).
"""
from __future__ import annotations

import bisect
import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import numpy as np

from memd.core import textnorm
from memd.core.schema import MemoryRecord, Scope, Source, now_ms, ulid_new
from memd.metrics import METRICS

# entity segments are dot-parts of normalize_entity_key output: folded
# letters (with their combining marks) and digits, _ and - (all-ASCII text:
# [a-z0-9_-]+)
_SEG_CHARS = re.compile(rf"[^\w{textnorm.MARKS}-]")

_log = logging.getLogger(__name__)

# Minimum cosine for the vector lane to report a hit: kills zero-evidence
# matches that are harmless in ranked search but dangerous for unbounded
# sweeps (find_ids). Override with MEMD_MIN_COSINE if an embedding model
# needs a different operating point.
MIN_COSINE = float(os.environ.get("MEMD_MIN_COSINE", "0.02"))


def _hard_deleted_keep_max(default: int) -> int:
    """MEMD_HARD_DELETED_KEEP_MAX, else `default`. A value that is not a
    number is logged and not used."""
    raw = os.environ.get("MEMD_HARD_DELETED_KEEP_MAX")
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        _log.warning("MEMD_HARD_DELETED_KEEP_MAX=%r is not an integer: %d is used", raw, default)
        return default


# 3: records.folded and the fts column over it (folded terms and CJK
# bigrams, see _FTS_SCHEMA)
# 4: the folded terms changed: a word keeps its combining marks (v3 cut
# दिल्ली into द and ल), and the column holds each word that ASCII punctuation
# joins to a folded one; and entity_segments is written again from entities (a
# hard delete of an older version took rows that other records need)
SCHEMA_VERSION = 4

# Vectors are stored as float16. A 384-dim float32 vector costs 1536 bytes on
# disk (2053 B/record measured, including row + index overhead) and was the
# single largest contributor to write amplification - on a 90-byte record the
# vector ALONE was 22.8x the raw bytes against a <=3x SLO. Halving it is free
# in quality terms: these are L2-normalised vectors and cosine is computed in
# float32 after upcast, so the only loss is ~3 decimal digits of mantissa on
# values in [-1, 1].
VEC_DTYPE = np.float16


def _vec_blob(vec: "np.ndarray") -> bytes:
    v = np.asarray(vec, dtype=np.float32).ravel()
    nrm = float(np.linalg.norm(v))
    if nrm > 0:
        v = v / nrm
    return v.astype(VEC_DTYPE).tobytes()


def _vec_from_blob(blob: bytes, dim: int) -> "np.ndarray":
    """Decode one stored vector, tolerating pre-v2 float32 blobs."""
    dtype = VEC_DTYPE if dim and len(blob) == dim * 2 else np.float32
    return np.frombuffer(blob, dtype=dtype).astype(np.float32)


# The fts table and the triggers that keep it in sync with `records`.
#
# EXTERNAL-CONTENT fts5: the index reads content from `records` instead of
# storing its own copy. The previous plain fts5 kept a second full copy of
# every record's text - measured at 10.27MB beside records.content's 10.27MB
# on a 10K x 800B corpus, i.e. one third of all durable bytes spent
# duplicating content that already exists two feet away. Triggers keep it in
# sync, which also deletes the manual fts maintenance the write path carried.
#
# The `folded` column makes non-ASCII text findable. The `ascii` tokenizer
# keeps every non-ASCII character in a token and lowercases only ASCII, so it
# indexes an unspaced CJK run ("東京タワーに行きました。") as ONE token, which
# only that exact run finds, and keeps "Москва" or "Ｇｏｏｇｌｅ" as written,
# which no query term (always folded) matches. Python's sqlite3 cannot
# register an FTS5 tokenizer, so the write path computes the missing terms -
# NFKC-casefolded words and CJK bigrams (memd.core.textnorm.fts_folded) -
# into records.folded, NULL for a record that has none, so all-ASCII text
# pays no bytes. fts indexes that column beside content, both columns
# external, in one table: one bm25 over both, as tantivy scores its one
# field. bm25's document length is the sum of both columns, and its average
# is over all rows. Thus a store of all-ASCII text ranks exactly as before;
# in a store with folded rows the average length grows a little, so every
# score shifts a little, and a folded row is a little longer than before (a
# CJK run counts as its bigrams, as tantivy counts it, plus the run itself
# in the content column). It is a derived copy of the text that lives IN the
# record row, so everything that erases the row erases it: a hard delete or
# a compaction deletes the row (the trigger takes its terms out of fts), and
# a purge's scrub merges fts and vacuums the freed pages - the path content's
# terms already take. Index snapshots copy the whole file. The query side
# folds and segments the same way (_fts_escape).
_FTS_DDL = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
  content, folded, content='records', content_rowid='rowid',
  tokenize='porter ascii'
)""",
    """CREATE TRIGGER IF NOT EXISTS records_ai AFTER INSERT ON records BEGIN
  INSERT INTO fts(rowid, content, folded) VALUES (new.rowid, new.content, new.folded);
END""",
    """CREATE TRIGGER IF NOT EXISTS records_ad AFTER DELETE ON records BEGIN
  INSERT INTO fts(fts, rowid, content, folded) VALUES('delete', old.rowid, old.content, old.folded);
END""",
    """CREATE TRIGGER IF NOT EXISTS records_au AFTER UPDATE ON records BEGIN
  INSERT INTO fts(fts, rowid, content, folded) VALUES('delete', old.rowid, old.content, old.folded);
  INSERT INTO fts(rowid, content, folded) VALUES (new.rowid, new.content, new.folded);
END""",
)
_FTS_SCHEMA = "".join(f"{stmt};\n" for stmt in _FTS_DDL)
# rows that may need folded terms: a non-ASCII character makes the byte length
# differ from the character length, and so does a NUL (length() stops at the
# first one, as GLOB does - the first fill used GLOB and missed such rows)
_MAY_FOLD = "length(CAST(content AS BLOB)) != length(content)"


class ImageAborted(RuntimeError):
    """A pinned image was given up (or refused): a hard-delete purge is
    scrubbing the index, and an image older than that scrub may hold the
    erased text - it could not be published anyway."""


class ImagePin:
    """A read transaction on the index file as committed when it was pinned
    (NamespaceIndex.pin_image), copied with no lock held. While it is open
    the WAL cannot be checkpointed past it, so a purge's scrub aborts it:
    the copy stops at its next step (ImageAborted). The caller closes it."""

    STEP_PAGES = 1024  # pages copied per backup step: how soon an abort is noticed

    def __init__(self, index: "NamespaceIndex", con: sqlite3.Connection):
        self._index, self.con = index, con
        self.aborted = threading.Event()

    def backup(self, dst: sqlite3.Connection) -> None:
        """Copy the pinned image into `dst` (WAL snapshot isolation: exactly
        that image, whatever is written meanwhile)."""
        def step(_status, _remaining, _total):
            if self.aborted.is_set():
                raise ImageAborted("a purge is scrubbing the index")
        step(0, 0, 0)
        self.con.backup(dst, pages=self.STEP_PAGES, progress=step)

    def close(self) -> None:
        """End the read transaction (idempotent)."""
        try:
            self.con.close()
        finally:
            self._index._unpin(self)


@dataclass(frozen=True)
class IndexFilter:
    scope: Scope | None = None
    kinds: tuple[str, ...] | None = None
    as_of: int | None = None  # None => currently-valid view
    t_event_min: int | None = None
    t_event_max: int | None = None
    entity_keys: tuple[str, ...] | None = None
    sources: tuple[str, ...] | None = None
    include_invalid: bool = False
    include_quarantined: bool = False
    exclude_ids: frozenset[str] = field(default_factory=frozenset)
    now: int | None = None  # boundary for not-yet-valid records (defaults to query time)


@dataclass(frozen=True)
class Hit:
    record: MemoryRecord
    score: float  # lane-specific raw score (bm25 rank, cosine, recency...)
    lane: str  # "bm25" | "vector" | "time" | "entity" | "link"


class NamespaceIndex:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        # a new file holds only what is written from now on (see scrub())
        self.created = not os.path.exists(path)
        try:
            os.chmod(path, 0o600)  # records may be sensitive; local file only
        except OSError:
            pass
        self._lock = threading.RLock()
        # vector cache: main matrix + bounded overflow block. Per-query cost is
        # O(main) scan + O(overflow); overflow folds into main when it exceeds
        # OVERFLOW_MAX rows, so write bursts never trigger O(total) copies.
        # It holds exactly the live rows' vectors: every eligibility change
        # moves a row in (overflow) or out (a dead mark in main, removal from
        # overflow) - see _vec_note_locked. Dead rows fold out with the
        # overflow, or once they pass a bound of their own.
        self._main_mat: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._main_ids: list[str] = []
        self._main_pos: dict[str, int] = {}
        self._main_dead: np.ndarray = np.zeros(0, dtype=bool)
        self._n_dead = 0
        self._ovf_ids: list[str] = []
        self._ovf_vecs: list[np.ndarray] = []
        self._ovf_pos: dict[str, int] = {}
        self._vec_loaded = False
        self.OVERFLOW_MAX = 4096
        self.hard_deleted_keep_max = _hard_deleted_keep_max(self.HARD_DELETED_KEEP_MAX)
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        # Reads used to share the WRITER connection under one RLock, so a
        # namespace served exactly one query at a time. Measured on 8000
        # records: 26.3 q/s at 1 thread, 52.4 at 2, then DOWN to 49.3 at 4 and
        # 41.5 at 8, with p99 46.9ms -> 288.1ms. SQLite in WAL mode already
        # supports concurrent readers alongside one writer; the lock was the
        # only thing preventing it. Each reader thread gets its own connection.
        self._local = threading.local()
        self._reader_cons: list = []
        self._reader_lock = threading.Lock()
        # close() must not free a connection another thread is executing on -
        # that is a SEGFAULT, not an exception. Before reads moved off the
        # writer lock they were serialized against close() by that same lock;
        # now they need their own barrier. Readers are counted, close() drains
        # them. The counter is held only around the execute, never during it,
        # so concurrency is unaffected.
        self._readers_active = 0
        self._readers_gone = threading.Condition(self._reader_lock)
        # images pinned for a snapshot copy (pin_image), and purge scrubs in
        # progress: a scrub aborts the pins, and none is taken while it runs
        self._pins: set[ImagePin] = set()
        self._pins_cv = threading.Condition()
        self._scrubbing = 0
        # set once a close begins (or is announced: stop_waiting): a scrub
        # stops waiting for readers and leaves the rest to the next open
        self._closing = threading.Event()
        self._pending = False  # writes committed lazily, not yet visible cross-connection
        self._lazy_commits = 0
        self._commit_threshold = 64
        self._closed = False
        self._stats_cache: dict | None = None
        self._stats_at = 0.0
        # optional lexical accelerator (TantivyLexical); every mutation below
        # tells it which rows changed BEFORE the change becomes visible
        self.lexical = None
        # optional ANN sidecar (UsearchSidecar); every mutation that can
        # change the (rowid -> vector) set it mirrors bumps vec_wm in its
        # own transaction and queues the rows' new state (see _vec_note_locked)
        self.ann = None
        # set when a sidecar is configured (set_vector_limits): above
        # flat_max_vectors the exact scan's float32 matrix is never loaded
        self.flat_max_vectors: int | None = None
        self.exact_max_vectors = 2000
        self.vector_lane_skipped = 0
        self._vcount = (0, -1e18)  # (vectors, monotonic time counted)
        # Hard-deleted text must not survive in this file: zero every
        # freed cell and page, and keep the freelist vacuumable (auto_vacuum
        # only takes effect before the first table exists - see scrub()).
        self._con.execute("PRAGMA secure_delete=ON")
        # before the first statement that needs a lock: another process may be
        # migrating this file, and the 5 s default failed the open here on a
        # busy host. _migrate() sets the normal timeout at its end
        self._con.execute(f"PRAGMA busy_timeout={int(self.MIGRATE_BUSY_MS)}")
        self._con.execute("PRAGMA auto_vacuum=INCREMENTAL")
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        self._con.execute("PRAGMA temp_store=MEMORY")
        # what this open removed: [(record id, column)] (_drop_bad_times).
        # The store that opened the index reports it
        self.left_out: list[tuple[str, str]] = []
        # what a clean close of the tantivy index left here (see
        # tantivy_lexical, "open"). Taken away before any row can change: a
        # file that still has it is as that close left it
        self.lex_clean: str | None = None
        if self._con.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone():
            row = self._con.execute("SELECT v FROM meta WHERE k='lex_clean'").fetchone()
            if row is not None:
                self.lex_clean = str(row[0])
                self._con.execute("DELETE FROM meta WHERE k='lex_clean'")
                self._con.commit()
        self._migrate()
        # rowids are never reused (see _note_rowid_hwm): the highest rowid
        # ever handed out, and whether MAX(rowid) may have fallen below it
        row = self._con.execute("SELECT v FROM meta WHERE k='rowid_hwm'").fetchone()
        self._rowid_hwm = int(row[0]) if row else 0
        self._rowid_gap = self._rowid_hwm > 0
        # the vector watermark: bumped with every change the ANN sidecar must
        # mirror, committed with it; a sidecar file saved at another value (or
        # for another file: vec_uid) is not this index's and is rebuilt
        row = self._con.execute("SELECT v FROM meta WHERE k='vec_wm'").fetchone()
        self._vec_wm = int(row[0]) if row else 0
        row = self._con.execute("SELECT v FROM meta WHERE k='vec_uid'").fetchone()
        if row is None:
            import uuid

            self._con.execute("INSERT INTO meta(k,v) VALUES('vec_uid',?)", (uuid.uuid4().hex,))
            self._con.commit()
            row = self._con.execute("SELECT v FROM meta WHERE k='vec_uid'").fetchone()
        self.vec_uid = str(row[0])

    def _migrate(self) -> None:
        c = self._con
        # another process may be migrating this file: wait for it, not 5 s
        c.execute(f"PRAGMA busy_timeout={int(self.MIGRATE_BUSY_MS)}")
        try:
            self._migrate_locked()
        finally:
            c.execute("PRAGMA busy_timeout=5000")

    def _migrate_locked(self) -> None:
        c = self._con
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
            -- folded is derived: the folded terms and CJK bigrams of
            -- content, NULL when it has none (see _FTS_SCHEMA)
            CREATE TABLE IF NOT EXISTS records(
              id TEXT PRIMARY KEY,
              kind TEXT NOT NULL,
              content TEXT NOT NULL,
              scope_org TEXT, scope_agent TEXT, scope_user TEXT, scope_session TEXT,
              source INTEGER NOT NULL,
              actor_id TEXT, prov_session TEXT,
              lineage TEXT NOT NULL DEFAULT '[]',
              extractor TEXT,
              t_event INTEGER NOT NULL,
              t_ingested INTEGER NOT NULL,
              valid_from INTEGER,
              invalidated_at INTEGER,
              superseded_by TEXT,
              entity_keys TEXT NOT NULL DEFAULT '[]',
              embedding_version TEXT,
              meta TEXT NOT NULL DEFAULT '{}',
              quarantined INTEGER NOT NULL DEFAULT 0,
              deleted INTEGER NOT NULL DEFAULT 0,
              folded TEXT
            );
            CREATE INDEX IF NOT EXISTS ix_rec_kind ON records(kind);
            CREATE INDEX IF NOT EXISTS ix_rec_tevent ON records(t_event);
            CREATE INDEX IF NOT EXISTS ix_rec_scope ON records(scope_org, scope_user, scope_session);
            -- session-close sweeps filter on scope_session ALONE, which the
            -- composite above cannot serve (its leading columns are
            -- unconstrained), so every segment close scanned the whole
            -- namespace instead of one session's rows
            -- (t_event, then rowid: every index ends with it) orders a
            -- session's turns, so a turn's neighbours are an index seek, not
            -- a read of the whole session; it replaced (scope_session, kind)
            DROP INDEX IF EXISTS ix_rec_session;
            CREATE INDEX IF NOT EXISTS ix_rec_session_t ON records(scope_session, kind, t_event);
            CREATE INDEX IF NOT EXISTS ix_rec_valid ON records(invalidated_at, deleted);
            -- few records have one: next_valid_from() is a seek
            CREATE INDEX IF NOT EXISTS ix_rec_valid_from ON records(valid_from) WHERE valid_from IS NOT NULL;
            CREATE TABLE IF NOT EXISTS vectors(
              id TEXT PRIMARY KEY REFERENCES records(id) ON DELETE CASCADE,
              dim INTEGER NOT NULL,
              model TEXT NOT NULL,
              vec BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entities(
              entity_key TEXT NOT NULL,
              record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
              PRIMARY KEY(entity_key, record_id)
            );
            CREATE TABLE IF NOT EXISTS entity_segments(
              segment TEXT NOT NULL,
              entity_key TEXT NOT NULL,
              PRIMARY KEY(segment, entity_key)
            );
            CREATE TABLE IF NOT EXISTS links(
              src TEXT NOT NULL,
              dst TEXT NOT NULL,
              link_type TEXT NOT NULL,
              PRIMARY KEY(src, dst, link_type)
            );
            CREATE INDEX IF NOT EXISTS ix_links_dst ON links(dst);
            -- ids whose rows a hard delete removed (ids only, kept a day):
            -- a write retried with the same record ids after its record was
            -- hard-deleted is recognised, not written again (known_ids)
            CREATE TABLE IF NOT EXISTS hard_deleted(id TEXT PRIMARY KEY, at INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS ix_hard_deleted_at ON hard_deleted(at);
            """
            + _FTS_SCHEMA
        )
        v = c.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
        if v is None:
            # INSERT OR IGNORE: two processes may create the same new file
            c.execute("INSERT OR IGNORE INTO meta(k,v) VALUES('schema_version',?)", (str(SCHEMA_VERSION),))
            c.commit()
        elif int(v[0]) < SCHEMA_VERSION:
            self._rebuild_fts()
        elif self._older_build_wrote():
            # its hard delete drops entity_segments rows that other records need
            with self._write_lock():
                if self._older_build_wrote():
                    self._write_segments_again(c)
                    c.execute("INSERT OR REPLACE INTO meta(k,v) SELECT 'segments_lineage', v FROM meta "
                              "WHERE k='lineage'")
        self._fill_folded()

    def _older_build_wrote(self) -> bool:
        """Each open of a namespace stamps its lineage in the index, and this
        build stamps segments_lineage with it. An older build does not, so
        they differ once it opened the index, however it ended."""
        marks = dict(self._con.execute("SELECT k, v FROM meta WHERE k IN ('lineage', 'segments_lineage')"))
        return marks.get("lineage") != marks.get("segments_lineage")

    def _write_segments_again(self, c: sqlite3.Connection) -> None:
        keys = [k for (k,) in c.execute("SELECT DISTINCT entity_key FROM entities")]
        c.execute("DELETE FROM entity_segments")
        self._add_segments(c, keys)

    # how long an open waits for another process's migration or fill (ms)
    MIGRATE_BUSY_MS = 600_000

    @contextlib.contextmanager
    def _write_lock(self):
        """(in _migrate: under MIGRATE_BUSY_MS) BEGIN IMMEDIATE: one process
        at a time changes the schema or fills rows; another one that opens
        the same file waits, then sees the work done. Commits, or rolls back
        on error."""
        c = self._con
        if c.in_transaction:
            c.commit()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.rollback()
            raise
        c.commit()

    def _rebuild_fts(self) -> None:
        """v1 -> v2: the fts table changed shape (content-duplicating ->
        external-content); v2 -> v3: it gained the folded column; v3 -> v4:
        the terms in that column changed. It is derived data, so rebuild rather than migrate: drop it, fill
        records.folded, and repopulate fts from `records` in one statement.
        All in ONE write transaction, and the version is read again under
        the lock: three processes that opened one v2 file at once each ran
        the rebuild, statement by statement, and left fts malformed. A crash
        rolls the whole rebuild back; the next open runs it again."""
        with self._write_lock() as c:
            v = c.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
            if v is None or int(v[0]) >= SCHEMA_VERSION:
                return  # another process migrated while this one waited
            for stmt in ("DROP TRIGGER IF EXISTS records_ai", "DROP TRIGGER IF EXISTS records_ad",
                         "DROP TRIGGER IF EXISTS records_au", "DROP TABLE IF EXISTS fts"):
                c.execute(stmt)
            if "folded" not in {r[1] for r in c.execute("PRAGMA table_info(records)")}:
                c.execute("ALTER TABLE records ADD COLUMN folded TEXT")
            # (the triggers are dropped: fts is filled below)
            self._drop_bad_times(c)
            fill = [(textnorm.fts_folded(content), rowid) for rowid, content in c.execute(
                f"SELECT rowid, content FROM records WHERE {_MAY_FOLD}")]  # nosec B608
            c.executemany("UPDATE records SET folded=? WHERE rowid=?", fill)
            for stmt in _FTS_DDL:
                c.execute(stmt)
            c.execute("INSERT INTO fts(rowid, content, folded) SELECT rowid, content, folded FROM records")
            self._write_segments_again(c)
            if int(v[0]) < 2:
                # v1 -> v2 also halves stored vectors. Convert in place rather
                # than dropping them: a rebuild would be correct (they are
                # derived) but would cost a full re-embed, which for a BYO-key
                # deployment is real money.
                for _id, _dim, _blob in c.execute("SELECT id, dim, vec FROM vectors").fetchall():
                    if _dim and len(_blob) == int(_dim) * 4:
                        c.execute("UPDATE vectors SET vec=? WHERE id=?",
                                  (_vec_blob(np.frombuffer(_blob, dtype=np.float32)), _id))
            top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('folded_hwm',?)", (str(top),))
            c.execute("UPDATE meta SET v=? WHERE k='schema_version'", (str(SCHEMA_VERSION),))

    def _drop_bad_times(self, c: sqlite3.Connection, after: int = 0) -> None:
        """(in a write transaction of an open) Remove the rows above rowid
        `after` that hold something else than a time in a time column. v0.5.2
        checked no time: t_event="2024-01-01" went into the row as text, and
        every search that met it raised. The log keeps the record, as for one
        that a replay leaves out (NamespaceStore._skip_unindexable). A finite
        fraction becomes the integer that a replay makes of it."""
        times = ("t_event", "t_ingested", "valid_from", "invalidated_at")
        odd = " OR ".join(f"typeof({t}) NOT IN ('integer', 'null')" for t in times)
        rows = c.execute(f"SELECT rowid, id, {', '.join(times)} FROM records "  # nosec B608
                         f"WHERE rowid > ? AND ({odd})", (after,)).fetchall()
        if not rows:
            return
        top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0]
        for rowid, rid, *values in rows:
            bad = [t for t, v in zip(times, values)
                   if v is not None and not (isinstance(v, (int, float)) and -2.0 ** 63 <= v < 2.0 ** 63)]
            if bad:
                self._hard_delete_rows(c, rid)
                self.left_out.append((rid, bad[0]))
            else:
                sets = ", ".join(f"{t}=CAST({t} AS INTEGER)" for t in times)
                c.execute(f"UPDATE records SET {sets} WHERE rowid=?", (rowid,))  # nosec B608
        # as for any physical delete: a rowid is never used again, and an ANN
        # sidecar saved before this is not this index's any more
        for key, least in (("rowid_hwm", int(top)), ("vec_wm", 0)):
            row = c.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
            now = int(row[0]) if row else 0
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                      (key, str(max(now, least) if key == "rowid_hwm" else now + 1)))

    def _fill_folded(self) -> None:
        """Fill records.folded for rows above the folded_hwm mark that need
        it. This build writes the column with each row; an older build that
        opens a v3 file writes NULL. The mark is the highest rowid this
        build has checked (or written: close() moves it), so an open reads
        only the rows written since, and only those that may need folding.
        A row that an older build UPDATED in place, below the mark, keeps
        its old folded terms: NamespaceStore.rebuild_index() corrects it."""
        c = self._con
        row = c.execute("SELECT v FROM meta WHERE k='folded_hwm'").fetchone()
        hwm = int(row[0]) if row else 0
        top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
        if top <= hwm and row is not None:
            self._folded_hwm = hwm
            return
        with self._write_lock() as c:
            row = c.execute("SELECT v FROM meta WHERE k='folded_hwm'").fetchone()
            hwm = int(row[0]) if row else 0
            top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
            self._drop_bad_times(c, after=hwm)
            fill = []
            for rowid, content in c.execute(
                    f"SELECT rowid, content FROM records WHERE rowid > ? AND folded IS NULL "  # nosec B608
                    f"AND {_MAY_FOLD}", (hwm,)):
                folded = textnorm.fts_folded(content)
                if folded is not None:
                    fill.append((folded, rowid))
            # the trigger re-indexes each filled row in fts
            c.executemany("UPDATE records SET folded=? WHERE rowid=?", fill)
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('folded_hwm',?)", (str(max(top, hwm)),))
        self._folded_hwm = max(top, hwm)

    def attach_lexical(self, lexical) -> None:
        self.lexical = lexical

    def attach_ann(self, ann) -> None:
        self.ann = ann

    def new_vector_lineage(self) -> str:
        """Give this SQLite image a new vec_uid (after a snapshot install: the
        image's uid is the publisher's, and a sidecar file of another lineage
        at the same watermark must not match it). Returns the old one."""
        import uuid

        with self._lock:
            old = self.vec_uid
            self.vec_uid = uuid.uuid4().hex
            self._con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('vec_uid',?)", (self.vec_uid,))
            self._con.commit()
        return old

    def pin_image(self) -> ImagePin:
        """(write lock held, just committed) A read-only connection of its
        own, holding a read transaction on this file as committed now. A
        backup from it copies exactly that image - WAL snapshot isolation -
        while writes and searches go on, with no lock held; the caller
        closes it (that ends the transaction). A purge's scrub aborts it,
        and none is pinned while one runs (ImageAborted): see scrub()."""
        from urllib.parse import quote

        if self._scrubbing:
            raise ImageAborted("a purge is scrubbing the index")
        con = sqlite3.connect(f"file:{quote(os.path.abspath(self.path))}?mode=ro", uri=True,
                              isolation_level=None, check_same_thread=False)
        try:
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("BEGIN")
            con.execute("SELECT COUNT(*) FROM meta").fetchone()  # the snapshot is taken here
        except BaseException:
            con.close()
            raise
        pin = ImagePin(self, con)
        with self._pins_cv:
            self._pins.add(pin)
        return pin

    def _unpin(self, pin: ImagePin) -> None:
        with self._pins_cv:
            self._pins.discard(pin)
            self._pins_cv.notify_all()

    def _abort_pins(self) -> None:
        """(scrub) Tell every pinned image's copy to stop at its next step."""
        with self._pins_cv:
            for pin in self._pins:
                pin.aborted.set()

    def _wait_unpinned(self) -> bool:
        """(scrub, index lock NOT held: a copy never needs it to let go)
        Abort every pinned image and wait until each is closed. False when
        a close came first."""
        self._abort_pins()
        with self._pins_cv:
            while self._pins:
                if self.closing:
                    return False
                self._pins_cv.wait(0.1)
        return not self.closing

    @property
    def closing(self) -> bool:
        """A close began or is announced (stop_waiting)."""
        return self._closed or self._closing.is_set()

    def stop_waiting(self) -> None:
        """A close is coming: a scrub waiting for readers to let go of the
        WAL gives up now (unfinished - the next open scrubs again), and none
        starts waiting from here on."""
        self._closing.set()

    def set_vector_limits(self, flat_max: int, exact_max: int) -> None:
        """A sidecar is configured: while it is not serving, a namespace over
        `flat_max` vectors answers only what it can exactly without the
        float32 matrix (filters admitting <= `exact_max` rows, sweeps)."""
        self.flat_max_vectors = int(flat_max)
        self.exact_max_vectors = int(exact_max)

    def close(self) -> None:
        self._closing.set()   # a scrub waiting for readers lets go first
        lex, self.lexical = self.lexical, None
        if lex is not None:
            # its final batch reads this index, so it goes first
            try:
                lex.close()
            except Exception:
                pass
        ann, self.ann = self.ann, None
        if ann is not None:
            # it saves at a committed watermark, which it reads from here
            try:
                ann.close()
            except Exception:
                pass
        with self._lock:
            self.flush()
            self._note_folded_hwm()
            self._closed = True
            self._con.close()
        with self._reader_lock:
            # _closed is already True, so no NEW reader can start; wait for the
            # ones in flight before freeing their connections
            while self._readers_active:
                if not self._readers_gone.wait(timeout=5.0):
                    break  # never hang teardown on a wedged reader
            cons, self._reader_cons = self._reader_cons, []
        for c in cons:  # per-thread read connections hold their own fds
            try:
                c.close()
            except Exception:
                pass

    def _note_folded_hwm(self) -> None:
        """(index lock held) Every row up to MAX(rowid) was written by this
        build (folded with it) or checked at open: move the folded_hwm mark
        there, so the next open does not read them again."""
        try:
            top = self._con.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
            if top > getattr(self, "_folded_hwm", 0):
                self._con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('folded_hwm',?)", (str(top),))
                self._con.commit()
                self._folded_hwm = top
        except sqlite3.Error:
            pass  # a missed move costs the next open one read of these rows

    # ------------------------------------------------------------------ writes

    def upsert(self, rec: MemoryRecord, vector: np.ndarray | None = None, model: str = "", quarantined: bool = False) -> None:
        self.upsert_batch([(rec, vector, model)], {rec.id: quarantined})

    def upsert_batch(
        self,
        items: list[tuple[MemoryRecord, np.ndarray | None, str]],
        quarantined: dict[str, bool] | None = None,
    ) -> None:
        quarantined = quarantined or {}
        with self._lock:
            if self._closed:
                return
            c = self._con
            try:
                ann_on = self.ann is not None and self.ann.tracking()
                stored = self._existing_ids(c, [rec.id for rec, _, _ in items])
                existing = stored if self.lexical is not None or ann_on or self._vec_loaded else []
                has_row = set(stored)
                if self.lexical is not None:
                    # an upsert that overwrites an existing id (a native
                    # import keeps ids) changes a row the accelerator may
                    # already hold: its content, scope or flags must be
                    # re-indexed, not just rows above the watermark
                    self._lex_touch(existing)
                rowid = self._next_rowid_locked(c)
                for rec, vec, model in items:
                    p = rec.provenance
                    if rec.id in has_row:
                        self._drop_entity_rows(c, rec.id, keep=rec.entity_keys)
                    has_row.add(rec.id)   # an id can come twice in one batch
                    c.execute(
                        """INSERT INTO records(rowid,id,kind,content,scope_org,scope_agent,scope_user,scope_session,
                             source,actor_id,prov_session,lineage,extractor,t_event,t_ingested,valid_from,
                             invalidated_at,superseded_by,entity_keys,embedding_version,meta,quarantined,deleted,folded)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(id) DO UPDATE SET
                             kind=excluded.kind, content=excluded.content,
                             scope_org=excluded.scope_org, scope_agent=excluded.scope_agent,
                             scope_user=excluded.scope_user, scope_session=excluded.scope_session,
                             source=excluded.source, actor_id=excluded.actor_id, prov_session=excluded.prov_session,
                             lineage=excluded.lineage, extractor=excluded.extractor,
                             t_event=excluded.t_event, t_ingested=excluded.t_ingested,
                             valid_from=excluded.valid_from, invalidated_at=excluded.invalidated_at,
                             superseded_by=excluded.superseded_by, entity_keys=excluded.entity_keys,
                             embedding_version=excluded.embedding_version, meta=excluded.meta,
                             quarantined=excluded.quarantined, deleted=excluded.deleted, folded=excluded.folded""",
                        (
                            rowid, rec.id, rec.kind, rec.content,
                            rec.scope.org, rec.scope.agent, rec.scope.user, rec.scope.session,
                            int(p.source), p.actor_id, p.session_id,
                            json.dumps(p.lineage) if p.lineage else "[]",   # (mostly empty)
                            json.dumps(p.extractor.to_dict()) if p.extractor else None,
                            rec.time.t_event, rec.time.t_ingested, rec.time.valid_from,
                            rec.time.invalidated_at, rec.time.superseded_by,
                            json.dumps(rec.entity_keys) if rec.entity_keys else "[]", rec.embedding_version,
                            json.dumps(rec.meta) if rec.meta else "{}", int(quarantined.get(rec.id, False)), int(rec.deleted),
                            textnorm.fts_folded(rec.content),
                        ),
                    )
                    if rowid is not None:
                        rowid += 1  # (an overwrite leaves a gap: harmless)
                    if rec.entity_keys:
                        c.executemany(
                            "INSERT OR IGNORE INTO entities(entity_key, record_id) VALUES(?,?)",
                            [(k, rec.id) for k in rec.entity_keys],
                        )
                        self._add_segments(c, rec.entity_keys)
                    if rec.kind == "link":
                        lt = rec.meta.get("link_type", "refers_to")
                        dst = rec.meta.get("target")
                        if dst:
                            c.execute("INSERT OR REPLACE INTO links(src,dst,link_type) VALUES(?,?,?)", (rec.id, dst, lt))
                    if vec is not None:
                        c.execute(
                            "INSERT OR REPLACE INTO vectors(id,dim,model,vec) VALUES(?,?,?,?)",
                            (rec.id, int(vec.shape[0]), model, _vec_blob(vec)),
                        )
                # new rows land above the lexical watermark, where the FTS5
                # tail serves them until the accelerator indexes them
                if self.lexical is not None:
                    self.lexical.note_new(len(items))
                # a new row has no vector yet (the embed worker adds it); an
                # overwritten one may have changed its vector or liveness (a
                # re-add of a deleted id restores it)
                changed = set(existing) | {rec.id for rec, vec, _ in items if vec is not None}
                queued = False
                if changed:
                    self._bump_vec_wm_locked(c)
                    queued = self._vec_note_locked(c, sorted(changed))
                # no per-batch commit: lazy via _maybe_commit (replay-safe)
            except Exception:
                self.flush()  # don't leave a broken transaction open
                raise
            finally:
                pass  # vector cache updates flow through set_vector (incremental)
        self._stats_cache = None  # writes invalidate the stats cache
        self._maybe_commit()
        self._ann_apply(queued)

    def set_meta(self, k: str, v: str) -> None:
        with self._lock:
            self._con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (k, v))
            self._con.commit()

    def mark_applied(self, seq: int) -> None:
        """Stamp the watermark: every event up to `seq` is in this file (and
        durable in the log) - with the highest rowid so far, in the same
        transaction. A row above that mark is newer than the watermark - or
        an older build wrote it, which moves applied_seq alone (see
        rows_past_mark)."""
        with self._lock:
            top = self._con.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
            self._con.executemany("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", [
                ("applied_seq", str(int(seq))), ("applied_rowid", str(max(int(top), self._rowid_hwm)))])
            self._con.commit()

    def rows_past_mark(self) -> list[str]:
        """The ids of the rows above the rowid mark of mark_applied (none
        without a mark). That alone does not make a row unlogged: an older
        build does not move the mark, and its index rebuild puts every row
        above it."""
        with self._lock:
            return [r[0] for r in self._con.execute(
                "SELECT id FROM records WHERE rowid > (SELECT CAST(v AS INTEGER) FROM meta "
                "WHERE k='applied_rowid') ORDER BY rowid")]

    def drop_unlogged(self, ids: list[str]) -> None:
        """Remove the rows of writes that no log holds. They are not
        remembered as hard deleted (known_ids): the write that is retried
        must be written."""
        with self._lock:
            for rid in ids:
                self.hard_delete(rid)
            self._con.executemany("DELETE FROM hard_deleted WHERE id=?", [(rid,) for rid in ids])
            self._con.commit()

    def get_meta(self, k: str) -> str | None:
        with self._lock:
            row = self._con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
            return row[0] if row else None

    def _invalidate_stats(self) -> None:
        self._stats_cache = None

    def flush(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._con.in_transaction:
                self._con.commit()
                METRICS.inc("memd_index_commits_total", forced="true")
            self._lazy_commits = 0
            self._pending = False

    @contextlib.contextmanager
    def _read(self):
        """Borrow this thread's read connection for one statement.

        Raises RuntimeError once the index is closed, which is how every other
        lifecycle race in this engine already surfaces (the HTTP layer maps it
        to a clean 503/410 and the destroy-race tests whitelist it)."""
        with self._reader_lock:
            if self._closed:
                raise RuntimeError("index closed")
            self._readers_active += 1
        try:
            yield self._reader()
        finally:
            with self._reader_lock:
                self._readers_active -= 1
                if self._readers_active == 0:
                    self._readers_gone.notify_all()

    def _reader(self) -> sqlite3.Connection:
        """This thread's read connection.

        Read-your-writes is preserved explicitly: the writer commits lazily
        (up to _commit_threshold batches), and uncommitted rows are invisible
        to any OTHER connection - the old design relied on readers sharing the
        writer's connection, which is exactly what serialized them. So a read
        publishes pending work first. That costs one commit after a write
        burst, not one per read, and under WAL + synchronous=NORMAL a commit
        does not fsync.
        """
        if self._pending:
            self.flush()
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(self.path, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("PRAGMA secure_delete=ON")
            self._local.con = con
            with self._reader_lock:
                self._reader_cons.append(con)
        return con

    def _maybe_commit(self) -> None:
        """Lazy commit: readers share this connection (single-process embedded
        engine), so uncommitted rows are visible; a lost commit on crash is
        recoverable by replaying segments. Commit amortizes fsyncs."""
        self._lazy_commits += 1
        self._pending = True
        if self._lazy_commits >= self._commit_threshold:
            METRICS.inc("memd_index_commits_total", forced="false")
            self.flush()

    OVERFLOW_MAX = 4096

    def set_vector(self, record_id: str, vec: np.ndarray, model: str) -> None:
        self.set_vectors([record_id], [vec], model)

    def set_vectors(self, record_ids: list[str], vecs, model: str) -> None:
        """Store one batch of vectors (the embed worker's unit): one lock
        hold, one watermark bump, one ANN sidecar change."""
        if not record_ids:
            return
        items = [(rid, int(np.asarray(vec).size), _vec_blob(vec)) for rid, vec in zip(record_ids, vecs)]
        with self._lock:
            if self._closed:
                METRICS.inc("memd_index_write_after_close_total", ns=self._ns_hint)
                return
            c = self._con
            for record_id, dim, blob in items:
                c.execute(
                    "INSERT OR REPLACE INTO vectors(id,dim,model,vec) VALUES(?,?,?,?)",
                    (record_id, dim, model, blob),
                )
                c.execute("UPDATE records SET embedding_version=? WHERE id=?", (model, record_id))
            self._bump_vec_wm_locked(c)
            if self.ann is not None and not self.ann.tracking():
                self.ann.count_hint(len(items))
            # the flat matrix (when loaded) takes the stored copy - what a
            # reload would read - and only for live rows; a re-embedded row's
            # old vector leaves it
            self._vec_note_locked(c, [rid for rid, _, _ in items])
        self._invalidate_stats()
        self._maybe_commit()
        self._ann_apply()

    # ------------------------------------------------------------ ANN hooks

    def _bump_vec_wm_locked(self, c: sqlite3.Connection) -> None:
        """(write lock held, inside the change's transaction) Advance the
        vector watermark: committed with the change or lost with it."""
        self._vec_wm += 1
        c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('vec_wm',?)", (str(self._vec_wm),))

    def _vec_note_locked(self, c: sqlite3.Connection, ids: list[str],
                         removed_rowids: list[int] = (), removed_ids: list[str] = ()) -> bool:
        """(write lock held, after the change) Mirror these records' new state
        into both derived vector views - each live one's stored vector in, the
        rest out (and `removed_rowids` / `removed_ids`, rows a hard delete
        already took away): queued for the ANN sidecar, and applied at once
        to the flat scan's matrix when it is loaded. Every change that can
        make a row (in)eligible - quarantine and its expiry, unquarantine,
        supersede, delete, hard delete, a re-add restoring a deleted id, a
        new vector - comes through here; the matrix used to see only new
        vectors, so a row live again after it loaded stayed invisible to the
        flat lane and its sweeps, and dead rows crowded its windows.
        Read through the writer connection, so it sees the uncommitted change.
        True when something was queued: the caller applies it (_ann_apply)."""
        ann = self.ann
        ann_on = ann is not None and ann.tracking()
        flat_on = self._vec_loaded
        if not ann_on and not flat_on:
            return False
        removes: list[int] = [int(r) for r in removed_rowids]
        adds: list[tuple[int, bytes, int]] = []
        for rid in removed_ids:
            self._flat_drop_locked(rid)
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            seen: set[str] = set()
            for r in c.execute(
                    "SELECT r.rowid, r.deleted, r.quarantined, r.invalidated_at, r.superseded_by, "
                    "v.vec, v.dim, r.id FROM records r LEFT JOIN vectors v ON v.id = r.id "
                    f"WHERE r.id IN ({','.join('?' * len(chunk))})", chunk).fetchall():  # nosec B608
                seen.add(r[7])
                live = (not r[1] and not r[2] and r[3] is None and r[4] is None)
                if live and r[5] is not None:
                    if ann_on:
                        adds.append((int(r[0]), bytes(r[5]), int(r[6])))
                    self._flat_put_locked(r[7], bytes(r[5]), int(r[6]))
                else:
                    if ann_on:
                        removes.append(int(r[0]))
                    self._flat_drop_locked(r[7])
            for rid in chunk:
                if rid not in seen:  # no such row (any more)
                    self._flat_drop_locked(rid)
        if self._vec_loaded and self._n_dead >= max(self.OVERFLOW_MAX, len(self._main_ids) // 8):
            self._fold_overflow_locked()  # dead rows past their bound: compact
        if ann_on and (removes or adds):
            ann.note(self._vec_wm, removes, adds)
            return True
        return False

    def _flat_drop_locked(self, rid: str) -> None:
        """(write lock held) Take a record out of the flat matrix, if loaded:
        a dead mark in main (its score is masked), a removal from overflow."""
        if not self._vec_loaded:
            return
        p = self._main_pos.pop(rid, None)
        if p is not None:
            self._main_dead[p] = True
            self._n_dead += 1
        p = self._ovf_pos.pop(rid, None)
        if p is not None:
            last = len(self._ovf_ids) - 1
            if p != last:  # move the last entry into the hole: O(1)
                self._ovf_ids[p] = self._ovf_ids[last]
                self._ovf_vecs[p] = self._ovf_vecs[last]
                self._ovf_pos[self._ovf_ids[p]] = p
            self._ovf_ids.pop()
            self._ovf_vecs.pop()

    def _flat_put_locked(self, rid: str, blob: bytes, dim: int) -> None:
        """(write lock held) A live record's stored vector into the flat
        matrix, if loaded, replacing any earlier one: decoded and normalised
        as _load_vectors_locked does, so an incremental matrix scores exactly
        like a reloaded one. Overflow append is O(1); a fold every
        OVERFLOW_MAX of them keeps it amortized O(1) - never O(total) per write."""
        if not self._vec_loaded:
            return
        self._flat_drop_locked(rid)
        v = _vec_from_blob(blob, dim)
        mdim = self._main_mat.shape[1] if self._main_mat.size else (
            int(self._ovf_vecs[0].shape[0]) if self._ovf_vecs else int(v.shape[0]))
        if int(v.shape[0]) != mdim:
            self.invalidate_vec_cache()  # another model's dimension: reload lazily
            return
        n = float(np.linalg.norm(v))
        if n > 0:
            v = v / n
        self._ovf_pos[rid] = len(self._ovf_ids)
        self._ovf_ids.append(rid)
        self._ovf_vecs.append(v.astype(np.float32))
        if len(self._ovf_ids) >= self.OVERFLOW_MAX:
            self._fold_overflow_locked()

    def _rowids_of(self, c: sqlite3.Connection, ids: list[str]) -> list[int]:
        out: list[int] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            out += [int(r[0]) for r in c.execute(
                f"SELECT rowid FROM records WHERE id IN ({','.join('?' * len(chunk))})",  # nosec B608
                chunk).fetchall()]
        return out

    def _ann_apply(self, queued: bool = True) -> None:
        """(write lock released) Apply what this call queued (and whatever
        else is waiting). A call that queued nothing - a write of new rows,
        which have no vector yet - applies nothing: otherwise a request
        thread could end up doing the embed worker's HNSW inserts."""
        ann = self.ann
        if ann is not None and queued:
            ann.apply_pending()

    def _lex_touch(self, ids) -> None:
        if self.lexical is not None:
            self.lexical.touch(list(ids))

    @staticmethod
    def _existing_ids(c: sqlite3.Connection, ids: list[str]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            out += [r[0] for r in c.execute(
                f"SELECT id FROM records WHERE id IN ({','.join('?' * len(chunk))})",  # nosec B608
                chunk).fetchall()]
        return out

    def _note_rowid_hwm(self, c: sqlite3.Connection) -> None:
        """Rowids are never reused. Called BEFORE a physical delete, inside
        its transaction: remember the highest rowid ever handed out.

        SQLite gives a new row MAX(rowid)+1, so deleting the newest rows
        hands their rowids out again. The lexical accelerator indexes by
        rowid order (everything above its watermark is new), and a reused
        rowid lands below the watermark, where nothing rescans: the record
        was missing from the bm25 lane for good. The mark is written in the
        same transaction as the delete, so no crash can separate the two,
        and upsert_batch places new rows above it (AUTOINCREMENT semantics
        without rebuilding the table)."""
        top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0]
        if top is not None and int(top) > self._rowid_hwm:
            self._rowid_hwm = int(top)
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('rowid_hwm',?)", (str(self._rowid_hwm),))
        self._rowid_gap = self._rowid_hwm > 0

    def _next_rowid_locked(self, c: sqlite3.Connection) -> int | None:
        """The rowid for the next inserted row, or None to let SQLite pick
        (its MAX(rowid)+1 is then already above every rowid ever used)."""
        if not self._rowid_gap:
            return None
        top = c.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0
        if int(top) >= self._rowid_hwm:
            self._rowid_gap = False
            return None
        return self._rowid_hwm + 1

    def mark_superseded(self, old_id: str, new_id: str, at_ms: int) -> None:
        with self._lock:
            self._lex_touch([old_id])
            self._con.execute(
                "UPDATE records SET invalidated_at=?, superseded_by=? WHERE id=?",
                (at_ms, new_id, old_id),
            )
            self._bump_vec_wm_locked(self._con)
            queued = self._vec_note_locked(self._con, [old_id])
            self._con.commit()
            self._invalidate_stats()
        self._ann_apply(queued)

    def mark_quarantined(self, record_id: str, flag: bool) -> None:
        with self._lock:
            self._lex_touch([record_id])
            if flag:
                self._con.execute(
                    "UPDATE records SET quarantined=1 WHERE id=?", (record_id,))
            else:
                # clearing MUST scrub the stored meta too: Python-side filter
                # paths (_passes_filter) read meta['quarantined'], and a stale
                # flag there hid decayed records forever even after the
                # column was folded back to 0
                self._con.execute(
                    "UPDATE records SET quarantined=0, "
                    "meta=json_remove(meta, '$.quarantined', '$.quarantine_expires') "
                    "WHERE id=?",
                    (record_id,),
                )
            # an unquarantined record's vector goes back into the sidecar and
            # the flat matrix (this is also the rotate/compaction-time expiry)
            self._bump_vec_wm_locked(self._con)
            queued = self._vec_note_locked(self._con, [record_id])
            self._con.commit()
            self._invalidate_stats()
        self._ann_apply(queued)

    def tombstone(self, record_id: str, at_ms: int) -> bool:
        with self._lock:
            self._lex_touch([record_id])
            cur = self._con.execute(
                "UPDATE records SET deleted=1, invalidated_at=COALESCE(invalidated_at,?) WHERE id=?",
                (at_ms, record_id),
            )
            self._bump_vec_wm_locked(self._con)
            queued = self._vec_note_locked(self._con, [record_id])
            self._con.commit()
            self._invalidate_stats()
        self._ann_apply(queued)
        return cur.rowcount > 0

    # the scrub's WAL truncation, one attempt at a time: each holds the index
    # lock for at most this busy timeout (ms); between attempts the lock is
    # released for a pause that doubles up to the cap (s)
    SCRUB_ATTEMPT_BUSY_MS = 50
    SCRUB_RETRY_S = 0.05
    SCRUB_RETRY_MAX_S = 1.0
    SCRUB_WARN_EVERY_S = 60.0

    def scrub(self) -> bool:
        """Remove what deleted rows left behind in the FILE.

        Deleting a row is not erasing its text: FTS5 keeps a deleted row's
        terms in its older segments until they merge, pages freed before
        secure_delete was on keep their bytes, and the WAL keeps earlier page
        images. Run when a hard-delete purge happened: merge the FTS index
        into one segment, vacuum every free page out of the file (one full
        VACUUM for a file created before auto_vacuum was set), truncate the
        WAL, and rebuild the tantivy copy from the rows that remain.

        The WAL is truncated only once no reader holds a snapshot older than
        the scrub. A snapshot publish's pinned image (pin_image) is one for
        as long as its copy runs - longer than the busy timeout on a big
        index - and that image predates the purge, so it could never be
        published: the scrub aborts it (no image is pinned until the scrub
        is done), waits for the copy to let go WITHOUT the index lock (a
        search or a write never waits for the copy), and checkpoints again
        until the WAL is truncated. It used to give up after the busy
        timeout, leaving the erased bytes in the file until the next open.

        A reader memd does not control - another process's connection
        holding an old snapshot - can hold on indefinitely; the scrub never
        gives up on it (D10) and warns every SCRUB_WARN_EVERY_S. Each attempt
        used to wait out the full 5 s busy timeout holding the index lock,
        so every search and index write behind it waited too: now an attempt
        waits SCRUB_ATTEMPT_BUSY_MS, and the lock is released between
        attempts. False when a close came first (it interrupts the wait):
        the next open scrubs."""
        with self._lock:
            if self.closing:
                return False
            self._scrubbing += 1
        done = False
        try:
            self._abort_pins()  # their copies stop while the file is vacuumed
            with self._lock:
                if self.closing:
                    return False
                self.flush()
                c = self._con
                c.execute("INSERT INTO fts(fts) VALUES('optimize')")
                c.commit()
                if int(c.execute("PRAGMA auto_vacuum").fetchone()[0]) != 2:
                    c.execute("PRAGMA auto_vacuum=INCREMENTAL")
                    c.execute("VACUUM")
                    # it may renumber the rowids these marks compare with;
                    # without its mark a closed session's taint applies again
                    c.execute("DELETE FROM meta WHERE k LIKE 'session_closed:%' OR k='applied_rowid'")
                    c.commit()
                else:
                    c.execute("PRAGMA incremental_vacuum").fetchall()
                self._invalidate_stats()
            t0 = warned = time.monotonic()
            pause = self.SCRUB_RETRY_S
            while True:
                if not self._wait_unpinned():
                    return False
                with self._lock:
                    if self.closing:
                        return False
                    self.flush()  # a write since the vacuum may have left its transaction open
                    done = self._truncate_wal()
                if done:
                    break
                # another reader (a search, a streamed scan, another
                # process) still holds an older snapshot
                now = time.monotonic()
                if now - warned >= self.SCRUB_WARN_EVERY_S:
                    warned = now
                    _log.warning("memd: scrubbing %s of purged content: a reader has kept its WAL "
                                 "from being truncated for %d s; still retrying", self.path, int(now - t0))
                if self._closing.wait(pause):
                    return False
                pause = min(pause * 2, self.SCRUB_RETRY_MAX_S)
        finally:
            with self._lock:
                self._scrubbing -= 1
            METRICS.inc("memd_index_scrubs_total",
                        help="index caches scrubbed of hard-deleted content",
                        ns=getattr(self, "_ns_hint", ""), complete=str(done).lower())
        if self.lexical is not None:
            self.lexical.reset()
        return True

    def _truncate_wal(self) -> bool:
        """(index lock held) One TRUNCATE checkpoint under a short busy
        timeout: True once the WAL is truncated, False while a reader holds
        an older snapshot (the caller retries, the lock released)."""
        c = self._con
        c.execute(f"PRAGMA busy_timeout={int(self.SCRUB_ATTEMPT_BUSY_MS)}")
        try:
            return not c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        finally:
            c.execute("PRAGMA busy_timeout=5000")

    def hard_delete(self, record_id: str) -> bool:
        """Physical removal inside the index (compaction deadline path)."""
        with self._lock:
            self._lex_touch([record_id])
            self._note_rowid_hwm(self._con)
            gone = self._rowids_of(self._con, [record_id]) if self.ann is not None else []
            had_row = self._hard_delete_rows(self._con, record_id)
            self._note_hard_deleted(self._con, [record_id])
            self._bump_vec_wm_locked(self._con)
            queued = self._vec_note_locked(self._con, [], removed_rowids=gone, removed_ids=[record_id])
            self._con.commit()
            self._invalidate_stats()
        self._ann_apply(queued)
        return had_row

    # how long a hard-deleted id is remembered (known_ids): far past any
    # retry of the write that created it
    HARD_DELETED_KEEP_MS = 24 * 3600 * 1000
    # The most hard-deleted ids remembered: the newest are kept. Change it
    # with MEMD_HARD_DELETED_KEEP_MAX. An id that this limit removes is
    # forgotten, the same as an id older than HARD_DELETED_KEEP_MS.
    HARD_DELETED_KEEP_MAX = 100_000

    def _note_hard_deleted(self, c: sqlite3.Connection, ids: list[str]) -> None:
        now = now_ms()
        c.executemany("INSERT OR REPLACE INTO hard_deleted(id, at) VALUES(?, ?)", [(i, now) for i in ids])
        # expire old entries at most once a minute: a bulk hard delete calls
        # this once per record, and the range delete (indexed on `at`) need
        # not run for each
        if now - getattr(self, "_hard_deleted_swept", 0) >= 60_000:
            self._hard_deleted_swept = now
            c.execute("DELETE FROM hard_deleted WHERE at < ?", (now - self.HARD_DELETED_KEEP_MS,))
            # the size limit: remove all but the newest ids
            c.execute("DELETE FROM hard_deleted WHERE rowid IN (SELECT rowid FROM hard_deleted "
                      "ORDER BY at DESC, rowid DESC LIMIT -1 OFFSET ?)", (self.hard_deleted_keep_max,))

    def known_ids(self, ids: list[str]) -> set[str]:
        """Which of `ids` this namespace has written: a record row, deleted
        or not, or an id whose row a hard delete removed (remembered
        HARD_DELETED_KEEP_MS, and at most hard_deleted_keep_max ids). A
        forwarded write retried with the same record ids is recognised by it
        (Memory._applied)."""
        out: set[str] = set()
        ids = [i for i in ids if i]
        with self._read() as c:
            for k in range(0, len(ids), 500):
                chunk = ids[k:k + 500]
                marks = ",".join("?" * len(chunk))
                for table in ("records", "hard_deleted"):
                    out.update(r[0] for r in c.execute(f"SELECT id FROM {table} WHERE id IN ({marks})", chunk))
        return out

    @staticmethod
    def _segments_of(key: str) -> set[str]:
        return {part for part in key.split(".") if part}

    @classmethod
    def _add_segments(cls, c: sqlite3.Connection, keys: Iterable[str]) -> None:
        """The entity_segments rows of `keys` (a key's segments never change)."""
        c.executemany("INSERT OR IGNORE INTO entity_segments(segment, entity_key) VALUES(?,?)",
                      list({(part, k) for k in keys for part in cls._segments_of(k)}))

    @classmethod
    def _drop_entity_rows(cls, c: sqlite3.Connection, record_id: str, keep: Collection[str] = ()) -> None:
        """Take a record out of `entities` for each of its keys that is not in
        `keep`, and the segments of a key with it only when no other record
        has that key: they are shared, and without them the entity lane finds
        none of the others.

        Reads the keys from the record's own row, so call it BEFORE that row
        changes or goes. `entities` has no index by record: a delete by
        record_id alone reads the whole table."""
        row = c.execute("SELECT entity_keys FROM records WHERE id=?", (record_id,)).fetchone()
        for key in set(json.loads(row[0])).difference(keep) if row else ():
            c.execute("DELETE FROM entities WHERE entity_key=? AND record_id=?", (key, record_id))
            if c.execute("SELECT 1 FROM entities WHERE entity_key=? LIMIT 1", (key,)).fetchone() is None:
                c.executemany("DELETE FROM entity_segments WHERE segment=? AND entity_key=?",
                              [(part, key) for part in cls._segments_of(key)])

    @classmethod
    def _hard_delete_rows(cls, c: sqlite3.Connection, record_id: str) -> bool:
        """Every row of a record, for a hard delete, no commit (shared by the
        single-id path, apply_ops_batch and _drop_bad_times). False when the
        record had no row."""
        cls._drop_entity_rows(c, record_id)
        # fts is external-content with triggers: deleting the record row
        # removes its index entry (both columns: content and the derived
        # folded, which is part of the row), so touching fts here would
        # double-delete
        had_row = c.execute("DELETE FROM records WHERE id=?", (record_id,)).rowcount > 0
        c.execute("DELETE FROM vectors WHERE id=?", (record_id,))
        c.execute("DELETE FROM links WHERE src=? OR dst=?", (record_id, record_id))
        return had_row

    def apply_ops_batch(self, ops: list[dict]) -> None:
        """Apply mutation ops for many records in ONE transaction: one commit,
        one stats invalidation. The batched counterpart of calling
        tombstone()/mark_superseded()/mark_quarantined()/hard_delete() in a
        loop - the destructive-sweep path previously paid a commit per op
        (O(n) fsyncs on the request path). Op semantics match append_op's
        index application exactly; self-supersede is ignored (inert)."""
        if not ops:
            return
        with self._lock:
            if self._closed:
                return
            c = self._con
            self._lex_touch([op.get("id") or op.get("old") for op in ops
                             if (op.get("id") or op.get("old"))
                             and op.get("op") in ("tombstone", "supersede", "quarantine", "hard_delete")])
            try:
                hard = [op.get("id") for op in ops if op.get("op") == "hard_delete" and op.get("id")]
                if hard:
                    self._note_rowid_hwm(c)
                # a hard-deleted row is gone after the batch: its rowid first
                gone = self._rowids_of(c, hard) if hard and self.ann is not None else []
                for op in ops:
                    kind = op.get("op")
                    rid = op.get("id") or op.get("old")
                    if not rid:
                        continue
                    if kind == "tombstone":
                        c.execute(
                            "UPDATE records SET deleted=1, invalidated_at=COALESCE(invalidated_at,?) WHERE id=?",
                            (op.get("at", now_ms()), rid),
                        )
                    elif kind == "supersede":
                        new = op.get("new")
                        if new == rid or not new:
                            continue  # malformed/self-supersede would brick the record
                        c.execute(
                            "UPDATE records SET invalidated_at=?, superseded_by=? WHERE id=?",
                            (op.get("at", now_ms()), new, rid),
                        )
                    elif kind == "quarantine":
                        c.execute(
                            "UPDATE records SET quarantined=? WHERE id=?",
                            (int(bool(op.get("flag", True))), rid),
                        )
                    elif kind == "set_vector":
                        import numpy as np

                        vec = np.frombuffer(bytes.fromhex(op["vec_hex"]), dtype=np.float32)
                        c.execute(
                            "INSERT OR REPLACE INTO vectors(id,dim,model,vec) VALUES(?,?,?,?)",
                            (rid, int(vec.shape[0]), op.get("model", ""), _vec_blob(vec)),
                        )
                        c.execute("UPDATE records SET embedding_version=? WHERE id=?", (op.get("model", ""), rid))
                    elif kind == "hard_delete":
                        self._hard_delete_rows(c, rid)
                        self._note_hard_deleted(c, [rid])
                self._bump_vec_wm_locked(c)
                queued = self._vec_note_locked(
                    c, sorted({op.get("id") or op.get("old") for op in ops
                               if (op.get("id") or op.get("old"))
                               and op.get("op") in ("tombstone", "supersede", "quarantine", "set_vector")}),
                    removed_rowids=gone, removed_ids=hard)
                c.commit()
            except Exception:
                self.flush()  # don't leave a broken transaction open
                raise
            self._invalidate_stats()
        self._ann_apply(queued)

    # ------------------------------------------------------------------ reads

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        ex = json.loads(row["extractor"]) if row["extractor"] else None
        from memd.core.schema import ExtractorInfo, Provenance, TimeAxis

        rec = MemoryRecord(
            id=row["id"], namespace="", kind=row["kind"], content=row["content"],
            scope=Scope(org=row["scope_org"], agent=row["scope_agent"], user=row["scope_user"], session=row["scope_session"]),
            provenance=Provenance(
                source=Source(int(row["source"])), actor_id=row["actor_id"], session_id=row["prov_session"],
                lineage=json.loads(row["lineage"]),
                extractor=ExtractorInfo(model=ex["model"], prompt_version=ex["prompt_version"]) if ex else None,
            ),
            time=TimeAxis(t_event=row["t_event"], t_ingested=row["t_ingested"], valid_from=row["valid_from"],
                          invalidated_at=row["invalidated_at"], superseded_by=row["superseded_by"]),
            entity_keys=json.loads(row["entity_keys"]), embedding_version=row["embedding_version"],
            meta=json.loads(row["meta"]), deleted=bool(row["deleted"]),
        )
        if row["quarantined"]:
            rec.meta["quarantined"] = True  # packing fences quarantined rows
        return rec

    def _filter_where(self, f: IndexFilter, args: list) -> str:
        clauses = []
        s = f.scope
        if s is not None:
            # Visibility: a record binds only the scope components it sets;
            # the query must match those or leave them unconstrained.
            # => query at session sees session+user+agent+org records;
            #    query at user sees all that user's sessions + above; etc.
            for col, val in (
                ("scope_org", s.org),
                ("scope_agent", s.agent),
                ("scope_user", s.user),
            ):
                if val is not None:
                    clauses.append(f"({col} IS NULL OR {col} = ?)")
                    args.append(val)
            # session is the private leaf - see Scope.contains. This MUST
            # mirror the Python predicate exactly: the two filters diverging
            # is how the pass-1 and pass-15 leaks happened.
            if s.session is not None:
                clauses.append("(scope_session IS NULL OR scope_session = ?)")
                args.append(s.session)
            if s.user is not None or s.session is not None:
                parts = ["scope_session IS NULL", "scope_user IS NOT NULL"]
                if s.session is not None:
                    parts.append("scope_session = ?")
                    args.append(s.session)
                clauses.append("(" + " OR ".join(parts) + ")")
        if f.kinds:
            clauses.append(f"kind IN ({','.join('?' * len(f.kinds))})")
            args.extend(f.kinds)
        if f.sources:
            vals = [int(Source.parse(x)) for x in f.sources]
            clauses.append(f"source IN ({','.join('?' * len(vals))})")
            args.extend(vals)
        if f.t_event_min is not None:
            clauses.append("t_event >= ?")
            args.append(f.t_event_min)
        if f.t_event_max is not None:
            clauses.append("t_event <= ?")
            args.append(f.t_event_max)
        if not f.include_invalid:
            clauses.append("deleted = 0")
            now = f.now if f.now is not None else time.time() * 1000
            if f.as_of is None:
                clauses.append("invalidated_at IS NULL")
                clauses.append("superseded_by IS NULL")
                # not-yet-valid records stay hidden in the current view
                clauses.append("(valid_from IS NULL OR valid_from <= ?)")
                args.append(now)
            else:
                clauses.append("(invalidated_at IS NULL OR invalidated_at > ?)")
                args.append(f.as_of)
                clauses.append("(valid_from IS NULL OR valid_from <= ?)")
                args.append(f.as_of)
        if not f.include_quarantined:
            clauses.append("quarantined = 0")
        if f.entity_keys:
            clauses.append(
                f"id IN (SELECT record_id FROM entities WHERE entity_key IN ({','.join('?' * len(f.entity_keys))}))"  # nosec B608
            )
            args.extend(f.entity_keys)
        return " AND ".join(clauses) if clauses else "1=1"

    def _fetch(self, where: str, args: list) -> list[MemoryRecord]:
        rows = self._con.execute(f"SELECT * FROM records WHERE {where}", args).fetchall()  # nosec B608
        out = []
        for r in rows:
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            out.append(rec)
        return out

    _ns_hint: str = ""

    def get_by_id(self, record_id: str, include_deleted: bool = False) -> MemoryRecord | None:
        with self._read() as _c:
            row = _c.execute("SELECT * FROM records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            return None
        if row["deleted"] and not include_deleted:
            return None
        rec = self._row_to_record(row)
        rec.namespace = self._ns_hint
        return rec

    def query_records(self, f: IndexFilter, limit: int = 100) -> list[MemoryRecord]:
        args: list = []
        where = self._filter_where(f, args)
        args.append(limit)
        by_id = order = ""
        if f.entity_keys:
            # By id: left alone, SQLite reads every current record through
            # ix_rec_valid (23 ms at 10,000 records), and each remember() with
            # a key and each session close asks several times. Equal times in
            # the order they were written, as that plan gave them
            by_id, order = "INDEXED BY sqlite_autoindex_records_1 ", ", rowid"
        with self._read() as _c:
            rows = _c.execute(
                f"SELECT * FROM records {by_id}WHERE {where} "  # nosec B608
                f"ORDER BY t_event DESC{order} LIMIT ?", args
            ).fetchall()
        out = []
        for r in rows:
            if r["id"] in f.exclude_ids:
                continue
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            out.append(rec)
        return out

    def search_bm25(self, query: str, f: IndexFilter, limit: int = 50) -> list[Hit]:
        """One OR query over the content terms, ranked by FTS5 bm25.

        This replaced an AND-first tier plus a bounded, UNORDERED OR window
        re-ranked in Python by distinct query-term coverage. On natural
        language questions the AND tier almost never fired, so the coverage
        re-rank decided the lane: it had no IDF and no TF, so a record that
        happened to share several common query words outranked the one record
        holding the rare, decisive term (LongMemEval_S ndcg@5 0.739 for the
        lane vs 0.891 for plain bm25 ordering; 0.241 vs 0.884 on _M). It was
        also the dominant CPU cost of search (~130-145ms p50 at 10K-150K
        records): hundreds of rows fetched and string-scanned per query to
        keep ~40.

        bm25 ordering is not free either: FTS5 scores every row on the posting
        lists of the query terms, so cost grows with posting-list length for
        high-document-frequency terms (stopwords are dropped to keep that
        bounded). With the tantivy accelerator attached (memd[fast]), the
        lane is answered by its block-max WAND top-k plus an FTS5 tail, and
        falls back here whenever it cannot answer exactly."""
        METRICS.inc("memd_bm25_queries_total", help="bm25 lane queries (one ranked FTS5 OR query each)")
        lex = self.lexical
        if lex is not None and not self._closed:
            hits = lex.search(query, f, limit)
            if hits is not None:
                return hits
        q_all = _fts_escape(query)
        if not q_all or self._closed:
            return []
        return self._fts5_bm25(" OR ".join(f'"{w}"' for w in q_all.split()), f, limit)

    def _fts5_bm25(self, match_expr: str, f: IndexFilter, limit: int, *,
                   rowid_min: int | None = None, ids: list[str] | None = None,
                   ids_only: bool = False) -> list:
        """The FTS5 bm25 query itself. `rowid_min` / `ids` restrict it to the
        lexical accelerator's tail: rows above its watermark, or rows changed
        since its last commit. `ids_only` returns [(id, score, t_event,
        content key)] (SQL-filtered, not hydrated) for a caller that hydrates
        what it keeps.

        Equal scores are ordered by fusion's key (score, -t_event, content
        hash, id), as the tantivy lane orders them, so the backend never
        changes the order of tied rows. FTS5 alone returned them oldest-first
        (rowid order) while tantivy returned them newest-first."""
        if self._closed:
            return []
        args: list = []
        # Filtering stays IN SQL so the LIMIT counts only eligible rows: a
        # bulk of matching-but-ineligible rows (other scope, tombstoned,
        # superseded, quarantined, not-yet-valid) must never starve eligible
        # records out of the lane.
        filt = self._filter_where(f, args)
        extra = ""
        extra_args: list = []
        if rowid_min is not None:
            extra = " AND fts.rowid > ?"
            extra_args = [int(rowid_min)]
        if ids is not None:
            if not ids:
                return []
            with self._read() as _c:
                rowids = []
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    rowids += [r[0] for r in _c.execute(
                        f"SELECT rowid FROM records WHERE id IN ({','.join('?' * len(chunk))})",  # nosec B608
                        chunk).fetchall()]
            if not rowids:
                return []
            extra += f" AND fts.rowid IN ({','.join('?' * len(rowids))})"
            extra_args += rowids
        sql = (
            # CROSS JOIN pins the join order: fts drives, records is
            # probed by rowid. Without it the planner drove from `records`
            # (via ix_rec_valid, because the scope/validity predicates sit
            # there) and probed the fts index once PER ROW - 10K probes,
            # turning a 17ms lane into 22 SECONDS at 10K records. The plain
            # fts5 table happened to cost out the other way; external
            # content changed the estimate, not the right answer.
            f"SELECT {'r.id, r.t_event, r.content' if ids_only else 'r.*'}, bm25(fts) AS rank "  # nosec B608
            f"FROM fts CROSS JOIN records r ON r.rowid = fts.rowid "
            f"WHERE fts MATCH ?{extra} AND {filt}"
        )
        qargs = [match_expr] + extra_args + args
        # exclude_ids is applied in Python; over-fetch so it never shrinks the page
        n = limit + len(f.exclude_ids)
        with self._read() as _c:
            rows = _c.execute(sql + " ORDER BY rank, r.t_event DESC LIMIT ?", qargs + [n + 1]).fetchall()
            if n and len(rows) > n and _tie(rows[n]) == _tie(rows[n - 1]):
                # the cut falls inside a group of equal (score, t_event): only
                # the content hash orders it, so the whole group is needed
                b = _tie(rows[n - 1])
                group = _c.execute(sql + " AND r.t_event = ?", qargs + [b[1]]).fetchall()
                rows = [r for r in rows if _tie(r) != b] + [r for r in group if _tie(r) == b]
            else:
                rows = rows[:n]
        rows = _lane_order(rows)
        if ids_only:
            from memd.query.fusion import content_sha

            return [(r["id"], -float(r["rank"]), int(r["t_event"]), int(content_sha(r["content"] or ""), 16))
                    for r in rows if r["id"] not in f.exclude_ids][:limit]
        hits: list[Hit] = []
        for r in rows:
            if r["id"] in f.exclude_ids:
                continue
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            # belt-and-braces: the Python twin of the SQL predicate set
            if not self._passes_filter(rec, f):
                continue
            hits.append(Hit(record=rec, score=-float(r["rank"]), lane="bm25"))
            if len(hits) >= limit:
                break
        return hits

    def session_neighbours(self, ids: list[str], f: IndexFilter,
                           radius: int = 1) -> tuple[dict[str, list[MemoryRecord]], dict[str, int]]:
        """For each record id: up to `radius` raw turns before and after it
        in the SAME session, ordered by (t_event, rowid) - the rowid is the
        ingestion order, which is what orders turns that share a session date.

        Every neighbour satisfies `f` (SQL, then _passes_filter): a session id
        is a caller-chosen string that two users can share, so adjacency alone
        must never pull another scope's row into a packed context.

        Returns ({id: [previous..., next...]}, {record id: rowid}) - the
        positions cover the anchors and their neighbours."""
        out: dict[str, list[MemoryRecord]] = {}
        positions: dict[str, int] = {}
        if not ids or radius <= 0 or self._closed:
            return out, positions
        fargs: list = []
        filt = self._filter_where(f, fargs)
        with self._read() as _c:
            for rid in ids:
                a = _c.execute("SELECT rowid AS _rowid, scope_session, t_event FROM records WHERE id=?",
                               (rid,)).fetchone()
                if a is None:
                    continue
                positions[rid] = int(a["_rowid"])
                if a["scope_session"] is None:
                    continue
                got: list[MemoryRecord] = []
                for cmp, order in (("<", "DESC"), (">", "ASC")):
                    rows = _c.execute(
                        f"SELECT rowid AS _rowid, * FROM records WHERE scope_session = ? "  # nosec B608
                        f"AND kind = 'raw_event' AND (t_event {cmp} ? OR (t_event = ? AND rowid {cmp} ?)) "
                        f"AND {filt} ORDER BY t_event {order}, rowid {order} LIMIT ?",
                        [a["scope_session"], a["t_event"], a["t_event"], a["_rowid"], *fargs, radius],
                    ).fetchall()
                    if order == "DESC":
                        rows = list(reversed(rows))
                    for r in rows:
                        rec = self._row_to_record(r)
                        rec.namespace = self._ns_hint
                        if rec.id in f.exclude_ids or not self._passes_filter(rec, f):
                            continue
                        positions[rec.id] = int(r["_rowid"])
                        got.append(rec)
                out[rid] = got
        return out, positions

    def adjacent_turns(self, anchors: list[tuple[str, str | None, int, int]],
                       f: IndexFilter) -> dict[str, list[tuple[str, int]]]:
        """For each anchor (id, session, t_event, rowid): the raw turn right
        before it and right after it in its session, in (t_event, rowid)
        order, as [(id, rowid)] - session_neighbours at radius 1 for a caller
        that already holds the anchors: two index seeks each (ix_rec_session_t;
        a session of any length costs the same), ids only (hydrate with
        get_visible, the Python twin of the filter, before use). Every turn
        satisfies `f` in SQL."""
        out: dict[str, list[tuple[str, int]]] = {}
        todo = [a for a in anchors if a[1] is not None]
        if not todo or self._closed:
            return out
        fargs: list = []
        filt = self._filter_where(f, fargs)
        # INDEXED BY: with no table statistics the planner may take another
        # index (kind, validity) - a walk over every raw turn in the namespace
        # Two seeks per direction. A combined "t_event <= ? AND (t_event < ?
        # OR rowid < ?)" range seeks on t_event only and then walks every turn
        # that shares the anchor's timestamp (a session imported with one date
        # per session has thousands). The index ends in the rowid, so a turn
        # with the SAME t_event is one seek on (session, kind, t_event, rowid);
        # only when there is none, the strictly earlier/later t_event is.
        same = ("SELECT id, rowid FROM records INDEXED BY ix_rec_session_t "  # nosec B608
                "WHERE scope_session = ? AND kind = 'raw_event' AND t_event = ? "
                f"AND rowid {{cmp}} ? AND {filt} ORDER BY rowid {{order}} LIMIT 1")
        other = ("SELECT id, rowid FROM records INDEXED BY ix_rec_session_t "  # nosec B608
                 "WHERE scope_session = ? AND kind = 'raw_event' AND t_event {cmp} ? "
                 f"AND {filt} ORDER BY t_event {{order}}, rowid {{order}} LIMIT 1")
        steps = [(same.format(cmp=c, order=o), other.format(cmp=c, order=o))
                 for c, o in (("<", "DESC"), (">", "ASC"))]
        with self._read() as _c:
            cur = _c.cursor()
            cur.row_factory = None  # plain tuples: these rows are never read by name
            for aid, sess, t, rowid in todo:
                got = []
                for same_sql, other_sql in steps:
                    r = cur.execute(same_sql, [sess, t, rowid, *fargs]).fetchone()
                    if r is None:
                        r = cur.execute(other_sql, [sess, t, *fargs]).fetchone()
                    if r is not None:
                        got.append((r[0], int(r[1])))
                out[aid] = got
        return out

    def _fold_overflow_locked(self) -> None:
        """Fold the overflow block into the main matrix, dropping main's dead
        rows (O(main)); called only when overflow exceeds OVERFLOW_MAX or the
        dead rows their bound, so amortized cost per change stays O(1)."""
        m, ids = self._main_mat, self._main_ids
        if self._n_dead:
            keep = ~self._main_dead
            m = m[keep]
            ids = [rid for rid, k in zip(ids, keep.tolist()) if k]
        if self._ovf_ids:
            dim = m.shape[1] if m.size else len(self._ovf_vecs[0])
            add = [j for j, v in enumerate(self._ovf_vecs) if v.shape[0] == dim]
            if add:
                block = np.stack([self._ovf_vecs[j] for j in add]).astype(np.float32)
                m = block if m.size == 0 else np.vstack([m, block])
                ids = ids + [self._ovf_ids[j] for j in add]
        self._main_mat, self._main_ids = m, ids
        self._main_pos = {rid: i for i, rid in enumerate(ids)}
        self._main_dead = np.zeros(len(ids), dtype=bool)
        self._n_dead = 0
        self._ovf_ids, self._ovf_vecs, self._ovf_pos = [], [], {}


    def _load_vectors_locked(self) -> None:
        rows = self._con.execute(
            """SELECT v.id, v.vec, v.dim FROM vectors v JOIN records r ON r.id=v.id
               WHERE r.deleted=0 AND r.quarantined=0
                 AND r.invalidated_at IS NULL AND r.superseded_by IS NULL"""
        ).fetchall()
        ids = [r[0] for r in rows]
        self._flat_clear_locked()
        if rows:
            # decode per row so a store holding pre-v2 float32 blobs alongside
            # v2 float16 ones still loads (dim tells us which each is)
            mat = np.stack([_vec_from_blob(r[1], int(r[2])) for r in rows])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat = mat / norms
            self._main_mat = mat.astype(np.float32)
            self._main_ids = ids
            self._main_pos = {rid: i for i, rid in enumerate(ids)}
            self._main_dead = np.zeros(len(ids), dtype=bool)

    _RESTRICTIVE_FILTER_FIELDS = ("scope", "kinds", "sources", "entity_keys",
                                  "t_event_min", "t_event_max", "as_of")

    def _eligible_ids(self, f: IndexFilter) -> set[str] | None:
        """SQL-side eligibility set for predicates the vector matrix cannot
        see (scope/kind/time/entity). Returns None when no restrictive
        predicate is present: deleted/quarantined/superseded rows are already
        excluded at matrix load, so the unfiltered case costs zero extra I/O."""
        if not any(getattr(f, name) is not None for name in self._RESTRICTIVE_FILTER_FIELDS):
            return None
        args: list = []
        where = self._filter_where(f, args)
        with self._read() as _c:
            rows = _c.execute(f"SELECT id FROM records WHERE {where}", args).fetchall()  # nosec B608
        return {r[0] for r in rows}

    def search_vector(self, query_vec: np.ndarray, f: IndexFilter, limit: int = 50) -> list[Hit]:
        """The vector lane: the ANN sidecar when it is kept and can answer
        (see _search_vector_ann), else the exact flat scan. Either way every
        hit passes the SQL filter and _passes_filter, and hits are ordered by
        fusion's key (score, -t_event, content hash, id)."""
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        nrm = float(np.linalg.norm(q))
        if nrm > 0:
            q = q / nrm
        ann = self.ann
        if ann is not None and ann.active() and not self._closed:
            if limit >= _SWEEP_LIMIT:
                # a destructive sweep (find_ids) must see every match: exact,
                # streamed from SQLite - it never loads the float32 matrix
                # beside a sidecar that already holds these vectors
                ann.note_fallback("sweep_streamed")
                return self._exact_vector(q, f, limit)
            hits = self._search_vector_ann(ann, q, f, limit)
            if hits is not None:
                return hits
        if self._flat_capped(ann):
            return self._search_vector_capped(ann, q, f, limit)
        if ann is not None and ann.active():
            ann.note_fallback("sweep" if limit >= _SWEEP_LIMIT
                              else "not_ready" if not ann.ready() else "error")
        return self._search_vector_flat(q, f, limit)

    _VCOUNT_TTL_S = 5.0

    def _vector_count(self) -> int:
        """Vectors stored (a covering-index COUNT, ~4 ms at 200K), cached a
        few seconds: it only decides whether the flat matrix may be loaded."""
        n, at = self._vcount
        now = time.monotonic()
        if now - at > self._VCOUNT_TTL_S:
            with self._read() as _c:
                n = int(_c.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])
            self._vcount = (n, now)
        return n

    def _flat_capped(self, ann) -> bool:
        """Whether the exact scan's matrix is off limits: a sidecar is
        configured and should be serving (not auto mode below its threshold)
        but is not, and the namespace holds more than flat_max_vectors."""
        if self.flat_max_vectors is None or self._closed:
            return False
        if ann is not None and not ann.active():
            return False  # auto, below ann_min_vectors: the exact scan is the lane
        if self._vector_count() <= self.flat_max_vectors:
            return False
        if self._vec_loaded and (self._main_ids or self._ovf_ids):
            self.invalidate_vec_cache()  # loaded before the namespace grew past the cap
        return True

    def vector_lane_degraded(self) -> bool:
        """True while unselective vector-lane queries are skipped (see
        _search_vector_capped): results served meanwhile must not be cached."""
        ann = self.ann
        if ann is not None and ann.ready():
            return False
        return self._flat_capped(ann)

    def _eligible_count(self, f: IndexFilter, cap: int) -> int:
        """How many rows pass the SQL filter, counted up to cap + 1."""
        args: list = []
        where = self._ann_where(f, args)
        with self._read() as _c:
            return int(_c.execute(
                f"SELECT COUNT(*) FROM (SELECT 1 FROM records WHERE {_VEC_LIVE} AND {where} LIMIT ?)",  # nosec B608
                args + [cap + 1]).fetchone()[0])

    def _search_vector_capped(self, ann, q: np.ndarray, f: IndexFilter, limit: int) -> list[Hit]:
        """The lane without the sidecar or the flat matrix (a big namespace
        whose sidecar is loading, rebuilding or failed to attach): sweeps and
        filters admitting <= exact_max rows are answered exactly, streamed
        from SQLite in bounded memory; any other query skips the lane
        (bm25 and the other lanes serve it) and is counted."""
        exact_max = ann.exact_max if ann is not None else self.exact_max_vectors
        if limit >= _SWEEP_LIMIT:
            # a destructive sweep must see every match: exact, never skipped
            if ann is not None:
                ann.note_fallback("sweep_streamed")
            return self._exact_vector(q, f, limit)
        if self._restrictive(f) and self._eligible_count(f, exact_max) <= exact_max:
            if ann is not None:
                ann.note_fallback("selective")
            return self._exact_vector(q, f, limit)
        reason = "ann_rebuilding" if ann is not None else "ann_unavailable"
        self.vector_lane_skipped += 1
        METRICS.inc("memd_vector_lane_skipped_total",
                    help="vector-lane queries skipped: the sidecar is not serving and the namespace "
                         "is over flat_max_vectors (other lanes serve)",
                    ns=self._ns_hint, reason=reason)
        return []

    @staticmethod
    def _restrictive(f: IndexFilter) -> bool:
        """Whether the filter can narrow the candidate set below the whole
        live namespace (a scope with no component set cannot)."""
        s = f.scope
        return bool((s is not None and any(v is not None for v in (s.org, s.agent, s.user, s.session)))
                    or f.kinds or f.sources or f.entity_keys or f.t_event_min is not None
                    or f.t_event_max is not None or f.as_of is not None)

    def _ann_where(self, f: IndexFilter, args: list) -> str:
        """The SQL filter the ANN path applies to its candidates: the same
        predicate set as every other lane (a seam the isolation tests
        sabotage, to prove _passes_filter alone still holds the boundary)."""
        return self._filter_where(f, args)

    def _search_vector_ann(self, ann, q: np.ndarray, f: IndexFilter, limit: int) -> list[Hit] | None:
        """usearch top-(limit x overfetch), widened once, then the SQL filter
        on the candidates, scored exactly from their stored vectors, and the
        _passes_filter post-check on what is returned. None: the sidecar
        cannot answer and the flat scan does. Answered exactly here instead:
        a selective filter (<= ann.exact_max rows - counted only when the
        first window is so short that widening by `overfetch` is not expected
        to fill the page either, so the common case pays no COUNT), a sidecar
        no larger than that, and a window still short after widening."""
        if limit >= _SWEEP_LIMIT or not ann.ready():
            # a destructive sweep must see every match: exact (search_vector
            # counts which path answers it, and a sidecar not ready yet)
            return None
        size = ann.size()
        if size <= ann.exact_max:
            ann.note_fallback("selective")
            return self._exact_vector(q, f, limit)
        need = limit + len(f.exclude_ids)
        # at least min_window candidates, all re-ranked by exact cosine: the
        # top of the list does not depend on how a (parallel, so
        # nondeterministic) build happened to link the graph
        k = min(max(limit * ann.overfetch, ann.min_window), size)
        seen: set[int] = set()
        scored: list[tuple[float, int]] = []
        full = False
        # read-your-writes: vectors queued but not yet in the index (the
        # writer could not take the apply lock) are candidates too. Taken
        # BEFORE the index is searched: a row applied in between is then in
        # one or the other, never in neither
        pending = ann.pending_vectors()
        for attempt in range(2):
            got = ann.knn(q, k)
            if got is None:
                return None  # (counted as "error" by search_vector)
            keys, dists = got
            fresh = [int(x) for x in keys if int(x) not in seen]
            seen.update(fresh)
            scored += self._scored_rowids(q, f, fresh)
            # a full window may hide eligible rows past it, unless its edge is
            # already below the cosine floor (everything deeper is too)
            full = len(keys) >= k and k < size and not (
                len(dists) and 1.0 - float(dists[-1]) < MIN_COSINE)
            if len(scored) >= need or not full or attempt:
                break
            if len(scored) * ann.overfetch < need and self._restrictive(f):
                # short, and the window's eligible share says widening will
                # not do either: few rows may pass the filter at all - then
                # the exact answer over them is cheaper than widening, and exact
                if self._eligible_count(f, ann.exact_max) <= ann.exact_max:
                    ann.note_fallback("selective")
                    return self._exact_vector(q, f, limit)
            k = min(k * ann.overfetch, size)
        if len(scored) < need and full:
            ann.note_fallback("short")
            return self._exact_vector(q, f, limit)
        # (the exact answers above read the pending rows from SQLite)
        scored += self._pending_scored(pending, q, f, scored, seen, need)
        ann.note_search()
        hits = self._hits_from_scored(f, scored, limit)
        if ann.verify_due():
            # a graph loaded from a file or snapshot: its first answers are
            # checked against the exact scan (in the background)
            ann.verify_later(q, f, limit, [h.record.id for h in hits])
        return hits

    _PENDING_CHUNK = 64

    def _pending_scored(self, pending: list, q: np.ndarray, f: IndexFilter, scored: list[tuple[float, int]],
                        seen: set[int], need: int) -> list[tuple[float, int]]:
        """Of the sidecar's pending rows (ann.pending_vectors(): queued or
        being applied, not yet searchable in it - the writer could not take
        the apply lock: a snapshot publish, another writer's batch), those
        that can make the page.
        The queue holds each row's stored vector, so all of them are scored
        in one numpy pass; only those at or above the need-th best score
        found so far are filtered (and re-scored) in SQL, best-first, until
        the page is decided. Filtering EVERY queued row in SQL on every
        search - tens of thousands behind a bulk writer - cost seconds per
        query."""
        pend = [r for r in pending if r[0] not in seen and int(r[2]) == q.shape[0]]
        if not pend:
            return []
        sc = _cosines(pend, q)
        best = sorted((s for s, _ in scored), reverse=True)
        floor = max(MIN_COSINE, best[need - 1] - _VEC_QUANTUM if len(best) >= need else MIN_COSINE)
        order = [int(i) for i in np.argsort(-sc, kind="stable") if sc[i] >= floor]
        out: list[tuple[float, int]] = []
        step = self._PENDING_CHUNK
        for s in range(0, len(order), step):
            chunk = [int(pend[i][0]) for i in order[s:s + step]]
            seen.update(chunk)
            out += self._scored_rowids(q, f, chunk)
            if len(out) >= need and s + step < len(order):
                kth = sorted((x for x, _ in out), reverse=True)[need - 1]
                if sc[order[s + step]] < kth - _VEC_QUANTUM:
                    break  # every row left scores below the page (ties at the cut are kept)
        return out

    def _scored_rowids(self, q: np.ndarray, f: IndexFilter, rowids: list[int]) -> list[tuple[float, int]]:
        """(exact cosine, rowid) of the candidate rows that pass the SQL
        filter and have a vector of the query's dimension, above MIN_COSINE."""
        out: list[tuple[float, int]] = []
        if not rowids or self._closed:
            return out
        fargs: list = []
        where = self._ann_where(f, fargs)
        with self._read() as _c:
            for i in range(0, len(rowids), 500):
                chunk = rowids[i:i + 500]
                rows = _c.execute(
                    f"SELECT records.rowid, _v._vec, _v._dim FROM records {_VEC_JOIN} "  # nosec B608
                    f"WHERE records.rowid IN ({','.join('?' * len(chunk))}) AND {_VEC_LIVE} AND {where}",
                    list(chunk) + fargs).fetchall()
                keep = [r for r in rows if int(r[2]) == q.shape[0]]
                if not keep:
                    continue
                sc = _cosines(keep, q)
                out += [(float(s), int(r[0])) for s, r in zip(sc, keep) if s >= MIN_COSINE]
        return out

    def _hits_from_scored(self, f: IndexFilter, scored: list[tuple[float, int]], limit: int) -> list[Hit]:
        """The best `limit` of scored candidates as hits: hydrated best-first
        (only as many as are returned, plus rows tied with the last), each
        post-checked with _passes_filter against the row as it is now, then
        put in fusion's order."""
        scored = sorted(scored, key=lambda t: -t[0])
        hits: list[Hit] = []
        pos = 0
        while pos < len(scored) and len(hits) < limit:
            end = min(len(scored), pos + limit - len(hits))
            while end < len(scored) and round(scored[end][0] / _VEC_QUANTUM) == round(
                    scored[end - 1][0] / _VEC_QUANTUM):
                end += 1  # a tie at the cut: fusion's key decides, so take the group
            chunk, pos = scored[pos:end], end
            with self._read() as _c:
                rows = _c.execute(
                    f"SELECT rowid AS _rowid, * FROM records WHERE rowid IN ({','.join('?' * len(chunk))})",  # nosec B608
                    [rid for _, rid in chunk]).fetchall()
            recs = {int(r["_rowid"]): r for r in rows}
            for score, rid in chunk:
                row = recs.get(rid)
                if row is None or row["id"] in f.exclude_ids:
                    continue
                rec = self._row_to_record(row)
                rec.namespace = self._ns_hint
                if not _vector_live(rec) or not self._passes_filter(rec, f):
                    continue
                hits.append(Hit(record=rec, score=score, lane="vector"))
        return _vector_order(hits)[:limit]

    def _exact_vector(self, q: np.ndarray, f: IndexFilter, limit: int) -> list[Hit]:
        """Exact cosine top-`limit` over the rows the SQL filter admits,
        streamed from SQLite (no resident matrix; memory O(limit), not O(rows)):
        the answer for selective filters, short windows and - over
        flat_max_vectors - sweeps."""
        if self._closed:
            return []
        args: list = []
        where = self._ann_where(f, args)
        m = limit * 4 + len(f.exclude_ids)
        best_s = np.zeros(0, dtype=np.float32)
        best_r = np.zeros(0, dtype=np.int64)
        with self._read() as _c:
            cur = _c.execute(
                f"SELECT records.rowid, _v._vec, _v._dim FROM records {_VEC_JOIN} "  # nosec B608
                f"WHERE {_VEC_LIVE} AND {where}", args)
            while True:
                rows = cur.fetchmany(4096)
                if not rows:
                    break
                keep = [r for r in rows if int(r[2]) == q.shape[0]]
                if not keep:
                    continue
                sc = _cosines(keep, q)
                best_s = np.concatenate([best_s, sc.astype(np.float32)])
                best_r = np.concatenate([best_r, np.asarray([r[0] for r in keep], dtype=np.int64)])
                if best_s.shape[0] > m:
                    top = np.argpartition(-best_s, m - 1)[:m]
                    best_s, best_r = best_s[top], best_r[top]
        return self._hits_from_scored(
            f, [(float(s), int(r)) for s, r in zip(best_s, best_r) if s >= MIN_COSINE], limit)

    def _search_vector_flat(self, q: np.ndarray, f: IndexFilter, limit: int = 50) -> list[Hit]:
        """Flat cosine scan over main+overflow blocks. Per-query cost:
        O(V) BLAS dot + O(overflow) merge - never an O(total) rebuild.

        Exactness under filters WITHOUT taxing the common case: candidates
        are taken in widening top-k windows and hydrated in batched chunks.
        A loose filter (typical scoped hybrid search) fills `limit` from the
        first window at the old path's cost. A selective filter (e.g.
        kinds=['fact'] in a raw-heavy namespace) would silently drop valid
        deeper matches under fixed truncation - so after two speculative
        windows we fall back to ONE exact SQL restriction of the score
        vector. Bounded work per request: <= 2 speculative rounds + O(1)
        fallback queries; hydration always chunked (500 ids/query). `q` is
        unit-norm (search_vector)."""
        with self._lock:
            if self._closed:
                return []
            if not self._vec_loaded:
                self._load_vectors_locked()
                self._vec_loaded = True
            ids: list[str] = list(self._main_ids)
            parts = []
            if self._main_mat.size:
                s = self._main_mat @ q
                if self._n_dead:
                    s[self._main_dead] = -np.inf  # rows no longer live: never candidates
                parts.append(s)
            if self._ovf_ids:
                ovf = np.stack(self._ovf_vecs).astype(np.float32)
                ids.extend(self._ovf_ids)
                parts.append(ovf @ q)
        if not ids:
            return []
        scores = np.concatenate(parts) if len(parts) > 1 else parts[0]
        n = int(scores.shape[0])

        def _collect(rows: np.ndarray, seen: set[str], hits: list[Hit]) -> None:
            cand = [(ids[i], float(scores[i])) for i in rows]
            # below MIN_COSINE: a no-evidence match (noise in ranked search,
            # poison in sweeps) or a masked dead row - never hydrated
            fresh = [(cid, cs) for cid, cs in cand if cs >= MIN_COSINE and cid not in seen]
            if not fresh:
                return
            seen.update(cid for cid, _ in fresh)
            recs = {r.id: r for r in self.get_many([cid for cid, _ in fresh])}
            for cid, cscore in fresh:
                if cid in f.exclude_ids:
                    continue
                r = recs.get(cid)
                if r is None or not _vector_live(r) or not self._passes_filter(r, f):
                    continue  # (a change committed since the matrix was read)
                hits.append(Hit(record=r, score=cscore, lane="vector"))

        # phase 1: speculative widening windows (cheap when the filter is
        # loose). Sweep-scale limits skip straight to the exact phase: at
        # limit>=1024 the windows would hydrate most of the namespace anyway.
        hits: list[Hit] = []
        seen: set[str] = set()
        if limit < 1024:
            for k in (limit * 4, limit * 16):
                k = min(k, n)
                if k <= 0:
                    break
                top = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
                top = top[np.argsort(-scores[top])]
                _collect(top, seen, hits)
                if len(hits) >= limit:
                    return _vector_order(hits)[:limit]
        # phase 2: exact fallback - one SQL scan restricts scoring to rows
        # whose record satisfies every predicate, then rank within that set
        eligible = self._eligible_ids(f)
        if eligible is not None or limit >= 1024:
            # (a sweep without restrictive predicates ranks every row: it
            # used to skip both phases and return nothing)
            keep = (np.arange(n, dtype=np.int64) if eligible is None else
                    np.array([i for i, rid in enumerate(ids) if rid in eligible], dtype=np.int64))
            if keep.size == 0:
                return []
            sub_scores = scores[keep]
            m = int(sub_scores.shape[0])
            k = min(limit * 4, m)
            top = np.argpartition(-sub_scores, k - 1)[:k] if k < m else np.arange(m)
            top = top[np.argsort(-sub_scores[top])]
            hits = []
            _collect(keep[top], set(), hits)
        return _vector_order(hits)[:limit]

    def _passes_filter(self, rec: MemoryRecord, f: IndexFilter) -> bool:
        """Python-side twin of _filter_where. Every predicate the SQL path
        enforces must be enforced here too: the lanes that hydrate rows before
        (or instead of) SQL filtering - the time lane's recency fetch - reach
        records through THIS function alone, and bm25 re-checks its SQL-
        filtered rows here as belt-and-braces.

        Scope is delegated to Scope.contains rather than re-implemented. The
        open-coded copy that used to live here diverged from it: it applied a
        symmetric "either side unset matches" rule, so after Scope.contains
        learned that a session-bound record is private, the TIME LANE still
        returned another user's session-scoped record to a user-scoped query.
        One predicate, one definition."""
        s = f.scope
        if s is not None and not s.contains(rec.scope):
            return False
        if f.kinds and rec.kind not in f.kinds:
            return False
        if f.sources:
            allowed = {int(Source.parse(x)) for x in f.sources}
            if int(rec.provenance.source) not in allowed:
                return False
        if f.t_event_min is not None and rec.time.t_event < f.t_event_min:
            return False
        if f.t_event_max is not None and rec.time.t_event > f.t_event_max:
            return False
        if f.entity_keys and not (set(f.entity_keys) & set(rec.entity_keys)):
            return False
        if rec.id in f.exclude_ids:
            return False
        # quarantine: single authority for every Python-side filter path
        # (a lane that hydrates rows BEFORE any SQL could exclude them - the
        # old bounded bm25 window did - made an unreviewed record retrievable)
        if not f.include_quarantined and rec.meta.get("quarantined"):
            return False
        if not f.include_invalid:
            if rec.deleted:
                return False
            if f.as_of is None:
                if rec.time.invalidated_at is not None or rec.time.superseded_by is not None:
                    return False
                # not-yet-valid records stay hidden in the current view
                vf = rec.time.valid_from
                if vf is not None and vf > time.time() * 1000:
                    return False
            else:
                if rec.time.invalidated_at is not None and rec.time.invalidated_at <= f.as_of:
                    return False
                if rec.time.valid_from is not None and rec.time.valid_from > f.as_of:
                    return False
        return True

    def expand_links(self, seed_ids: list[str], hop: int = 1, limit: int = 50) -> list[MemoryRecord]:
        if not seed_ids:
            return []
        qs = ",".join("?" * len(seed_ids))
        with self._lock:
            sql = f"SELECT r.* FROM links l JOIN records r ON r.id = l.dst WHERE l.src IN ({qs}) AND r.deleted=0 AND r.quarantined=0 AND r.invalidated_at IS NULL LIMIT ?"  # nosec B608
            rows = self._con.execute(sql, (*seed_ids, limit)).fetchall()
            sql2 = f"SELECT r.* FROM links l JOIN records r ON r.id = l.src WHERE l.dst IN ({qs}) AND r.deleted=0 AND r.quarantined=0 AND r.invalidated_at IS NULL LIMIT ?"  # nosec B608
            rows += self._con.execute(sql2, (*seed_ids, limit)).fetchall()
        seen, out = set(), []
        for r in rows:
            if r["id"] in seen or r["id"] in seed_ids:
                continue
            seen.add(r["id"])
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            out.append(rec)
        return out[:limit]

    def count_missing_embedding(self, model: str) -> int:
        """How many live records lack a current-version vector.

        A COUNT, not a worklist. The vector-health gauge only needs the number,
        and materializing the worklist to take len() of it built ~45,000
        MemoryRecord objects (three json.loads each) on the NAMESPACE OPEN
        path: 1066ms to reopen a 50K namespace versus 54ms once the lane was
        full. The reembed job still builds the real worklist - on the
        maintenance thread, where that cost belongs."""
        with self._read() as _c:
            row = _c.execute(
                "SELECT COUNT(*) FROM records r LEFT JOIN vectors v ON v.id = r.id "
                "WHERE r.deleted=0 AND r.quarantined=0 AND r.invalidated_at IS NULL "
                "AND r.superseded_by IS NULL AND r.kind != 'link' "
                "AND (v.id IS NULL OR r.embedding_version IS NULL OR r.embedding_version != ?)",
                (model,)).fetchone()
        return int(row[0]) if row else 0

    def records_missing_embedding(self, model: str, limit: int = 100_000) -> list[MemoryRecord]:
        """Live, currently-valid records with no vector or an outdated
        embedding_version - the worklist for the re-embedding batch job.
        Quarantined records are excluded: never pre-arm unreviewed
        content for retrieval. Deleted/superseded rows are excluded too:
        embedding budget must not be spent on state no default-view query
        can ever see."""
        with self._lock:
            rows = self._con.execute(
                """SELECT r.* FROM records r LEFT JOIN vectors v ON v.id = r.id
                   WHERE (v.id IS NULL OR (r.embedding_version IS NOT NULL AND r.embedding_version != ?))
                     AND r.quarantined = 0
                     AND r.deleted = 0
                     AND r.superseded_by IS NULL
                   ORDER BY r.t_ingested LIMIT ?""",
                (model, limit),
            ).fetchall()
        out = []
        for r in rows:
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            out.append(rec)
        return out

    def entity_cluster(
        self,
        entity_key: str,
        include_invalid: bool = False,
        scope: Scope | None = None,
    ) -> list[MemoryRecord]:
        """Cluster members for one entity key. Scope-filtered: clusters are
        per-visible-scope - never consolidate across tenants/users."""
        f = IndexFilter(entity_keys=(entity_key,), include_invalid=include_invalid, scope=scope)
        return self.query_records(f, limit=1000)

    def count_session_raw(self, session_id: str, user_id: str | None = None, limit: int = 1000) -> int:
        """len(records_of_session(...)) without materializing the rows."""
        sql = """SELECT COUNT(*) FROM (SELECT 1 FROM records WHERE scope_session = ? AND kind = 'raw_event'
               AND deleted = 0 AND quarantined = 0"""
        args: list = [session_id]
        if user_id is not None:   # ("" too: no user's rows, as in a search)
            sql += " AND (scope_user = ? OR scope_user IS NULL)"
            args.append(user_id)
        sql += " LIMIT ?)"
        args.append(limit)
        with self._lock:
            return int(self._con.execute(sql, args).fetchone()[0])

    def max_rowid(self) -> int:
        """The newest row's rowid (0: none). Rowids grow in ingestion order."""
        with self._read() as c:
            return int(c.execute("SELECT MAX(rowid) FROM records").fetchone()[0] or 0)

    def session_min_source(self, session_id: str, after_rowid: int = 0) -> int | None:
        """The lowest trust tier among a session's raw records past
        `after_rowid`, or None. Deleted and quarantined ones count: the
        session has read them. O(the session's raw records)."""
        with self._read() as c:
            row = c.execute("SELECT MIN(source) FROM records WHERE scope_session = ? "
                            "AND kind = 'raw_event' AND rowid > ?", (session_id, after_rowid)).fetchone()
        return None if row[0] is None else int(row[0])

    def note_session_tiers(self, tiers: dict[str, int]) -> None:
        """Remember, under each meta key, that a session read content of a
        trust tier: {tier: a mark new with every note}. session_min_source
        finds raw records only, and only until a purge."""
        with self._lock:
            if self._closed:
                return   # (the append that follows refuses the write)
            for key, tier in tiers.items():
                noted = {**self.session_tiers(key), tier: ulid_new()}
                self._con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (key, json.dumps(noted)))
            self._con.commit()

    def session_tiers(self, key: str) -> dict[int, str]:
        """What note_session_tiers left under `key`."""
        with self._lock:
            row = self._con.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return {int(tier): mark for tier, mark in json.loads(row[0]).items()} if row else {}

    def end_session_tiers(self, key: str, ended: dict[int, str]) -> None:
        """Forget the notes in `ended`, an earlier session_tiers(key): one
        made again since has another mark, and stays."""
        with self._lock:
            noted = self.session_tiers(key)
            left = {tier: mark for tier, mark in noted.items() if ended.get(tier) != mark}
            if left == noted:
                return
            if left:
                self._con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (key, json.dumps(left)))
            else:
                self._con.execute("DELETE FROM meta WHERE k=?", (key,))
            self._con.commit()

    def next_valid_from(self, after_ms: int) -> int | None:
        """The first moment after `after_ms` at which a record becomes valid."""
        with self._read() as c:
            row = c.execute("SELECT valid_from FROM records WHERE valid_from > ? "
                            "ORDER BY valid_from LIMIT 1", (after_ms,)).fetchone()
        return None if row is None else int(row[0])

    def records_of_session(
        self,
        session_id: str,
        limit: int = 1000,
        user_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Exact-session raw records for segment-close extraction. Unlike
        query visibility (which includes ancestor-scope rows), a session
        boundary must sweep ONLY that session's own writes - NEVER
        quarantined ones (extraction is gate 2 of the poisoning defense),
        and - when a user binding is supplied - only rows bound to
        that user (blocks cross-user session-id injection)."""
        with self._lock:
            total = self._con.execute(
                "SELECT COUNT(*) FROM records WHERE scope_session = ? AND kind = 'raw_event' AND deleted = 0",
                (session_id,),
            ).fetchone()[0]
            sql = """SELECT * FROM records WHERE scope_session = ? AND kind = 'raw_event'
                   AND deleted = 0 AND quarantined = 0"""
            args: list = [session_id]
            if user_id is not None:   # ("" too: no user's rows, as in a search)
                sql += " AND (scope_user = ? OR scope_user IS NULL)"
                args.append(user_id)
            sql += " ORDER BY t_event LIMIT ?"
            args.append(limit)
            rows = self._con.execute(sql, args).fetchall()
        if total > limit:
            from memd.metrics import METRICS

            METRICS.inc("memd_session_truncated_total", ns=self._ns_hint)
        out = []
        for r in rows:
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            out.append(rec)
        return out

    def search_time_lane(self, f: IndexFilter, limit: int = 50) -> list[Hit]:
        """Recency fan-out: newest records passing the filter. Gives temporal
        queries a btree-ordered candidate stream (ix_rec_tevent) instead of
        relying on lexical similarity to surface fresh records before the
        packing-stage recency decay ever sees them.

        Performance note: pushing the full predicate set into this query cost
        ~3.5ms on a 3K-row corpus (OR-clauses defeat the ordered index scan);
        fetching a recency window with only cheap predicates and applying the
        exact predicates in Python costs ~0.2ms - same post-filter pattern as
        search_vector, with one widening round.

        The windows hold the newest rows of the whole namespace, so in a
        shared one another user's writes fill them and a quiet user had no
        newest record at all. A last window that is full and still short of
        `limit` is therefore followed by one exact query, with the filter in
        SQL (_newest)."""
        seen: set[str] = set()
        hits: list[Hit] = []

        def take(rows: list[sqlite3.Row]) -> bool:
            """Add the rows that pass; True when `hits` is full."""
            for r in rows:
                rid = r["id"]
                if rid in seen or rid in f.exclude_ids:
                    continue
                seen.add(rid)
                rec = self._row_to_record(r)
                rec.namespace = self._ns_hint
                if not self._passes_filter(rec, f):
                    continue
                hits.append(Hit(record=rec, score=0.0, lane="time"))
                if len(hits) >= limit:
                    return True
            return False

        for window in (limit * 4, limit * 16):
            if self._closed:
                return hits
            with self._read() as _c:
                rows = _c.execute(
                    "SELECT * FROM records WHERE deleted=0 AND quarantined=0 "
                    "ORDER BY t_event DESC LIMIT ?",
                    (window,),
                ).fetchall()
            if take(rows) or len(rows) < window:
                return hits  # full, or namespace exhausted: widening cannot add anything
        # every passing row above the window's edge is in `hits` already, and
        # _newest returns them again: `limit` of its rows are enough
        take(self._newest(f, limit + len(f.exclude_ids)))
        return hits

    def _newest(self, f: IndexFilter, n: int) -> list[sqlite3.Row]:
        """The newest `n` rows that pass `f`, filtered in SQL."""
        if self._closed:
            return []
        args: list = []
        where = self._filter_where(f, args)
        with self._read() as _c:
            return _c.execute(
                f"SELECT * FROM records WHERE deleted=0 AND quarantined=0 AND {where} "  # nosec B608
                f"ORDER BY t_event DESC LIMIT ?", (*args, n)).fetchall()

    def search_by_entity_tokens(self, tokens: list[str], f: IndexFilter, limit: int = 30) -> list[Hit]:
        """Entity lane: records whose entity-key segments match query tokens.
        Exact btree lookups on the segments table - O(tokens x log E + matches).

        Tokens are normalized to the SEGMENT alphabet (folded letters and
        digits, _ and -, matching normalize_entity_key + dot-splitting: "Москва"
        finds the segment москва). Raw whitespace-splits carry
        punctuation ("acme?", "editor,") that matched no segment and silently
        zeroed the whole lane on most real queries - masked by BM25/vector
        still finding the record."""
        if not tokens:
            return []
        toks: list[str] = []
        seen_toks: set[str] = set()
        for t in tokens[:8]:
            t = _SEG_CHARS.sub("", textnorm.fold(t.strip()))
            if len(t) >= 3 and t not in seen_toks:
                seen_toks.add(t)
                toks.append(t)
        if not toks:
            return []
        qs = ",".join("?" * len(toks))
        filt_args: list = []
        filt = self._filter_where(f, filt_args)
        sql = (
            f"SELECT r.* FROM entity_segments es JOIN entities e ON e.entity_key = es.entity_key "  # nosec B608
            f"JOIN records r ON r.id = e.record_id "
            f"WHERE es.segment IN ({qs}) AND {filt} ORDER BY r.t_event DESC LIMIT ?"
        )
        with self._read() as _c:
            rows = _c.execute(sql, (*toks, *filt_args, limit)).fetchall()
        hits = []
        for r in rows:
            if r["id"] in f.exclude_ids:
                continue
            rec = self._row_to_record(r)
            rec.namespace = self._ns_hint
            hits.append(Hit(record=rec, score=1.0, lane="entity"))
        return hits

    def history(self, record_id: str) -> list[MemoryRecord]:
        """Supersedence chain including the seed: predecessors and successors."""
        chain, seen = [], {record_id}
        frontier = [record_id]
        with self._read() as _con:
            while frontier:
                qs = ",".join("?" * len(frontier))
                sql = f"SELECT * FROM records WHERE superseded_by IN ({qs}) OR id IN (SELECT superseded_by FROM records WHERE id IN ({qs}))"  # nosec B608
                rows = _con.execute(sql, (*frontier, *frontier)).fetchall()
                nxt = []
                for r in rows:
                    rid = r["id"]
                    if rid not in seen:
                        seen.add(rid)
                        nxt.append(rid)
                        rec = self._row_to_record(r)
                        rec.namespace = self._ns_hint
                        chain.append(rec)
                frontier = nxt
            seed_row = self._con.execute("SELECT * FROM records WHERE id=?", (record_id,)).fetchone()
        if seed_row is not None:
            seed = self._row_to_record(seed_row)
            seed.namespace = self._ns_hint
            chain.append(seed)
        chain.sort(key=lambda r: r.time.t_ingested)
        return chain

    def stats(self) -> dict:
        """Namespace stats with a 1s TTL cache: O(N) COUNT queries amortize to
        ~zero for hot callers (MCP memory_status, REST /stats); any write
        invalidates immediately so numbers stay honest where it matters."""
        with self._lock:
            now = time.monotonic()
            if self._stats_cache is not None and now - self._stats_at < 1.0:
                return dict(self._stats_cache)
            total = self._con.execute("SELECT COUNT(*) FROM records WHERE deleted=0").fetchone()[0]
            tombstones = self._con.execute("SELECT COUNT(*) FROM records WHERE deleted=1").fetchone()[0]
            facts = self._con.execute("SELECT COUNT(*) FROM records WHERE kind='fact' AND deleted=0").fetchone()[0]
            invalid = self._con.execute(
                "SELECT COUNT(*) FROM records WHERE invalidated_at IS NOT NULL AND deleted=0"
            ).fetchone()[0]
            quarantined = self._con.execute("SELECT COUNT(*) FROM records WHERE quarantined=1").fetchone()[0]
            vecs = self._con.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
            dim_row = self._con.execute("SELECT dim, model FROM vectors LIMIT 1").fetchone()
            links = self._con.execute("SELECT COUNT(*) FROM links").fetchone()[0]
        st = {
            "records": total,
            "tombstones": tombstones,
            "facts": facts,
            "superseded": invalid,
            "quarantined": quarantined,
            "vectors": vecs,
            "vec_dim": dim_row[0] if dim_row else None,
            "embedding_model": dim_row[1] if dim_row else None,
            "links": links,
        }
        with self._lock:
            self._stats_cache = st
            self._stats_at = time.monotonic()
        return dict(st)

    def all_records(self, batch: int = 1000) -> list[MemoryRecord]:
        out, offset = [], 0
        while True:
            with self._lock:
                rows = self._con.execute("SELECT * FROM records ORDER BY id LIMIT ? OFFSET ?", (batch, offset)).fetchall()
            if not rows:
                break
            for r in rows:
                rec = self._row_to_record(r)
                rec.namespace = self._ns_hint
                out.append(rec)
            offset += batch
        return out

    def get_many(self, ids: list[str]) -> list[MemoryRecord]:
        """Direct id lookup: O(k log N) via PK index."""
        out: dict[str, MemoryRecord] = {}
        with self._read() as _con:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                qs = ",".join("?" * len(chunk))
                rows = _con.execute(f"SELECT * FROM records WHERE id IN ({qs})", chunk).fetchall()  # nosec B608
                for r in rows:
                    rec = self._row_to_record(r)
                    rec.namespace = self._ns_hint
                    out[rec.id] = rec
        return [out[i] for i in ids if i in out]

    def get_visible(self, ids: list[str], f: IndexFilter) -> list[MemoryRecord]:
        """get_many, keeping only the records that satisfy `f` (the Python
        twin of the SQL filter): an id taken from a record's lineage must not
        reach a packed context the filter would have kept it out of."""
        return [r for r in self.get_many(ids) if r.id not in f.exclude_ids and self._passes_filter(r, f)]

    def rowids(self, ids: list[str]) -> dict[str, int]:
        """{id: rowid} - the ingestion order; session packing orders a
        session's turns by (t_event, rowid), as session_neighbours does."""
        out: dict[str, int] = {}
        if self._closed:
            return out
        with self._read() as _con:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                qs = ",".join("?" * len(chunk))
                for r in _con.execute(f"SELECT id, rowid FROM records WHERE id IN ({qs})", chunk):  # nosec B608
                    out[r[0]] = int(r[1])
        return out

    def wipe(self) -> None:
        """Delete every row, and the watermark with them: a process that dies
        before the replay behind it left an empty index that claimed to hold
        everything, and no later open filled it."""
        with self._lock:
            if self.lexical is not None:
                self.lexical.reset()  # every row is replaced: the watermark is void
            self._note_rowid_hwm(self._con)
            # (executescript COMMITs first, so the mark is durable before the delete)
            self._con.executescript(
                "BEGIN; UPDATE meta SET v='0' WHERE k='applied_seq'; "
                "DELETE FROM vectors; DELETE FROM entities; "
                "DELETE FROM entity_segments; DELETE FROM links; DELETE FROM records; COMMIT;"
            )
            self._bump_vec_wm_locked(self._con)
            self._con.commit()
            if self.ann is not None:
                self.ann.note_reset(self._vec_wm)
            self._flat_clear_locked()
            self._vec_loaded = True
            self._vcount = (0, -1e18)
        self._ann_apply()

    def invalidate_vec_cache(self) -> None:
        """Fold-away hook after mass invalidation (compaction): next search
        reloads the full matrix from sqlite."""
        with self._lock:
            self._vec_loaded = False
            self._flat_clear_locked()

    def _flat_clear_locked(self) -> None:
        self._main_mat = np.zeros((0, 0), dtype=np.float32)
        self._main_ids = []
        self._main_pos = {}
        self._main_dead = np.zeros(0, dtype=bool)
        self._n_dead = 0
        self._ovf_ids = []
        self._ovf_vecs = []
        self._ovf_pos = {}


# Stopwords excluded from FTS terms: OR-ing them made every natural-language
# query match a huge fraction of the corpus (at 50K docs the bm25 lane alone
# cost ~155ms/query - 74% of end-to-end latency). Standard IR stopwords
# ONLY: words fitted to the synthetic test generator ("later follow ups
# agreed discussed session number notes") used to live here too, and they
# silently dropped real query words on real data.
_FTS_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have i in is it its of on or "
    "that the this to we was were will with you your do does did not no yes "
    "so if then than there their they he she his her them about into over "
    "under again further once here when where why how all any both each few "
    "more most other some such only own same too very can just should now".split()
)


# the most distinct terms a query keeps from its folded tokens (_fts_escape)
MAX_FOLDED_TERMS = 64


_CONTRACTION = re.compile(r"[^\W\d_]+['’](?:t|m|re|ve|ll|d)", re.I)


def _is_filler(tok: str, part: str) -> bool:
    """Whether `part`, the term of the punctuated token `tok`, says no more
    than a stopword: a contraction (don't, we'll) or stopwords joined by
    punctuation (and/or). A hyphen joins a real compound (in-between), and
    single letters are an abbreviation (A.I.)."""
    if tok.isalnum() or "-" not in part or part in tok.lower():
        return False
    return (_CONTRACTION.fullmatch(tok.strip(".,;:!?()[]{}'’")) is not None
            or (all(w in _FTS_STOPWORDS for w in part.split("-"))
                and any(len(w) > 1 for w in part.split("-"))))


def _fts_escape(query: str) -> str:
    """Quoted-term FTS5 expression. Recall strategy lives in search_bm25:
    this only produces clean terms (stopwords dropped, hostile chars stripped).

    A token with a non-ASCII letter or digit, or CJK punctuation, is folded
    and segmented as the index does it (textnorm.split(textnorm.fold(tok))):
    Ｇｏｏｇｌｅ is google, Москва is москва, and a CJK run becomes its
    bigrams - which match the fts `folded` column, or a term the content
    column already holds whole - while CJK punctuation separates, so
    東京、大阪 never makes the bigram 京大. Folding comes before the cleaning
    below, so a full-width ＂ that NFKC makes a quote is stripped too, and
    a bigram holds only CJK letters: nothing can reach FTS5 as syntax.
    Every other token (all ASCII text) is lowercased.

    A token with punctuation inside it is one phrase (textnorm.phrase_term):
    token.py is "token-py". It is also the parts as one word (joined_terms:
    Ph.D. is "ph-d" and "phd"), for a record without the punctuation. Its parts are not terms of their own: search_bm25
    ORs the terms and find_ids takes each hit as evidence for a delete, so
    `example` and `com` would make forget("jane@example.com") delete every
    address of that domain. A contraction (don't) or a list of stopwords
    (and/or) is as common as a stopword: it gives terms only when it is the
    whole query. So does the possessive of a stopword (that's)."""
    words = []
    folded = []  # the distinct terms that came from a folded token
    seen: set[str] = set()
    toks = query.replace('"', " ").split()
    for tok in toks:
        fold = textnorm.needs_fold(tok)
        # a folded term is not lowercased again: lower() would undo casefold
        # where they differ (Cherokee casefolds to its capitals)
        groups = textnorm.query_terms(tok) if fold else [textnorm.token_terms(tok.lower())]
        for group in groups:
            if len(toks) > 1 and group and (group[0] in _FTS_STOPWORDS or _is_filler(tok, group[0])):
                continue
            for part in group:
                if part in _FTS_STOPWORDS or part in seen:
                    continue
                seen.add(part)
                words.append(part)
                if fold:
                    folded.append(part)
    if len(folded) > MAX_FOLDED_TERMS:
        # a CJK query of N characters is N-1 bigrams: 50,000 characters were
        # 50,000 OR terms (26 s on FTS5). Keep MAX_FOLDED_TERMS of them, spread
        # over the whole query; all-ASCII terms are not capped (as before)
        drop = set(folded) - set(textnorm.spread(folded, MAX_FOLDED_TERMS))
        words = [w for w in words if w not in drop]
    return " ".join(words)


def _tie(row: sqlite3.Row) -> tuple[float, int]:
    return float(row["rank"]), int(row["t_event"])


def _lane_order(rows: list) -> list:
    """FTS5 rows in the bm25 lane's order: (-score, -t_event, content hash,
    id), fusion's tie-break. The hash is computed only inside groups of equal
    (score, t_event), where it can decide something."""
    from collections import Counter

    from memd.query.fusion import content_sha

    groups = Counter(_tie(r) for r in rows)

    def key(r: sqlite3.Row) -> tuple:
        rank, t = _tie(r)
        return (rank, -t, content_sha(r["content"] or "") if groups[(rank, t)] > 1 else "", r["id"])
    return sorted(rows, key=key)


# limits at or above this are sweeps (find_ids): answered by the exact scan
_SWEEP_LIMIT = 1024
# Vector-lane eligibility, whatever the filter's include_* flags ask: only
# live rows have vectors in the exact scan's matrix and in the sidecar, so
# every exact path (selective filters, sweeps, re-scoring) admits only them
_VEC_LIVE = ("records.deleted = 0 AND records.quarantined = 0 "
             "AND records.invalidated_at IS NULL AND records.superseded_by IS NULL")
# a record's stored vector, joined without ambiguating the unqualified
# column names _filter_where emits (vectors has an `id` column too)
_VEC_JOIN = ("JOIN (SELECT id AS _vid, vec AS _vec, dim AS _dim FROM vectors) AS _v "
             "ON _v._vid = records.id")
# scores closer than this are ties: the same stored vector scored by two
# code paths (a BLAS scan, a per-row dot) can differ in the last bits
_VEC_QUANTUM = 1e-6


def _vector_live(rec: MemoryRecord) -> bool:
    """The Python twin of _VEC_LIVE."""
    return not (rec.deleted or rec.meta.get("quarantined") or rec.time.invalidated_at is not None
                or rec.time.superseded_by is not None)


def _cosines(rows: list, q: np.ndarray) -> np.ndarray:
    """Cosine of each (rowid, vec blob, dim) row to unit `q`. float16 blobs
    of one dimension - every row since schema v2 - decode in one call."""
    dim = int(q.shape[0])
    blobs = [r[1] for r in rows]
    if all(len(b) == dim * 2 for b in blobs):
        mat = np.frombuffer(b"".join(blobs), dtype=VEC_DTYPE).reshape(-1, dim).astype(np.float32)
    else:
        mat = np.stack([_vec_from_blob(b, int(r[2])) for b, r in zip(blobs, rows)])
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    return (mat @ q) / norms


def _vector_order(hits: list[Hit]) -> list[Hit]:
    """Vector-lane hits in fusion's order: (-score, -t_event, content hash,
    id), the hash computed only inside groups of tied (score, t_event). The
    flat scan and the ANN sidecar return tied rows in the same order."""
    from collections import Counter

    from memd.query.fusion import content_sha

    def q(h: Hit) -> int:
        return round(h.score / _VEC_QUANTUM)

    groups = Counter((q(h), h.record.time.t_event) for h in hits)

    def key(h: Hit) -> tuple:
        t = h.record.time.t_event
        return (-q(h), -t, content_sha(h.record.content) if groups[(q(h), t)] > 1 else "", h.record.id)
    return sorted(hits, key=key)

"""Production readiness, the entity tables of the index: what a hard delete
takes out of them, what it reads for that, and what an upgrade repairs.

`entities` holds (entity key, record id); `entity_segments` holds (segment,
entity key), shared by every record with that key. The entity lane of a
search joins the two, so a record whose key has no segments is not found.
"""
import glob
import json
import os
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memd import Memory  # noqa: E402
from memd.core.schema import MemoryRecord  # noqa: E402
from memd.index import sqlite_index  # noqa: E402
from memd.index.sqlite_index import IndexFilter, NamespaceIndex  # noqa: E402

CFG = {"embedder": "hash", "hard_delete_deadline_ms": 10 ** 9}
KEY = "user.employer"


def _open(path, **cfg) -> Memory:
    return Memory(str(path), config=dict(CFG, **cfg), encrypt=False)


def _lane(m: Memory, token: str = "employer") -> set[str]:
    return {h.record.id for h in m.ns.index.search_by_entity_tokens([token], IndexFilter())}


def _tables(m: Memory) -> tuple[set, set]:
    con = m.ns.index._con
    return ({tuple(r) for r in con.execute("SELECT entity_key, record_id FROM entities")},
            {tuple(r) for r in con.execute("SELECT segment, entity_key FROM entity_segments")})


def _expected(m: Memory) -> tuple[set, set]:
    """The rule: what the records say, and nothing else."""
    rows = [(k, rid) for rid, keys in m.ns.index._con.execute("SELECT id, entity_keys FROM records")
            for k in json.loads(keys)]
    return set(rows), {(seg, k) for k, _ in rows for seg in k.split(".") if seg}


def _delete(m: Memory, how: str, rid: str) -> None:
    if how == "delete":
        m.delete(rid, hard=True)
    elif how == "delete_many":
        m.delete_many([rid], hard=True)
    elif how == "batch":
        m.ns.index.apply_ops_batch([{"op": "hard_delete", "id": rid}])
    else:
        m.delete(rid, hard=True)
        time.sleep(0.05)
        assert m.compact(force=True) is not None


@pytest.mark.parametrize("how", ["delete", "delete_many", "purge", "batch"])
def test_a_hard_delete_keeps_the_segments_that_other_records_use(tmp_path, how):
    m = _open(tmp_path / "d", **({"hard_delete_deadline_ms": 10} if how == "purge" else {}))
    try:
        # (another user's fact: the delete of one user must not cost another)
        gone = m.remember("Alice works at Initech", entity_keys=[KEY, "user.old"], user_id="u2")
        kept = m.remember("Alice was hired by Globex", entity_keys=[KEY], user_id="u1")
        ask = lambda: {i.id for i in m.search("employer", user_id="u1").items}  # noqa: E731
        assert _lane(m) == {gone, kept} and kept in ask()
        _delete(m, how, gone)
        assert _lane(m) == {kept}
        assert ask() == {kept}
        assert _lane(m, "old") == set()
        # and nothing of a key that no record has any more
        assert _tables(m) == _expected(m) == ({(KEY, kept)}, {("user", KEY), ("employer", KEY)})
        _delete(m, how, kept)
        assert _tables(m) == (set(), set())
    finally:
        m.close()


def test_the_last_records_of_a_key_deleted_in_one_batch(tmp_path):
    m = _open(tmp_path / "d")
    try:
        ids = [m.remember(f"fact {i}", entity_keys=["user.a", f"user.k{i}"]) for i in range(6)]
        m.delete_many(ids[:5], hard=True)
        assert _tables(m) == _expected(m)
        assert _lane(m, "user") == {ids[5]}
        m.delete_many(ids, hard=True)      # five of them are gone already
        assert _tables(m) == (set(), set())
    finally:
        m.close()


def test_an_overwrite_keeps_the_entity_tables_exact(tmp_path):
    """The segments of a key that an overwrite took from its last record
    stayed, and no later hard delete removed them: a purge left the key."""
    m = _open(tmp_path / "d")
    try:
        ns = m.ns
        def put(*recs):  # noqa: E306
            ns.append([MemoryRecord.create(ns.namespace, "fact", f"fact {rid}", entity_keys=keys, record_id=rid)
                       for rid, keys in recs])
        put(("A", ["user.a", "user.shared"]), ("B", ["user.shared"]))
        put(("A", ["user.b"]))
        assert _tables(m) == _expected(m)
        put(("A", ["user.c"]), ("A", ["user.d", "user.shared"]), ("C", ["user.c"]))   # twice in one batch
        assert _tables(m) == _expected(m)
        assert _lane(m, "shared") == {"A", "B"}
        ns.index.hard_delete("A")
        assert _tables(m) == _expected(m) == ({("user.shared", "B"), ("user.c", "C")}, {
            ("user", "user.shared"), ("shared", "user.shared"), ("user", "user.c"), ("c", "user.c")})
    finally:
        m.close()


@pytest.mark.parametrize("call", ["hard_delete", "batch", "overwrite"])
def test_a_hard_delete_does_not_read_the_entity_tables_in_full(tmp_path, call):
    m = _open(tmp_path / "d")
    try:
        ns, index = m.ns, m.ns.index

        def add(lo, hi):
            ns.append([MemoryRecord.create(ns.namespace, "fact", f"fact {i}", record_id=f"R{i}",
                                           entity_keys=["user.all", f"user.k{i}"]) for i in range(lo, hi)])

        def steps(rid):
            n = [0]
            # The lock: sqlite3 keeps the GIL while it waits for the connection,
            # and the embedding thread can have the connection and wait for the GIL.
            with index._lock:
                index._con.set_progress_handler(lambda: n.__setitem__(0, n[0] + 1), 100)
            try:
                if call == "hard_delete":
                    ns.index.hard_delete(rid)
                elif call == "batch":
                    ns.index.apply_ops_batch([{"op": "hard_delete", "id": rid}])
                else:
                    ns.index.upsert(MemoryRecord.create(ns.namespace, "fact", "new", record_id=rid,
                                                        entity_keys=["user.new"]))
            finally:
                with index._lock:
                    index._con.set_progress_handler(None, 0)
            return n[0]

        add(0, 5)
        small = steps("R1")
        add(5, 3000)
        assert steps("R2") <= small + 5
        assert _tables(m) == _expected(m)
    finally:
        m.close()


def _damage(path: str, version: str, stale: bool = False) -> None:
    """What the hard delete of an older version left."""
    con = sqlite3.connect(path)
    try:
        con.execute("DELETE FROM entity_segments WHERE entity_key=?", (KEY,))
        if stale:
            con.execute("INSERT INTO entity_segments VALUES('secret', 'user.secret')")
        con.execute("UPDATE meta SET v=? WHERE k='schema_version'", (version,))
        con.commit()
    finally:
        con.close()


@pytest.mark.parametrize("version", ["2", "3"])
def test_the_upgrade_repairs_lost_segments(tmp_path, version):
    m = _open(tmp_path / "d")
    rid = m.remember("Alice was hired by Globex", entity_keys=[KEY])
    m.remember("Alice likes tea", entity_keys=["user.drink"])
    path = m.ns.index.path
    m.close()
    _damage(path, version, stale=True)
    m = _open(tmp_path / "d")
    try:
        assert _lane(m) == {rid}
        assert _tables(m) == _expected(m)
    finally:
        m.close()


def test_an_open_after_an_older_version_wrote_repairs_lost_segments(tmp_path):
    """0.5.2 leaves the schema version as it is, and stamps its lineage alone
    at its open. It moves applied_seq only if it ends cleanly."""
    m = _open(tmp_path / "d")
    rid = m.remember("Alice was hired by Globex", entity_keys=[KEY])
    path = m.ns.index.path
    m.close()
    _damage(path, str(sqlite_index.SCHEMA_VERSION), stale=True)
    con = sqlite3.connect(path)
    con.execute("UPDATE meta SET v='of-0.5.2' WHERE k='lineage'")
    con.commit()
    con.close()
    manifest = glob.glob(str(tmp_path / "d/**/manifest*"), recursive=True)[0]
    with open(manifest) as f:
        said = json.load(f)
    with open(manifest, "w") as f:
        json.dump({**said, "lineage": "of-0.5.2"}, f)
    m = _open(tmp_path / "d")
    try:
        assert _lane(m) == {rid}
        assert _tables(m) == _expected(m)
    finally:
        m.close()


def test_rebuild_index_repairs_lost_segments(tmp_path):
    """A 0.5.2 that ran again after the upgrade (a rollback) leaves the
    schema version as it is. If no open saw that, this repairs it."""
    m = _open(tmp_path / "d")
    rid = m.remember("Alice was hired by Globex", entity_keys=[KEY])
    path = m.ns.index.path
    m.close()
    _damage(path, "4")
    m = _open(tmp_path / "d")
    try:
        m.ns.rebuild_index()
        assert _lane(m) == {rid}
        assert _tables(m) == _expected(m)
    finally:
        m.close()


def test_a_row_dropped_at_open_keeps_the_segments_of_the_others(tmp_path):
    """(the third caller: rows with a time that is not one, see
    NamespaceIndex._drop_bad_times)"""
    path = str(tmp_path / "index.sqlite")
    idx = NamespaceIndex(path)
    for rid in ("bad", "good"):
        idx.upsert(MemoryRecord.create("n", "fact", rid, record_id=rid, entity_keys=[KEY]))
    idx.close()
    con = sqlite3.connect(path)
    con.execute("UPDATE records SET t_event='2024-01-01' WHERE id='bad'")
    con.execute("DELETE FROM meta WHERE k='folded_hwm'")
    con.commit()
    con.close()
    idx = NamespaceIndex(path)
    try:
        assert [r for r, _ in idx.left_out] == ["bad"]
        assert [h.record.id for h in idx.search_by_entity_tokens(["employer"], IndexFilter())] == ["good"]
    finally:
        idx.close()

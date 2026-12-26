"""What a power cut leaves, one state at a time (test_power_loss.py finds
such states in recorded runs; here each is built by hand).

A sector that no fsync covered reads as zeros, or the file ends before it,
and a directory entry that no directory fsync covered is not there. What was
acknowledged must be served from such a store, and what was not must be gone
as a whole.
"""
import glob
import json
import os
import random
import re
import shutil
import sqlite3
import sys

import pytest

from memd import Memory
from memd.core.schema import Kind, MemoryRecord, now_ms, records_to_jsonl
from memd.index.sqlite_index import IndexFilter
from memd.storage import crypto, engine as engine_mod, objectstore
from memd.storage.audit import AuditLog
from memd.storage.crypto import KeyCustodyError, LocalKeyEnvelope, NullKeyEnvelope
from memd.storage.engine import StorageEngine
from memd.storage.objectstore import LocalObjectStore, ObjectStore

BOTH = pytest.mark.parametrize("enc", [False, True], ids=["plain", "encrypted"])


def rec(content: str) -> MemoryRecord:
    return MemoryRecord.create(namespace="n", kind=Kind.RAW_EVENT, content=content)


def opened(root, enc: bool) -> StorageEngine:
    env = LocalKeyEnvelope(os.path.join(root, "keys")) if enc else NullKeyEnvelope()
    return StorageEngine(os.path.join(root, "store"), envelope=env)


def delete(ns, recs: list[MemoryRecord]) -> None:
    ns.append_ops([{"op": "tombstone", "id": r.id, "at": now_ms()} for r in recs])
    for r in recs:
        ns.index.tombstone(r.id, now_ms())


def cut(e: StorageEngine, root, tmp_path, *, cache: bool = False) -> str:
    """The files as they are now, under a new root; the engine then closes."""
    dst = str(tmp_path / "cut")
    shutil.copytree(root, dst, ignore=None if cache else shutil.ignore_patterns("_cache"))
    for p in glob.glob(dst + "/**/.owner", recursive=True):
        os.unlink(p)
    e.close()
    return dst


def zero(path: str, start: int, stop: int | None = None) -> None:
    with open(path, "r+b") as f:
        stop = f.seek(0, 2) if stop is None else stop
        f.seek(start)
        f.write(bytes(stop - start))


def served(root, enc: bool) -> list[str]:
    e = opened(root, enc)
    try:
        ns = e.namespace("n")
        recs = ns.export_records()[0]
        assert len(ns.index.get_many([r.id for r in recs])) == len(recs)
        return sorted(r.content[:4] for r in recs)
    finally:
        e.close()


def frames(path: str) -> list[tuple[int, int]]:
    with open(path, "rb") as f:
        data, out, i = f.read(), [], 0
    while i < len(data):
        end = i + 4 + int.from_bytes(data[i:i + 4], "big")
        out.append((i, end))
        i = end
    return out


def written(tmp_path, enc: bool, texts=("aaaa", "bbbb", "cccc")):
    root = str(tmp_path / "d")
    e = opened(root, enc)
    ns = e.namespace("n")
    for t in texts:
        ns.append([rec(t + " text" * 400)])
    return root, e, ns


def in_order(ns):
    """The records by content: ids of one millisecond have no fixed order."""
    return sorted(ns.export_records()[0], key=lambda r: r.content)


# ------------------------------------------------------------------ the WAL

@BOTH
@pytest.mark.parametrize("hole", ["whole", "end", "middle"])
def test_a_zero_filled_wal_tail_costs_only_the_unacknowledged_write(enc, hole, tmp_path):
    root, e, _ = written(tmp_path, enc)
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    a, b = frames(wal)[-1]
    sector = (a // 512 + 1) * 512
    zero(wal, *{"whole": (a, b), "end": (b // 512 * 512, b), "middle": (sector, sector + 512)}[hole])
    assert served(d, enc) == ["aaaa", "bbbb"]
    e = opened(d, enc)
    e.namespace("n").append([rec("dddd")])
    e.close()
    assert served(d, enc) == ["aaaa", "bbbb", "dddd"]


@BOTH
def test_a_hole_below_an_fsynced_offset_is_damage(enc, tmp_path):
    """The next frame was stamped after the fsync of this one: what the hole
    held was acknowledged, and memd must say so and not cut it off."""
    root, e, _ = written(tmp_path, enc)
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    sector = (frames(wal)[1][0] // 512 + 1) * 512
    zero(wal, sector, sector + 512)
    size = os.path.getsize(wal)
    with pytest.raises(KeyCustodyError):
        served(d, enc)
    assert os.path.getsize(wal) == size


@BOTH
def test_a_hole_before_a_frame_of_an_older_build_is_damage(enc, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, "_wal_stamp_synced", lambda stamped, _synced: stamped)
    root, e, _ = written(tmp_path, enc)
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    sector = (frames(wal)[1][0] // 512 + 1) * 512
    zero(wal, sector, sector + 512)
    with pytest.raises(KeyCustodyError):
        served(d, enc)


# ------------------------------------------------------------------ the ops log

@BOTH
@pytest.mark.parametrize("how", ["short", "hole", "behind"])
def test_a_torn_delete_of_many_records_is_not_half_applied(enc, how, tmp_path):
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(20)]
    ns.append(recs)
    delete(ns, recs[:15])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    fr = frames(ops)
    assert len(fr) == 15
    if how == "short":
        os.truncate(ops, fr[9][1] + 30)   # ends inside the eleventh op
    elif how == "behind":
        os.truncate(ops, fr[9][1] + 2)   # ends inside its length
    else:
        zero(ops, 512, 1024)
    assert len(served(d, enc)) == 20


@BOTH
@pytest.mark.parametrize("hard", [False, True], ids=["soft", "hard"])
@pytest.mark.parametrize("cache", [False, True], ids=["no-cache", "cache"])
@pytest.mark.parametrize("clean", [False, True], ids=["killed", "closed"])
def test_the_recovery_from_a_damaged_last_op_costs_only_that_op(enc, hard, cache, clean, tmp_path, caplog):
    """SECURITY.md: remove exactly the frame that the message names. What is
    left of the batch looks like one that a cut between two ops ended, and
    its deletes were acknowledged: they stay, also after later cuts."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(12)]
    ns.append(recs)
    if hard:   # (as the facade logs them, the purge not due)
        ns.append_ops([op for r in recs[:6] for op in (
            {"op": "tombstone", "id": r.id, "at": now_ms()},
            {"op": "hard_delete", "id": r.id, "deadline": now_ms() + 10**9})])
    else:
        delete(ns, recs[:6])
    if clean:
        e.close()
        d = root
        if not cache:
            shutil.rmtree(f"{d}/store/_cache")
    else:
        d = cut(e, root, tmp_path, cache=cache)
    ops = f"{d}/store/ns/n/ops"
    a, b = frames(ops)[-1]
    flip(ops, (a + 4 + b) // 2)
    refused(d, enc, ops)
    with open(ops, "rb") as f:
        data = f.read()
    with open(ops, "wb") as f:
        f.write(data[:a] + data[b:])
    want = [f"r{i:03d}" for i in range(6 if hard else 5, 12)]
    e = opened(d, enc)
    ns = e.namespace("n")
    assert "is not complete" in caplog.text
    assert sorted(r.content for r in ns.export_records()[0]) == want
    again = str(tmp_path / "again")
    os.mkdir(again)
    d = cut(e, d, tmp_path / "again", cache=cache)   # killed: no clean close speaks for the log
    caplog.clear()
    assert served(d, enc) == want
    assert "is not complete" not in caplog.text   # (said once)
    e = opened(d, enc)
    ns = e.namespace("n")
    start = os.path.getsize(f"{d}/store/ns/n/ops")
    delete(ns, recs[8:11])
    os.mkdir(tmp_path / "torn")
    d = cut(e, d, tmp_path / "torn", cache=cache)
    os.truncate(f"{d}/store/ns/n/ops", start + 40)   # a torn delete behind it goes alone
    assert served(d, enc) == want
    assert served(d, enc) == want


def test_a_power_cut_while_a_shortened_batch_is_closed_off_costs_nothing(tmp_path, monkeypatch):
    root, e, ns = written(tmp_path, False, texts=())
    recs = [rec(f"r{i:03d}") for i in range(12)]
    ns.append(recs)
    delete(ns, recs[:6])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    os.truncate(ops, frames(ops)[4][1])
    size, seen = os.path.getsize(ops), []
    real = objectstore.os.replace

    def replace(src, dst):
        if dst.endswith("/ops"):
            seen.append(os.path.getsize(ops))
        return real(src, dst)
    monkeypatch.setattr(objectstore.os, "replace", replace)
    assert len(served(d, False)) == 7
    assert seen == [size]   # (replaced as a whole: no torn append behind the batch)


# ------------------------------------------------------------------ the index

def test_a_damaged_index_file_is_rebuilt(tmp_path):
    root, e, _ = written(tmp_path, False)
    d = cut(e, root, tmp_path, cache=True)
    db = glob.glob(d + "/store/_cache/*.sqlite")[0]
    for s in ("-wal", "-shm"):
        if os.path.exists(db + s):
            os.unlink(db + s)
    with open(db, "wb") as f:
        f.write(b"SQLite format 3\0" + b"\x55" * 20000)
    assert served(d, False) == ["aaaa", "bbbb", "cccc"]


def test_an_index_row_that_the_log_lost_is_removed(tmp_path):
    """The index can persist a write whose frame the power cut took. It was
    served, and export did not have it; and a retry must not find it."""
    root = str(tmp_path / "d")
    e = opened(root, False)
    e.namespace("n").append([rec("aaaa")])
    e.close()   # stamps the watermark
    e = opened(root, False)
    ns = e.namespace("n")
    keep = os.path.getsize(f"{root}/store/ns/n/wal") if os.path.exists(f"{root}/store/ns/n/wal") else 0
    lost = rec("bbbb")
    ns.append([lost])
    ns.index.flush()
    d = cut(e, root, tmp_path, cache=True)
    os.truncate(f"{d}/store/ns/n/wal", keep)
    e = opened(d, False)
    ns = e.namespace("n")
    try:
        assert ns.index.get_by_id(lost.id, include_deleted=True) is None
        assert [r.content for r in ns.export_records()[0]] == ["aaaa"]
        assert lost.id not in ns.index.known_ids([lost.id])
    finally:
        e.close()


# ------------------------------------------------------------------ folds

@pytest.mark.parametrize("fold", ["rotate", "compact"])
def test_the_commit_of_a_fold_covers_both_logs(fold, tmp_path, monkeypatch):
    """The unlinks behind the commit reach the disk in any order: with the
    WAL back and the ops log gone, the acknowledged delete was undone."""
    root, e, ns = written(tmp_path, False, texts=())
    a, b = rec("aaaa"), rec("bbbb")
    ns.append([a, b])
    delete(ns, [a])
    real, taken = ns._drop_log, []

    def drop(key, bound):
        if not taken:   # the commit is on the disk, no unlink is
            taken.append(shutil.copytree(root, str(tmp_path / "cut"), ignore=shutil.ignore_patterns("_cache")))
        return real(key, bound)
    monkeypatch.setattr(ns, "_drop_log", drop)
    getattr(ns, fold)()
    e.close()
    d = taken[0]
    os.unlink(f"{d}/store/ns/n/ops")
    for p in glob.glob(d + "/**/.owner", recursive=True):
        os.unlink(p)
    assert os.path.getsize(f"{d}/store/ns/n/wal")
    e = opened(d, False)
    try:
        ns = e.namespace("n")
        assert ns.index.get_by_id(a.id) is None or ns.index.get_by_id(a.id, include_deleted=True).deleted
        assert ns.index.get_by_id(b.id) is not None
    finally:
        e.close()


# ------------------------------------------------------------------ the audit ledger

def ledger(tmp_path, enc: bool, rotate: int | None = None):
    root = str(tmp_path / "l")
    env = LocalKeyEnvelope(root + "/keys") if enc else None
    store = LocalObjectStore(root + "/store")
    if env is not None:
        env.encrypt("n", b"x")
    return store, env, lambda: AuditLog(store, "ns/n/audit", env, rotate_bytes=rotate)


@BOTH
@pytest.mark.parametrize("how", ["short", "hole"])
def test_a_torn_audit_entry_does_not_break_the_chain(enc, how, tmp_path):
    store, _env, log = ledger(tmp_path, enc)
    one = log()
    for i in range(3):
        one.append("u", "add", f"t{i}")
    with open(store._path("ns/n/audit.state"), "rb") as f:
        sidecar = f.read()
    path = store._path("ns/n/audit")
    good = os.path.getsize(path)
    one.append("u", "add", "torn", {"x": "y" * 1500})
    if how == "short":
        os.truncate(path, good + 700)
    else:
        start = (good // 512 + 1) * 512
        zero(path, start, start + 512)
    with open(store._path("ns/n/audit.state"), "wb") as f:
        f.write(sidecar)
    log().append("u", "add", "after")
    assert log().verify()
    assert [x["target"] for x in log().read()] == ["t0", "t1", "t2", "after"]


def test_a_stale_sidecar_does_not_overwrite_a_sealed_segment(tmp_path):
    store, _env, log = ledger(tmp_path, False, rotate=400)
    one = log()
    one.append("u", "add", "t0")
    with open(store._path("ns/n/audit.state"), "rb") as f:
        sidecar = f.read()
    n = 1
    while not store.list("ns/n/audit.0"):
        one.append("u", "add", f"t{n}")
        n += 1
    with open(store._path("ns/n/audit.state"), "wb") as f:   # (it is never fsynced)
        f.write(sidecar)
    two = log()
    for i in range(n, n + 6):
        two.append("u", "add", f"t{i}")
    assert log().verify()
    assert [x["target"] for x in log().read()] == [f"t{i}" for i in range(n + 6)]


@pytest.mark.parametrize("stale", [False, True], ids=["sidecar", "stale-sidecar"])
def test_a_pruned_audit_segment_that_comes_back_is_not_read(stale, tmp_path, monkeypatch):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 2)
    store, _env, log = ledger(tmp_path, False, rotate=400)
    one = log()
    first = store._path("ns/n/audit.00000")
    # (only the last delete can be undone: the next rotation makes it final)
    n, saved = 0, None
    while saved is None or os.path.exists(first):
        one.append("u", "add", f"t{n}")
        n += 1
        if os.path.exists(first):
            with open(first, "rb") as f:
                saved = f.read()
        assert n < 200
    with open(first, "wb") as f:
        f.write(saved)
    if stale:
        os.unlink(store._path("ns/n/audit.state"))
    log().append("u", "add", "after")
    assert log().verify()
    assert log().read()[-1]["target"] == "after"


# ------------------------------------------------------------------ directories

@pytest.fixture
def synced(monkeypatch):
    """The directories fsynced so far."""
    out: list[str] = []
    name = "sync_dir" if hasattr(objectstore, "sync_dir") else "_fsync_dir"
    real = getattr(objectstore, name)

    def sync(path):
        out.append(os.path.realpath(path))
        real(path)
    for mod in (objectstore, engine_mod, crypto):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, sync)
    return out


def test_the_data_root_and_the_keys_directory_are_durable(tmp_path, synced):
    root = tmp_path / "new" / "root"
    m = Memory(str(root), encrypt=True, config={"embedder": "hash"})
    try:
        m.add("aaaa", user_id="u")
        assert str(tmp_path) in synced and str(tmp_path / "new") in synced
        assert str(root) in synced, "the entry of keys/"
    finally:
        m.close()


def test_a_destroyed_namespace_stays_destroyed(tmp_path, synced):
    m = Memory(str(tmp_path / "d"), encrypt=True, config={"embedder": "hash"})
    try:
        m.add("aaaa", user_id="u", namespace="gone")
        synced.clear()
        m.engine.destroy_namespace("gone")
        assert str(tmp_path / "d" / "store" / "ns") in synced
        assert str(tmp_path / "d" / "store" / "_cache") in synced
    finally:
        m.close()


# ------------------------------------------------------------------ what is no torn write

@BOTH
def test_rows_that_an_older_build_wrote_stay_in_the_index(enc, tmp_path):
    """An older build moves applied_seq, and not the rowid mark beside it."""
    root, e, _ = written(tmp_path, enc)
    e.close()
    e = opened(root, enc)
    ns = e.namespace("n")
    mark = ns.index.get_meta("applied_rowid")
    ns.append([rec("dddd")])
    e.close()
    db = glob.glob(root + "/store/_cache/*.sqlite")[0]
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET v=? WHERE k='applied_rowid'", (mark,))
    con.commit()
    con.close()
    assert served(root, enc) == ["aaaa", "bbbb", "cccc", "dddd"]


def test_a_healthy_audit_entry_that_looks_torn_is_kept(tmp_path, monkeypatch):
    """It ends one byte into a sector, and that byte is zero."""
    store, env, log = ledger(tmp_path, True)
    path = store._path("ns/n/audit")
    one = log()
    one.append("u", "add", "t0", {"x": ""})
    size = os.path.getsize(path)
    one.append("u", "add", "t1", {"x": ""})
    real = type(env).encrypt

    def zero_at_the_end(self, ns, data):
        while True:
            blob = real(self, ns, data)
            if blob[-1] == 0:
                return blob
    monkeypatch.setattr(type(env), "encrypt", zero_at_the_end)
    n = 2
    while os.path.getsize(path) % 512 != 1:
        now = os.path.getsize(path)
        one.append("u", "add", f"t{n}", {"x": "y" * ((1 - (2 * now - size)) % 512)})
        size, n = now, n + 1
        assert n < 40
    monkeypatch.setattr(type(env), "encrypt", real)
    for i in range(n, n + 4):
        one.append("u", "add", f"t{i}")
    want = [f"t{i}" for i in range(n + 4)]
    os.unlink(store._path("ns/n/audit.state"))
    log().append("u", "add", "after")
    assert log().verify()
    assert [x["target"] for x in log().read()] == [*want, "after"]


@BOTH
def test_a_hole_in_the_audit_ledger_below_an_fsynced_offset_is_damage(enc, tmp_path):
    """The entries behind it were sealed after the fsync that covered it."""
    store, _env, log = ledger(tmp_path, enc)
    one = log()
    for i in range(6):
        one.append("u", "add", f"t{i}", {"x": "y" * 700})
    path = store._path("ns/n/audit")
    size = os.path.getsize(path)
    zero(path, 1024, 1536)
    os.unlink(store._path("ns/n/audit.state"))
    log().append("u", "add", "after")
    assert os.path.getsize(path) > size
    assert not log().verify()
    assert log().read()[-1]["target"] == "after"


@BOTH
@pytest.mark.parametrize("sidecar", ["missing", "stale"])
def test_an_audit_segment_that_somebody_took_is_reported(enc, sidecar, tmp_path):
    store, _env, log = ledger(tmp_path, enc, rotate=900)
    one, n, old = log(), 0, None
    while not store.list("ns/n/audit.00003"):
        one.append("u", "add", f"t{n}", {"x": "y" * 100})
        n += 1
        if old is None:
            with open(store._path("ns/n/audit.state"), "rb") as f:
                old = f.read()
    assert log().verify()
    os.unlink(store._path("ns/n/audit.00001"))
    os.unlink(store._path("ns/n/audit.state"))
    if sidecar == "stale":
        with open(store._path("ns/n/audit.state"), "wb") as f:
            f.write(old)
    assert not log().verify()
    assert not log().verify()   # (nor does the healed sidecar hide it)
    assert "t0" in [x["target"] for x in log().read()]


@BOTH
def test_a_sidecar_from_before_a_rotation_does_not_vouch_for_the_new_ledger(enc, tmp_path):
    store, _env, log = ledger(tmp_path, enc, rotate=2500)
    state = store._path("ns/n/audit.state")
    one, n, old = log(), 0, b""
    while not store.list("ns/n/audit.0"):
        if n:
            with open(state, "rb") as f:
                old = f.read()
        one.append("u", "add", f"t{n}", {"x": "y" * 300})
        n += 1
    one.append("u", "add", "torn", {"x": "y" * 1500})
    zero(store._path("ns/n/audit"), 512, 1024)
    with open(state, "wb") as f:
        f.write(old)
    log().append("u", "add", "after")
    assert log().verify()
    assert [x["target"] for x in log().read()] == [*(f"t{i}" for i in range(n)), "after"]


@pytest.mark.parametrize("lost", ["commit", "state", "sqlite"])
def test_a_tantivy_index_older_or_newer_than_its_state_is_rebuilt(lost, tmp_path):
    """The state file, tantivy's meta.json and SQLite reach the disk each on
    its own. With a newer state beside an older commit, the records between
    the two were in no search, at this open and at every later one."""
    pytest.importorskip("tantivy")
    root = str(tmp_path / "d")
    cfg = {"embedder": "hash", "lexical_backend": "tantivy", "forwarding": "off"}
    cache = root + "/store/_cache"
    part = {"commit": "default.tantivy/meta.json", "state": "default.tantivy/memd-lexical.json",
            "sqlite": "default.sqlite"}[lost]

    def session(word):
        m = Memory(root, encrypt=False, config=cfg)
        try:
            m.add(f"{word} kept", user_id="u")
            assert m.ns.index.lexical.drain()
        finally:
            m.close()
    session("alpha")
    old = str(tmp_path / "old")
    shutil.copytree(cache, old)
    session("bravo")
    if lost == "commit":   # (the segments that it names are deleted late)
        shutil.copytree(old, cache, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.sqlite*", "memd-lexical.json", ".managed.json"))
    else:
        shutil.copy(f"{old}/{part}", f"{cache}/{part}")
    for _ in range(2):
        m = Memory(root, encrypt=False, config=cfg)
        try:
            for word in ("alpha", "bravo"):
                assert [h.record.content for h in m.ns.index.search_bm25(word, IndexFilter(), limit=5)] \
                    == [f"{word} kept"]
            assert m.ns.index.lexical.drain()
            for word in ("alpha", "bravo"):
                assert m.ns.index.search_bm25(word, IndexFilter(), limit=5), word
        finally:
            m.close()


def test_a_large_batch_without_its_first_sector_does_not_hold_up_the_open(tmp_path, monkeypatch):
    """The length of the frame is lost, and a frame can start at any offset
    behind it: each look must not decrypt all that follows."""
    root = str(tmp_path / "d")
    e = opened(root, True)
    ns = e.namespace("n")
    ns.wal_rotate_bytes = 1 << 40
    ns.append([rec("aaaa")])
    ns.append([rec(f"bbbb{i} " + "lorem ipsum " * 300) for i in range(1000)])
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    a, _b = frames(wal)[-1]
    size = os.path.getsize(wal)
    zero(wal, a, (a // 512 + 1) * 512)
    read, real = [0], LocalKeyEnvelope.decrypt

    def decrypt(self, ns, blob):
        read[0] += len(blob)
        return real(self, ns, blob)
    monkeypatch.setattr(LocalKeyEnvelope, "decrypt", decrypt)
    assert served(d, True) == ["aaaa"]
    assert read[0] < 10 * size, f"{read[0] / size:.0f} times the size of the log was decrypted"


def test_a_dropped_group_commit_is_logged_with_what_it_held(tmp_path, caplog):
    root, e, ns = written(tmp_path, True, texts=("aaaa",))
    synced = ns._log_synced()
    ns._log_synced = lambda: synced   # (three writers whose frames wait for one fsync)
    for t in ("bbbb", "cccc", "dddd"):
        ns.append([rec(t + " text" * 400)])
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    sector = (frames(wal)[1][0] // 512 + 1) * 512
    zero(wal, sector, sector + 512)
    with caplog.at_level("WARNING"):
        assert served(d, True) == ["aaaa"]
    assert "2 complete frame(s)" in caplog.text


# ------------------------------------------------------------------ what older builds and other keys leave

def in_index(ns) -> int:
    return len(ns.index.get_many([r.id for r in ns.export_records()[0]]))


@BOTH
@pytest.mark.parametrize("folded", [False, True], ids=["wal", "segment"])
def test_an_index_that_an_older_build_rebuilt_is_not_emptied(enc, folded, tmp_path):
    """Its rebuild puts every row above the rowid mark, and stamps the same
    watermark: no event was written."""
    root, e, ns = written(tmp_path, enc)
    if folded:
        ns.rotate()
    e.close()
    e = opened(root, enc)
    ns = e.namespace("n")
    marks = {k: ns.index.get_meta(k) for k in ("applied_seq", "applied_rowid")}
    ns.rebuild_index()
    e.close()
    con = sqlite3.connect(glob.glob(root + "/store/_cache/*.sqlite")[0])
    con.executemany("UPDATE meta SET v=? WHERE k=?", [(v, k) for k, v in marks.items()])
    con.commit()
    con.close()
    for _ in range(2):
        assert served(root, enc) == ["aaaa", "bbbb", "cccc"]


def test_a_rebuild_that_was_interrupted_is_done_at_the_next_open(tmp_path, monkeypatch):
    root, e, _ = written(tmp_path, False)
    e.close()
    e = opened(root, False)
    ns = e.namespace("n")
    taken = []
    monkeypatch.setattr(ns, "_replay_into_index",
                        lambda *a, **k: taken.append(cut(e, root, tmp_path, cache=True)))
    with pytest.raises(Exception):   # (cut() closed the engine: the process is gone)
        ns.rebuild_index()
    monkeypatch.undo()
    assert served(taken[0], False) == ["aaaa", "bbbb", "cccc"]


@pytest.mark.parametrize("opener", ["another key", "encryption off"])
@pytest.mark.parametrize("log", ["wal", "ops"])
def test_a_healthy_frame_that_looks_torn_is_not_cut_without_its_key(log, opener, tmp_path, monkeypatch):
    """Its last byte is alone in a sector, and zero. No manifest has a key
    check yet: the first session was killed."""
    real = LocalKeyEnvelope.encrypt

    def zero_at_the_end(self, ns, data):
        while True:
            blob = real(self, ns, data)
            if blob[-1] == 0:
                return blob
    root = str(tmp_path / "d")
    path = f"{root}/store/ns/n/{log}"
    monkeypatch.setattr(LocalKeyEnvelope, "encrypt", zero_at_the_end)
    pad = 0
    for _ in range(4):   # (the length of an id or a time does not change)
        shutil.rmtree(root, ignore_errors=True)
        e = opened(root, True)
        ns = e.namespace("n")
        if log == "wal":
            ns.append([rec("aaaa" + "y" * pad)])
        else:
            ns.append_ops([{"op": "tombstone", "id": "x" * (pad + 1), "at": now_ms()}])
        size = os.path.getsize(path)
        if size % 512 == 1:
            break
        pad += (1 - size) % 512
        e.close()
    assert size % 512 == 1
    monkeypatch.setattr(LocalKeyEnvelope, "encrypt", real)
    d = cut(e, root, tmp_path)
    shutil.rmtree(d + "/keys")
    if opener == "another key":
        LocalKeyEnvelope(d + "/keys").encrypt("n", b"x")
    with pytest.raises(KeyCustodyError):
        served(d, opener == "another key")
    assert os.path.getsize(f"{d}/store/ns/n/{log}") == size


@BOTH
def test_a_damaged_short_op_is_not_taken_for_a_torn_one(enc, tmp_path):
    """The three bytes of its length prefix that end a sector are zero in
    every frame shorter than 256 bytes."""
    root, e, ns = written(tmp_path, enc)
    path = f"{root}/store/ns/n/ops"

    def op(n: int) -> int:
        ns.append_ops([{"op": "tombstone", "id": "x" * n, "at": now_ms()}])
        return os.path.getsize(path)
    op(1)   # (then the offsets in the ops have three digits)
    one = op(1)
    size = op(1)
    pad = (509 - size - (size - one)) % 512 + 1
    size = op(pad)
    assert size % 512 == 509
    end = op(26)
    assert end - size < 256
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    with open(ops, "r+b") as f:
        f.seek((size + end) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ (1 if enc else 0x80)]))
    with pytest.raises(KeyCustodyError):
        served(d, enc)
    assert os.path.getsize(ops) == end


def test_a_ledger_from_before_encryption_was_on_keeps_its_encrypted_entries(tmp_path):
    store, env, encrypted = ledger(tmp_path, True)
    plain = AuditLog(store, "ns/n/audit", None)
    for i in range(3):
        plain.append("u", "add", f"p{i}")
    log = encrypted()
    for i in range(6):
        log.append("u", "add", f"e{i}")
    path = store._path("ns/n/audit")
    with open(path, "rb") as f:
        before = f.read()
    os.unlink(store._path("ns/n/audit.state"))
    encrypted().append("u", "add", "after")
    with open(path, "rb") as f:
        assert f.read().startswith(before)


def test_an_encrypted_ledger_is_not_cut_with_encryption_off(tmp_path):
    store, _env, log = ledger(tmp_path, True)
    one = log()
    for i in range(3):
        one.append("u", "add", f"t{i}")
    path = store._path("ns/n/audit")
    with open(path, "rb") as f:
        before = f.read()
    os.unlink(store._path("ns/n/audit.state"))
    AuditLog(store, "ns/n/audit", None).append("u", "add", "after")
    with open(path, "rb") as f:
        assert f.read().startswith(before)


@BOTH
@pytest.mark.parametrize("rotated", [False, True])
def test_an_emptied_audit_ledger_is_reported(enc, rotated, tmp_path):
    store, _env, log = ledger(tmp_path, enc, rotate=1500 if rotated else None)
    one, n = log(), 0
    while n < 3 or (rotated and not store.list("ns/n/audit.0")):
        one.append("u", "add", f"t{n}", {"x": "y" * 100})
        n += 1
    one.append("u", "add", "gone")
    os.truncate(store._path("ns/n/audit"), 0)
    log().append("u", "add", "after")
    assert not log().verify()
    assert not log().verify()


def test_audit_segments_that_an_older_build_numbered_from_zero_again_are_read(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store, _env, log = ledger(tmp_path, True, rotate=900)
    one, n = log(), 0
    while not store.list("ns/n/audit.00008"):
        one.append("u", "add", f"old{n}")
        n += 1
    state = store._path("ns/n/audit.state")
    os.unlink(state)
    os.truncate(store._path("ns/n/audit"), 0)
    monkeypatch.setattr(AuditLog, "_count_segments", lambda self: None)   # as 0.5.2: from the sidecar alone
    two, n = log(), 0
    while two._segments < 2:
        two.append("u", "add", f"new{n}")
        n += 1
    monkeypatch.undo()
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    os.unlink(state)
    with caplog.at_level("WARNING"):
        one = log()
    got = {x["target"] for x in one.read()}
    assert {f"new{i}" for i in range(n)} <= got
    assert not one.verify() and "not one sequence" in caplog.text


@BOTH
def test_an_entry_behind_one_that_an_older_build_cut_short_is_kept(enc, tmp_path):
    store, _env, log = ledger(tmp_path, enc)
    one = log()
    one._note_synced = lambda size: None   # (an older version's entries have no "synced")
    one._synced = None
    for i in range(3):
        one.append("u", "add", f"t{i}", {"x": "y" * 300})
    path = store._path("ns/n/audit")
    os.truncate(path, os.path.getsize(path) - 100)
    one.append("u", "add", "healthy", {"x": "y" * 300})
    with open(path, "rb") as f:
        before = f.read()
    os.unlink(store._path("ns/n/audit.state"))
    log().append("u", "add", "after")
    with open(path, "rb") as f:
        assert f.read().startswith(before)


# ------------------------------------------------------------------ what the logs prove

def flip(path: str, at: int) -> None:
    with open(path, "r+b") as f:
        f.seek(at)
        b = f.read(1)[0]
        f.seek(at)
        f.write(bytes([b ^ 0x81]))


def refused(d: str, enc: bool, log: str) -> None:
    with open(log, "rb") as f:
        before = f.read()
    for _ in range(2):
        with pytest.raises(KeyCustodyError):
            served(d, enc)
    with open(log, "rb") as f:
        assert f.read() == before


@BOTH
def test_a_hole_over_acknowledged_deletes_and_the_head_of_a_batch_is_damage(enc, tmp_path):
    """The rest of the batch says where its append began: behind the hole's
    start. What is before that had an fsync of its own."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(40)]
    ns.append(recs)
    path = f"{root}/store/ns/n/ops"
    n = 0
    while n < 3:
        delete(ns, [recs[n]])
        n += 1
    assert os.path.getsize(path) < 512
    delete(ns, recs[n:n + 20])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    zero(ops, 0, 512)
    refused(d, enc, ops)


@BOTH
def test_a_batch_that_lost_its_head_goes_and_the_deletes_before_it_stay(enc, tmp_path):
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(40)]
    ns.append(recs)
    delete(ns, recs[:1])
    good = os.path.getsize(f"{root}/store/ns/n/ops")
    delete(ns, recs[1:21])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    zero(ops, good, 512)
    assert len(served(d, enc)) == 39
    assert len(served(d, enc)) == 39


@BOTH
@pytest.mark.parametrize("k", [1, 3])
def test_damaged_ops_before_a_torn_one_are_not_cut_off_with_it(enc, k, tmp_path):
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(60)]
    ns.append(recs)
    path = f"{root}/store/ns/n/ops"
    for r in recs:
        start = os.path.getsize(path) if os.path.exists(path) else 0
        delete(ns, [r])
        if start > 700 and os.path.getsize(path) // 512 > start // 512 and start % 512 < 480:
            break
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    fr = frames(ops)
    a, b = fr[-1]
    zero(ops, (a // 512 + 1) * 512, b)
    n = len(served(shutil.copytree(d, str(tmp_path / "torn")), enc))
    assert n == 60 - (len(fr) - 1)   # (the torn one alone goes)
    for i in range(k):
        x, y = fr[-2 - i]
        flip(ops, (x + 4 + y) // 2)
    refused(d, enc, ops)


@BOTH
@pytest.mark.parametrize("log", ["wal", "ops"])
def test_a_hole_that_the_last_clean_close_saw_durable_is_damage(enc, log, tmp_path):
    root, e, ns = written(tmp_path, enc)
    recs = ns.export_records()[0]
    if log == "ops":
        for r in recs:
            delete(ns, [r])
    e.close()
    path = f"{root}/store/ns/n/{log}"
    a, b = frames(path)[-1]
    start = (a // 512 + 1) * 512
    zero(path, start if start < b else a, b)
    if log == "wal" and not enc:
        # (the watermark is past the frame, and this open does not parse it)
        size = os.path.getsize(path)
        e = opened(root, enc)
        ns = e.namespace("n")
        assert len(ns.index.get_many([r.id for r in recs])) == 3
        assert len(ns.export_records()[0]) == 2
        with pytest.raises(KeyCustodyError):
            ns.compact()   # (it would delete the log)
        e.close()
        assert os.path.getsize(path) == size
        return
    refused(root, enc, path)


@BOTH
def test_an_index_that_applied_a_part_of_a_batch_is_rebuilt(enc, tmp_path):
    """An older build keeps and applies the ops of a torn delete of many
    records. When they are cut, the index must not keep them."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(10)]
    ns.append(recs)
    delete(ns, recs[:5])
    e.close()   # (the older build: all that is there is applied)
    path = f"{root}/store/ns/n/ops"
    with open(path, "rb") as f:
        kept = f.read()[:frames(path)[2][1] + 30]
    with open(path, "wb") as f:
        f.write(kept)
    con = sqlite3.connect(glob.glob(root + "/store/_cache/*.sqlite")[0])
    con.execute("DELETE FROM meta WHERE k='logs_durable'")
    con.commit()
    con.close()
    for _ in range(2):
        assert len(served(root, enc)) == 10


@BOTH
@pytest.mark.parametrize("left", [7, 1, 0])
def test_audit_entries_that_are_gone_from_the_end_are_reported(enc, left, tmp_path):
    store, _env, log = ledger(tmp_path, enc)
    one, ends = log(), [0]
    for i in range(10):
        one.append("u", "add", f"t{i}")
        ends.append(store.size("ns/n/audit"))
    os.truncate(store._path("ns/n/audit"), ends[left])
    assert not log().verify()
    assert not log().verify()   # (the open did not write over the evidence)
    log().append("u", "add", "after")
    assert not log().verify()
    assert [x["target"] for x in log().read()] == [*(f"t{i}" for i in range(left)), "after"]


def test_the_entries_of_a_ledger_that_was_plaintext_first_are_all_read(tmp_path):
    store, _env, encrypted = ledger(tmp_path, True)
    plain = AuditLog(store, "ns/n/audit", None)
    want = [f"p{i}" for i in range(3)]
    for t in want:
        plain.append("u", "add", t)
    for i in range(3):
        encrypted().append("u", "add", f"e{i}")
        want.append(f"e{i}")
    assert [x["target"] for x in encrypted().read()] == want
    assert not encrypted().verify()   # (a plaintext entry has no key behind it)


def test_a_plaintext_entry_in_an_encrypted_ledger_does_not_verify(tmp_path, monkeypatch):
    from memd.storage import audit
    monkeypatch.setattr(audit, "chain_key", lambda *_a: None)   # (a ledger from before the keyed chain)
    store, _env, log = ledger(tmp_path, True)
    log().append("u", "add", "t0")
    forged = AuditLog.__new__(AuditLog)
    forged.store, forged.key, forged.envelope, forged._tail_hash = store, "ns/n/audit", None, log()._tail_hash
    assert log().verify()
    with open(store._path("ns/n/audit"), "ab") as f:
        f.write(forged._seal("u", "add", "forged", None))
    assert not log().verify()


def test_an_open_without_a_sidecar_decrypts_the_ledger_once(tmp_path, monkeypatch):
    store, env, log = ledger(tmp_path, True)
    one = log()
    for i in range(50):
        one.append("u", "add", f"t{i}")
    os.unlink(store._path("ns/n/audit.state"))
    calls, real = [], type(env).decrypt
    monkeypatch.setattr(type(env), "decrypt", lambda self, ns, b: calls.append(1) or real(self, ns, b))
    log()
    assert len(calls) == 50


# ------------------------------------------------------------------ what an older build left

def by_an_older_build(monkeypatch) -> None:
    """Ops as 0.5.2 writes them: without "batch"."""
    real = engine_mod.json.dumps

    def dumps(obj, **kw):
        if isinstance(obj, dict) and "op" in obj and "seq" in obj:
            obj = {k: v for k, v in obj.items() if k != "batch"}
        return real(obj, **kw)
    monkeypatch.setattr(engine_mod.json, "dumps", dumps)


@BOTH
@pytest.mark.parametrize("prior", [0, 1, 2])
@pytest.mark.parametrize("torn_by", ["older", "this"])
def test_zeros_that_an_older_build_wrote_behind_do_not_block_the_open(enc, prior, torn_by, tmp_path, monkeypatch):
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(24)]
    ns.append(recs)
    path = f"{root}/store/ns/n/ops"
    with monkeypatch.context() as mp:
        if torn_by == "older":
            by_an_older_build(mp)
        for r in recs[:prior]:
            delete(ns, [r])
        start = os.path.getsize(path) if prior else 0
        delete(ns, recs[4:16])
        by_an_older_build(mp)
        for r in recs[20:23]:
            delete(ns, [r])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    zero(ops, start, 512)
    with open(ops, "rb") as f:
        before = f.read()
    n = len(served(d, enc))
    assert 24 - prior - 3 - 12 < n <= 24 - prior - 3   # (a part of the delete is lost)
    with open(ops, "rb") as f:
        assert f.read() == before
    e = opened(d, enc)
    e.namespace("n")
    reader = StorageEngine(f"{d}/store", envelope=e.envelope, read_only=True)
    assert len(reader.replica("n").export_records()[0]) == n   # (a read replica too)
    reader.close()
    e.close()
    e = opened(d, enc)
    delete(e.namespace("n"), [recs[23]])   # (and it goes on, with an op of this build behind it)
    e.close()
    assert len(served(d, enc)) == n - 1
    e = opened(d, enc)
    e.namespace("n").compact()
    e.close()
    assert len(served(d, enc)) == n - 1


@BOTH
@pytest.mark.parametrize("first", [b"\x07", b"{", b"\0"], ids=["byte", "brace", "zero"])
def test_zeros_with_only_ops_of_this_build_behind_are_refused_and_removed_at_once(enc, first, tmp_path):
    """`first`: what is left of the damaged op can start with any byte. A "{"
    is also how the one-blob ops log of the oldest versions starts."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(12)]
    ns.append(recs)
    for r in recs[:8]:
        delete(ns, [r])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    size = next(b for _a, b in frames(ops) if b > 512) - 512   # what is left of an op
    zero(ops, 0, 512)
    with open(ops, "r+b") as f:
        f.seek(512)
        f.write(first + b"\x07")
    refused(d, enc, ops)
    with open(ops, "rb") as f:
        left = list(frames_behind(f.read(), 512 + size))
    with pytest.raises(KeyCustodyError, match=rf"{512 + size} byte\(s\) \(at byte 0 of ns/n/ops\)") as ex:
        served(d, enc)   # (the zeros, and what is left of the op that they are in)
    recover(ops, str(ex.value))
    assert len(served(d, enc)) == 12 - len(left)


def frames_behind(data: bytes, at: int):
    while at < len(data):
        yield at
        at += 4 + int.from_bytes(data[at:at + 4], "big")


@BOTH
@pytest.mark.parametrize("log", ["wal", "ops"])
def test_a_log_that_lost_its_end_after_a_clean_close_is_reported(enc, log, tmp_path, caplog):
    root, e, ns = written(tmp_path, enc)
    recs = in_order(ns)
    for r in recs[:2]:
        delete(ns, [r])
    e.close()
    path = f"{root}/store/ns/n/{log}"
    at = frames(path)[-1][0]
    os.truncate(path, os.path.getsize(path) - 10)
    refused(root, enc, path)
    os.truncate(path, at)   # (as the message says: the rest of that frame goes)
    want = ["cccc"] if log == "ops" else []
    want = sorted(want + ([recs[1].content[:4]] if log == "ops" else []))
    assert served(root, enc) == want
    assert "missing at its end" in caplog.text
    e = opened(root, enc)
    ns = e.namespace("n")
    assert in_index(ns) == len(ns.export_records()[0]) == len(want)
    e.close()


@pytest.mark.parametrize("fold", ["rotate", "compact"])
@pytest.mark.parametrize("log,lands", [("ops", False), ("ops", True), ("wal", True)])
def test_a_fold_that_cannot_delete_a_log_reports_no_loss(fold, log, lands, tmp_path, caplog, monkeypatch):
    root, e, ns = written(tmp_path, False)
    delete(ns, in_order(ns)[:1])
    real = ns.store.delete

    def refuse(key):
        if key == f"ns/n/{log}":
            if lands:
                real(key)
            raise OSError(5, "I/O error")
        return real(key)
    monkeypatch.setattr(ns.store, "delete", refuse)
    with pytest.raises(OSError):
        getattr(ns, fold)()
    monkeypatch.undo()
    e.close()
    assert served(root, False) == ["bbbb", "cccc"]
    assert "acknowledged writes are missing" not in caplog.text


@BOTH
def test_a_warm_open_does_not_walk_a_wal_that_the_last_close_saw_durable(enc, tmp_path, monkeypatch):
    root, e, ns = written(tmp_path, enc)
    e.close()
    looked = []
    real = engine_mod.NamespaceStore._hole
    monkeypatch.setattr(engine_mod.NamespaceStore, "_hole", lambda self, *a, **k: looked.append(
        sys._getframe(1).f_code.co_name) or real(self, *a, **k))
    assert len(served(root, enc)) == 3
    assert "_never_durable" not in looked


@pytest.mark.parametrize("zeros", [4, 5, 7])
def test_damage_in_a_plaintext_entry_hides_no_encrypted_one(zeros, tmp_path):
    store, _env, encrypted = ledger(tmp_path, True)
    plain = AuditLog(store, "ns/n/audit", None)
    for i in range(20):
        plain.append("u", "add", f"p{i}")
    path = store._path("ns/n/audit")
    with open(path, "rb") as f:
        at = f.read().index(b"\n", 1200) + 1
    zero(path, at, at + zeros)
    for i in range(5):
        encrypted().append("u", "add", f"e{i}")
    got = [x["target"] for x in encrypted().read()]
    assert len(got) == 24 and got[-5:] == [f"e{i}" for i in range(5)]
    assert not encrypted().verify()


def test_a_damaged_length_in_an_encrypted_ledger_costs_one_entry(tmp_path):
    store, _env, log = ledger(tmp_path, True)
    for i in range(6):
        log().append("u", "add", f"t{i}")
    path = store._path("ns/n/audit")
    zero(path, *(lambda a: (a, a + 4))(frames(path)[2][0]))
    assert [x["target"] for x in log().read()] == ["t0", "t1", "t3", "t4", "t5"]
    assert not log().verify()


def recover(path: str, message: str) -> None:
    """What SECURITY.md tells an operator to do for this message."""
    with open(path, "rb") as f:
        data = f.read()
    at = int(re.search(r"at byte (\d+)", message)[1])
    if m := re.search(r"(\d+) (?:zero )?byte\(s\) \(?at byte", message):
        end = at + int(m[1])
    else:
        end = at + 4 + int.from_bytes(data[at:at + 4], "big")
    with open(path, "wb") as f:
        f.write(data[:at] + data[end:])


def recovered(d: str, enc: bool, log: str) -> tuple[list[str], int]:
    """(what is served, the refusals before it) if an operator does what
    SECURITY.md tells until the store opens."""
    for steps in range(6):
        size = os.path.getsize(log)
        try:
            return served(d, enc), steps
        except KeyCustodyError as ex:
            assert "nothing was truncated" in str(ex).lower()
            assert os.path.getsize(log) == size
            recover(log, str(ex))
            assert os.path.getsize(log) < size
    pytest.fail("the recovery does not end")


def killed(tmp_path, enc: bool, texts, *, clean: bool = False, cache: bool = True) -> tuple[str, str]:
    """(root, WAL) of a store with one frame per text. Its process was
    killed, or closed it."""
    root, e, _ = written(tmp_path, enc, texts=texts)
    if clean:
        e.close()
        d = root
        if not cache:
            shutil.rmtree(f"{d}/store/_cache")
    else:
        d = cut(e, root, tmp_path, cache=cache)
    return d, f"{d}/store/ns/n/wal"


def set_length(path: str, at: int, flipped: int) -> None:
    """Change the bits `flipped` of the length at `at`."""
    with open(path, "r+b") as f:
        f.seek(at)
        size = int.from_bytes(f.read(4), "big")
        f.seek(at)
        f.write((size ^ flipped).to_bytes(4, "big"))


@BOTH
@pytest.mark.parametrize("clean", [False, True], ids=["killed", "closed"])
@pytest.mark.parametrize("damage", ["sector", "brace", "long", "short"])
def test_a_wal_frame_with_a_damaged_length_costs_only_that_frame(enc, damage, clean, tmp_path):
    """The length leads nowhere, so the frames behind it did not count: the
    open took all of them for a torn tail and cut them off."""
    texts = [f"r{i:03d}" for i in range(8)]
    d, wal = killed(tmp_path, enc, texts, clean=clean, cache=clean)
    a, b = frames(wal)[2]
    with open(wal, "r+b") as f:
        f.seek(a)
        if damage in ("sector", "brace"):
            # (what follows the zeros can start with any byte, also with the
            # "{" that the one-blob logs of the oldest versions start with)
            f.write(bytes(600) + (b"{\x07" if damage == "brace" else b"\x07\x07"))
        else:
            f.write((b - a - 4 + (1 << 30 if damage == "long" else -700)).to_bytes(4, "big"))
    got, steps = recovered(d, enc, wal)
    assert steps and got == [t for t in texts if t != "r002"]


@pytest.fixture
def no_fsync(monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: None)


@BOTH
@pytest.mark.parametrize("cache", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize("clean", [False, True], ids=["killed", "closed"])
def test_any_bit_of_a_length_costs_at_most_its_own_frame(enc, clean, cache, tmp_path, no_fsync):
    rng = random.Random(f"{enc}{clean}{cache}")
    texts = [f"r{i:03d}" + "z" * rng.randrange(1500) for i in range(12)]
    d, wal = killed(tmp_path, enc, texts, clean=clean, cache=cache)
    spans, work = frames(wal), str(tmp_path / "work")
    for _ in range(24):
        k, bit = rng.randrange(len(spans)), rng.randrange(32)
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(d, work)
        set_length(f"{work}/store/ns/n/wal", spans[k][0], 1 << bit)
        got, steps = recovered(work, enc, f"{work}/store/ns/n/wal")
        # what the log alone holds: another node, or a rebuild
        shutil.rmtree(f"{work}/store/_cache")
        assert served(work, enc) == got, (k, bit)
        lost = {t[:4] for t in texts} - set(got)
        assert steps and lost <= {f"r{k:03d}"}, (k, bit, lost, steps)


@BOTH
@pytest.mark.parametrize("cache", [False, True], ids=["cold", "warm"])
def test_a_stretch_that_is_gone_from_the_middle_costs_only_the_frames_it_was_in(enc, cache, tmp_path, no_fsync):
    rng = random.Random(f"{enc}{cache}")
    texts = [f"r{i:03d}" + "z" * rng.randrange(1500) for i in range(12)]
    d, wal = killed(tmp_path, enc, texts, cache=cache)
    spans, work = frames(wal), str(tmp_path / "work")
    with open(wal, "rb") as f:
        data = f.read()
    for _ in range(12):
        a = rng.randrange(spans[-3][0])
        b = a + rng.randrange(1, 2000)
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(d, work)
        with open(f"{work}/store/ns/n/wal", "wb") as f:
            f.write(data[:a] + data[b:])
        recovered(work, enc, f"{work}/store/ns/n/wal")
        shutil.rmtree(f"{work}/store/_cache")
        got = served(work, enc)
        lost = {t[:4] for t in texts} - set(got)
        assert lost <= {f"r{k:03d}" for k, (x, y) in enumerate(spans) if x < b and y > a}, (a, b)


@BOTH
@pytest.mark.parametrize("flipped", [1 << 30, 1 << 11], ids=["past the end", "inside"])
def test_no_fold_deletes_the_frames_behind_a_damaged_length(enc, flipped, tmp_path):
    root, e, ns = written(tmp_path, enc, texts=[f"r{i:03d}" for i in range(8)])
    wal = f"{root}/store/ns/n/wal"
    a, b = frames(wal)[2]
    set_length(wal, a, flipped)
    size = os.path.getsize(wal)
    for fold in (ns.rotate, lambda: ns.compact(force=True), ns.rebuild_index):
        with pytest.raises(KeyCustodyError, match=rf"{b - a} byte\(s\) \(at byte {a} of ns/n/wal\)"):
            fold()
    assert os.path.getsize(wal) == size
    recs, skipped = ns.export_records()
    assert len(recs) == 7
    assert skipped == [{"log": "ns/n/wal", "at": a, "fault": "framing"}]
    e.close()


@BOTH
@pytest.mark.parametrize("state", ["warm", "cold", "killed"])
def test_a_damaged_length_in_the_last_frame_is_reported(enc, state, tmp_path):
    """The last clean close saw all of the log fsynced. Without that, the
    frame is all there, and no power cut damages only a length."""
    d, wal = killed(tmp_path, enc, ["aaaa", "bbbb", "cccc"], clean=state != "killed", cache=state != "cold")
    a, b = frames(wal)[-1]
    set_length(wal, a, 1 << 30)
    with pytest.raises(KeyCustodyError, match=rf"{b - a} byte\(s\) \(at byte {a} of ns/n/wal\)"):
        served(d, enc)
    assert recovered(d, enc, wal) == (["aaaa", "bbbb"], 1)


@BOTH
def test_a_damaged_length_in_front_of_a_torn_write_is_reported(enc, tmp_path):
    """The start of the torn frame names an fsynced offset behind the damage."""
    d, wal = killed(tmp_path, enc, ["aaaa", "bbbb", "cccc"], cache=False)
    (a, b), (_, end) = frames(wal)[-2:]
    set_length(wal, a, 1 << 30)
    with open(wal, "r+b") as f:
        f.truncate(end - 700)
    size = os.path.getsize(wal)
    with pytest.raises(KeyCustodyError, match=rf"\(at byte {a} of ns/n/wal\)"):
        served(d, enc)
    assert os.path.getsize(wal) == size


@pytest.mark.parametrize("damage", ["length", "sector"])
@pytest.mark.parametrize("opener", ["encryption off", "no key", "another key"])
def test_no_open_without_the_key_cuts_a_wal_with_a_damaged_start(opener, damage, tmp_path):
    """No manifest has a key check yet: the first session was killed."""
    d, wal = killed(tmp_path, True, [f"r{i:03d}" for i in range(5)], cache=False)
    if damage == "length":
        set_length(wal, 0, 1 << 30)
    else:
        zero(wal, 0, 512)
    with open(wal, "rb") as f:
        before = f.read()
    os.rename(f"{d}/keys", f"{d}/right")
    if opener == "another key":
        LocalKeyEnvelope(f"{d}/keys").encrypt("n", b"x")
    with pytest.raises(KeyCustodyError):
        served(d, opener != "encryption off")
    with open(wal, "rb") as f:
        assert f.read() == before
    assert opener == "another key" or not os.path.exists(f"{d}/keys/ns-n.key"), "no key was minted"
    shutil.rmtree(f"{d}/keys", ignore_errors=True)
    os.rename(f"{d}/right", f"{d}/keys")
    assert recovered(d, True, wal) == ([f"r{i:03d}" for i in range(1, 5)], 1)


@BOTH
def test_the_very_first_write_torn_by_a_power_cut_still_opens(enc, tmp_path):
    d, wal = killed(tmp_path, enc, ["aaaa"], cache=False)
    with open(wal, "rb") as f:
        whole = f.read()
    work = str(tmp_path / "work")
    for left in (whole[:3], whole[:6], whole[:900], bytes(512) + whole[512:], bytes(len(whole)),
                 whole[:512] + bytes(512) + whole[1024:]):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(d, work)
        with open(f"{work}/store/ns/n/wal", "wb") as f:
            f.write(left)
        assert served(work, enc) == [], len(left)


def test_a_first_group_commit_with_two_lost_sectors_still_opens(tmp_path):
    """Nothing decrypts, and the length of the second frame leads exactly to
    the end of the log: that is no sign of another key."""
    root, e, ns = written(tmp_path, True, texts=())
    ns._log_synced = lambda: 0   # (the two writes wait for one fsync)
    for t in ("aaaa", "bbbb"):
        ns.append([rec(t + " text" * 400)])
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    sector = (frames(wal)[1][0] // 512 + 2) * 512
    zero(wal, 0, 512)
    zero(wal, sector, sector + 512)
    assert served(d, True) == []


@BOTH
def test_a_lost_sector_over_the_first_two_frames_is_named(enc, tmp_path):
    """No frame on the way of the lengths decrypts then, and no key check
    says that the key is right: the frames behind the damage prove it. Only
    2 bytes of the first frame are in that sector, which alone show no hole."""
    root, pad = str(tmp_path / "d"), 0
    while True:
        shutil.rmtree(root, ignore_errors=True)
        e = opened(root, enc)
        ns = e.namespace("n")
        ns.append([rec("r000" + "a" * pad)])
        size = os.path.getsize(f"{root}/store/ns/n/wal")
        if size % 512 == 2:
            break
        pad += (2 - size) % 512
        e.close()
    for i in range(1, 5):
        ns.append([rec(f"r{i:03d}" + " text" * 200)])
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    sector = size - 2
    zero(wal, sector, sector + 512)
    assert recovered(d, enc, wal)[0] == ["r002", "r003", "r004"]


@BOTH
@pytest.mark.parametrize("log", ["wal", "ops"])
@pytest.mark.parametrize("how", ["start", "end"])
def test_a_damaged_one_blob_log_is_not_migrated(enc, log, how, tmp_path):
    """The log of the oldest versions has no lengths: the migration deleted
    a damaged one, or undid the deletes in it."""
    d = str(tmp_path / "d")
    ns = f"{d}/store/ns/n"
    os.makedirs(ns)
    recs = [rec(f"r{i:03d}" + " text" * 30) for i in range(4)]
    blobs = {"wal": records_to_jsonl(recs),
             "ops": json.dumps({"op": "tombstone", "id": recs[1].id, "seq": 8, "at": 1}).encode()}
    for name, blob in blobs.items():
        with open(f"{ns}/{name}", "wb") as f:
            f.write(blob)
    with open(f"{ns}/manifest.json", "w") as f:
        json.dump({"version": 3, "seq": 9, "wal_base_seq": 0, "segments": []}, f)
    shutil.copytree(d, d + "2")
    assert served(d + "2", enc) == ["r000", "r002", "r003"]
    blob = blobs[log]
    blob = b"{\x07" + blob[2:] if how == "start" else blob[:-20]
    with open(f"{ns}/{log}", "wb") as f:
        f.write(blob)
    with pytest.raises(KeyCustodyError, match=f"ns/n/{log}"):
        served(d, enc)
    for name in blobs:
        with open(f"{ns}/{name}", "rb") as f:
            assert f.read() == (blob if name == log else blobs[name])


def test_the_search_for_a_frame_decrypts_only_what_starts_as_one(tmp_path):
    """In a ciphertext, one place of 256 that looks like a length has a "{"
    behind it by chance. To authenticate each took 53 s for 64 MB."""
    env = LocalKeyEnvelope(str(tmp_path / "keys"))
    good = env.encrypt("n", b'{"a":1}')
    junk = b"".join((50_000).to_bytes(4, "big") + b"{" + os.urandom(20) for _ in range(4000))
    log = junk + len(good).to_bytes(4, "big") + good
    read = []

    def reads(blob):
        read.append(len(blob))
        return True if blob == good else None
    assert crypto.find_frame(log, 0, env, "n", reads) == (len(junk), len(log), True)
    assert len(read) < 100   # (4000 before; two bytes match by chance too)


@BOTH
def test_a_replica_reports_a_damaged_length(enc, tmp_path):
    cfg = {"embedder": "hash", "replica_refresh_s": 0.05, "encrypt": enc}
    m = Memory(str(tmp_path / "d"), namespace="n", config=cfg)
    try:
        for i in range(6):
            m.add(f"record number {i} about topic {i}")
        wal = f"{tmp_path}/d/store/ns/n/wal"
        a, b = frames(wal)[2]
        set_length(wal, a, 1 << 30)
        with pytest.raises(KeyCustodyError, match=rf"{b - a} byte\(s\) \(at byte {a} of ns/n/wal\)"):
            Memory(str(tmp_path / "d"), namespace="n", read_only=True, config=cfg).export_jsonl()
        set_length(wal, a, 1 << 30)
        r = Memory(str(tmp_path / "d"), namespace="n", read_only=True, config=cfg)
        try:   # a frame that is being written is no damage
            with open(wal, "rb") as f:
                part = f.read()[a:a + 100]
            with open(wal, "ab") as f:
                f.write(part)
            r.ns.refresh()
            assert len(r.export_jsonl().splitlines()) == 6
        finally:
            r.close()
            os.truncate(wal, os.path.getsize(wal) - 100)
    finally:
        m.close()


@BOTH
def test_a_large_write_that_lost_only_the_start_of_its_length_is_torn(enc, tmp_path):
    """It starts 2 bytes before the end of a sector: what is left of its
    length is too short, and leads into the frame."""
    root, pad = str(tmp_path / "d"), 0
    wal = f"{root}/store/ns/n/wal"
    while True:
        shutil.rmtree(root, ignore_errors=True)
        e = opened(root, enc)
        ns = e.namespace("n")
        ns.append([rec("aaaa" + "a" * pad)])
        size = os.path.getsize(wal)
        if size % 512 == 510:
            break
        pad += (510 - size) % 512
        e.close()
    ns.append([rec("bbbb" + "b" * 80_000)])
    d = cut(e, root, tmp_path)
    zero(f"{d}/store/ns/n/wal", size, size + 2)
    assert served(d, enc) == ["aaaa"]


@BOTH
@pytest.mark.parametrize("clean", [False, True], ids=["killed", "closed"])
def test_any_bit_of_a_length_in_the_ops_log_costs_at_most_its_own_delete(enc, clean, tmp_path, no_fsync):
    """A delete behind a damaged length was applied, and the damaged one was
    undone with only a warning in the log."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(8)]
    ns.append(recs)
    for r in recs[:6]:
        delete(ns, [r])
    d = root
    if clean:
        e.close()
    else:
        d = cut(e, root, tmp_path)
    ops, work = f"{d}/store/ns/n/ops", str(tmp_path / "work")
    spans, rng = frames(ops), random.Random(f"{enc}{clean}")
    for _ in range(24):
        k, bit = rng.randrange(len(spans)), rng.randrange(32)
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(d, work)
        set_length(f"{work}/store/ns/n/ops", spans[k][0], 1 << bit)
        got, steps = recovered(work, enc, f"{work}/store/ns/n/ops")
        assert steps and set(got) <= {"r006", "r007", f"r{k:03d}"}, (k, bit, got, steps)


# ------------------------------------------------------------------ what a read replica makes of a torn end

def torn_store(tmp_path, enc: bool, log: str, acked: int, how: str) -> str:
    """A killed store: `acked` acknowledged writes (or deletes, behind 6
    records), and then what a power cut or the kill left of others."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(30)]
    if log == "wal":
        for i in range(acked):
            ns.append([rec(f"a{i:03d}" + " text" * 200)])
        synced = ns._log_synced()
        ns._log_synced = lambda: synced   # (the writes behind wait for one fsync)
    else:
        ns.append(recs)
        for r in recs[:acked]:
            delete(ns, [r])
    path = f"{root}/store/ns/n/{log}"
    good = os.path.getsize(path) if acked else 0
    if log == "wal":
        for t in ("x000", "x001")[:2 if how == "group" else 1]:
            ns.append([rec(t + " text" * 400)])
    else:
        delete(ns, recs[10:11] if how != "group" else recs[10:25])
    d = cut(e, root, tmp_path)
    path = f"{d}/store/ns/n/{log}"
    size, sector = os.path.getsize(path), (good // 512 + 1) * 512
    if how == "group":
        zero(path, good, sector)   # (frames that read are behind the hole)
    elif how == "zeros":
        zero(path, good, size)
    elif how == "middle":
        zero(path, sector, min(size, sector + 512))
    else:
        os.truncate(path, good + 3 if how == "3 bytes" else size - 20)
    return d


@BOTH
@pytest.mark.parametrize("acked", [0, 3])
@pytest.mark.parametrize("log,how", [
    *(("wal", h) for h in ("group", "zeros", "middle", "short", "3 bytes")),
    *(("ops", h) for h in ("group", "zeros", "short", "3 bytes"))])
def test_a_replica_serves_and_exports_what_the_writer_does_from_a_torn_log(enc, acked, log, how, tmp_path):
    """Nobody acknowledged the torn write, so nothing is missing. Each
    refresh after the first reads the log only from the torn part on."""
    d = torn_store(tmp_path, enc, log, acked, how)
    env = LocalKeyEnvelope(f"{d}/keys") if enc else NullKeyEnvelope()
    reader = StorageEngine(f"{d}/store", envelope=env, read_only=True)
    try:
        r = reader.replica("n")
        for _ in range(3):
            r.refresh()
            recs, skipped = r.export_records()
            assert skipped == []
            assert len(recs) == (acked if log == "wal" else 30 - acked)
    finally:
        reader.close()
    assert len(served(d, enc)) == len(recs)


@BOTH
def test_a_replica_does_not_search_the_same_torn_end_again(enc, tmp_path, monkeypatch):
    """At each poll it took 3 s for a batch of 32 MB."""
    d = torn_store(tmp_path, enc, "wal", 3, "short")
    env = LocalKeyEnvelope(f"{d}/keys") if enc else NullKeyEnvelope()
    reader = StorageEngine(f"{d}/store", envelope=env, read_only=True)
    try:
        r = reader.replica("n")
        looked, real = [], engine_mod.find_frame
        monkeypatch.setattr(engine_mod, "find_frame", lambda *a, **k: looked.append(1) or real(*a, **k))
        r.refresh()
        r.export_records()
        assert not looked
        with open(f"{d}/store/ns/n/wal", "ab") as f:
            f.write(b"more")
        r.refresh()
        assert looked
    finally:
        reader.close()


@BOTH
def test_a_replica_export_starts_again_when_a_fold_replaces_the_log_under_it(enc, tmp_path, monkeypatch, caplog):
    root, e, ns = written(tmp_path, enc)
    reader = StorageEngine(f"{root}/store", envelope=e.envelope, read_only=True)
    try:
        r = reader.replica("n")
        real, folded = r._visible_records, []

        def visible():
            if not folded:
                folded.append(1)
                ns.rotate()
                ns.append([rec("dddd" + " long" * 3000)])   # (the old end is inside of it)
            return real()
        monkeypatch.setattr(r, "_visible_records", visible)
        recs, skipped = r.export_records()
        assert sorted(x.content[:4] for x in recs) == ["aaaa", "bbbb", "cccc", "dddd"]
        assert skipped == []
        assert "export skipped" not in caplog.text
    finally:
        reader.close()
        e.close()


def test_a_replica_knows_a_store_without_a_log_writer(tmp_path):
    class Whole(LocalObjectStore):
        open_log = ObjectStore.open_log
    e = StorageEngine(str(tmp_path / "s"), store=Whole(str(tmp_path / "s")), envelope=NullKeyEnvelope(),
                      cache_dir=str(tmp_path / "c"))
    e.namespace("n").append([rec("aaaa")])
    reader = StorageEngine(str(tmp_path / "s"), store=Whole(str(tmp_path / "s")), envelope=NullKeyEnvelope(),
                           cache_dir=str(tmp_path / "c2"), read_only=True)
    try:
        assert not e.namespace("n")._has_log_writer()
        assert not reader.replica("n")._has_log_writer()
    finally:
        reader.close()
        e.close()


# ------------------------------------------------------------------ a torn write keeps its first bytes

def overwrite(path: str, at: int, what: str) -> None:
    """Other contents in the sector at `at`."""
    size = min(512, os.path.getsize(path) - at)
    junk = random.Random(7).randbytes(size) if what == "random" else (b"lorem ipsum dolor sit amet, " * 20)[:size]
    with open(path, "r+b") as f:
        f.seek(at)
        f.write(junk)


@BOTH
@pytest.mark.parametrize("what", ["random", "text"])
@pytest.mark.parametrize("log,count", [("wal", 1), ("ops", 1), ("ops", 3), ("ops", 5)])
def test_an_overwritten_first_sector_is_no_torn_write(enc, what, log, count, tmp_path):
    """Nothing that reads is behind it, and the garbage leads past the end
    as the length of a torn frame does: the open emptied the log."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(12)]
    ns.append(recs)
    ns.rotate()
    for i in range(count):
        if log == "wal":
            ns.append([rec("aaaa" + " text" * 100)])
        else:
            delete(ns, [recs[i]])
    d = cut(e, root, tmp_path)
    path = f"{d}/store/ns/n/{log}"
    if log == "ops" and count == 5:
        os.truncate(path, frames(path)[3][1])   # (no whole op is behind the sector)
    overwrite(path, 0, what)
    refused(d, enc, path)


@BOTH
@pytest.mark.parametrize("what", ["random", "text"])
def test_an_overwritten_sector_in_an_ops_log_of_an_older_build_is_reported(enc, what, tmp_path, monkeypatch,
                                                                           no_fsync):
    """It was taken for an op that the older build left torn: the deletes in
    it were undone with only a warning."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(30)]
    ns.append(recs)
    with monkeypatch.context() as mp:
        by_an_older_build(mp)
        for r in recs[:24]:
            delete(ns, [r])
    d = cut(e, root, tmp_path)
    ops, work = f"{d}/store/ns/n/ops", str(tmp_path / "work")
    spans = frames(ops)
    for at in range(0, spans[-2][0] - 512, 512):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(d, work)
        path = f"{work}/store/ns/n/ops"
        overwrite(path, at, what)
        got, steps = recovered(work, enc, path)
        hit = {f"r{k:03d}" for k, (a, b) in enumerate(spans) if a < at + 512 and b > at}
        assert steps and set(got) <= hit | {f"r{k:03d}" for k in range(24, 30)}, (at, got)


@BOTH
def test_an_op_that_an_older_build_left_torn_at_any_byte_does_not_block_the_open(enc, tmp_path, monkeypatch,
                                                                               no_fsync):
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec(f"r{i:03d}") for i in range(8)]
    ns.append(recs)
    with monkeypatch.context() as mp:
        by_an_older_build(mp)
        for r in recs[:5]:
            delete(ns, [r])
    d = cut(e, root, tmp_path)
    ops = f"{d}/store/ns/n/ops"
    a, b = frames(ops)[2]
    with open(ops, "rb") as f:
        data = f.read()
    for n in [*range(1, 24), *range(24, b - a, 9), b - a - 1]:
        shutil.rmtree(f"{d}/store/_cache", ignore_errors=True)
        with open(ops, "wb") as f:
            f.write(data[:a + n] + data[b:])
        assert served(d, enc) == ["r002", "r005", "r006", "r007"], n


@BOTH
@pytest.mark.parametrize("log", ["wal", "ops"])
def test_a_write_cut_short_at_any_byte_is_dropped(enc, log, tmp_path, no_fsync):
    """Also where the start of the frame is in two sectors, and one of them
    is lost."""
    root, e, ns = written(tmp_path, enc, texts=())
    recs = [rec("r000"), rec("r001")]
    ns.append(recs)
    ns.rotate()
    path = f"{root}/store/ns/n/{log}"

    def write(pad: int) -> int:
        if log == "wal":
            ns.append([rec("a" * pad)])
        else:
            ns.append_ops([{"op": "tombstone", "id": "x" * pad, "at": now_ms()}])
        return os.path.getsize(path)
    one, two = write(100), write(100)
    start = write(100 + (502 - two - (two - one)) % 512)
    # (the offsets that a frame names get longer: near enough is good)
    assert 490 < start % 512 < 512, start % 512
    end = write(101)
    d = cut(e, root, tmp_path)
    path = f"{d}/store/ns/n/{log}"
    with open(path, "rb") as f:
        data = f.read()
    sector = (start // 512 + 1) * 512
    states = [data[:n] for n in [*range(start + 1, start + 40), *range(start + 40, end, 37), end - 1]]
    states += [data[:start] + bytes(sector - start) + data[sector:n] for n in (end, end - 9)]
    states += [data[:sector] + bytes(n - sector) for n in (end, end - 9) if n > sector]
    for state in states:
        shutil.rmtree(f"{d}/store/_cache", ignore_errors=True)
        with open(path, "wb") as f:
            f.write(state)
        served(d, enc)
        assert os.path.getsize(path) == start, len(state) - start


@pytest.mark.parametrize("pad", [0, 1])
def test_a_plaintext_write_without_its_last_byte_is_torn(pad, tmp_path):
    """What is left parses, and an odd length is then one bit off."""
    root, e, ns = written(tmp_path, False, texts=("aaaa",))
    ns.append([rec("bbbb" + "b" * pad)])
    d = cut(e, root, tmp_path)
    wal = f"{d}/store/ns/n/wal"
    os.truncate(wal, os.path.getsize(wal) - 1)
    assert served(d, False) == ["aaaa"]


@pytest.mark.parametrize("nonce", [b"\n", b" \t"])
def test_the_first_bytes_of_a_torn_ciphertext_can_be_white_space(nonce, tmp_path):
    """They parse, as no record: that is not a whole write."""
    root, e, _ = written(tmp_path, True, texts=("aaaa",))
    d = cut(e, root, tmp_path)
    with open(f"{d}/store/ns/n/wal", "ab") as f:
        f.write((900).to_bytes(4, "big") + nonce)
    assert served(d, True) == ["aaaa"]


def test_a_store_without_a_log_writer_names_a_copy_of_a_torn_log(tmp_path):
    """No append to an object store is cut short. A copy of a local log can be."""
    class Whole(LocalObjectStore):
        open_log = ObjectStore.open_log
    d, wal = killed(tmp_path, False, ["aaaa", "bbbb"], cache=False)
    os.truncate(wal, os.path.getsize(wal) - 30)
    e = StorageEngine(f"{d}/store", store=Whole(f"{d}/store"), envelope=NullKeyEnvelope())
    try:
        with pytest.raises(KeyCustodyError, match="a copy of a local log"):
            e.namespace("n")
    finally:
        e.close()


@pytest.mark.parametrize("log", ["wal", "ops"])
def test_a_damaged_log_that_was_never_encrypted_names_its_bytes(log, tmp_path):
    """Random bytes over all of a short log look like a ciphertext. The
    message told only to turn encryption on, and that open refused too."""
    root, e, ns = written(tmp_path, False, texts=())
    recs = [rec(f"r{i:03d}") for i in range(4)]
    ns.append(recs)
    ns.rotate()
    if log == "wal":
        ns.append([rec("short")])
    else:
        delete(ns, [recs[0]])
    d = cut(e, root, tmp_path)
    path = f"{d}/store/ns/n/{log}"
    overwrite(path, 0, "random")
    size = os.path.getsize(path)
    with pytest.raises(KeyCustodyError, match="looks encrypted") as ex:
        served(d, False)
    assert os.path.getsize(path) == size
    recover(path, str(ex.value))
    assert sorted(served(d, False)) == ["r000", "r001", "r002", "r003"]


@pytest.mark.parametrize("field,damaged", [(b'"id"', b'"ie"'), (b'"op"', b'"oq"')])
def test_a_delete_with_a_damaged_field_name_is_named(field, damaged, tmp_path):
    """It is still valid JSON: the open raised a bare KeyError for "id", and
    undid the delete in silence for "op"."""
    root, e, ns = written(tmp_path, False, texts=())
    recs = [rec(f"r{i:03d}") for i in range(4)]
    ns.append(recs)
    for r in recs[:3]:
        delete(ns, [r])
    d = cut(e, root, tmp_path)
    path = f"{d}/store/ns/n/ops"
    with open(path, "rb") as f:
        data = f.read()
    at = data.index(field, frames(path)[1][0])
    with open(path, "wb") as f:
        f.write(data[:at] + damaged + data[at + len(field):])
    refused(d, False, path)
    assert recovered(d, False, path) == (["r001", "r003"], 1)

"""What a power cut leaves, one state at a time (test_power_loss.py finds
such states in recorded runs; here each is built by hand).

A sector that no fsync covered reads as zeros, or the file ends before it,
and a directory entry that no directory fsync covered is not there. What was
acknowledged must be served from such a store, and what was not must be gone
as a whole.
"""
import glob
import os
import shutil

import pytest

from memd import Memory
from memd.core.schema import Kind, MemoryRecord, now_ms
from memd.storage import crypto, engine as engine_mod, objectstore
from memd.storage.audit import AuditLog
from memd.storage.crypto import KeyCustodyError, LocalKeyEnvelope, NullKeyEnvelope
from memd.storage.engine import StorageEngine
from memd.storage.objectstore import LocalObjectStore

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
@pytest.mark.parametrize("how", ["short", "hole"])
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
        os.truncate(ops, fr[9][1])   # ends exactly behind the tenth op
    else:
        zero(ops, 512, 1024)
    assert len(served(d, enc)) == 20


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
    n, saved = 0, None
    while saved is None or os.path.exists(first) or not store.list("ns/n/audit.00003"):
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

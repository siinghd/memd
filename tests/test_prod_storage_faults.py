"""Production readiness, storage faults: full disks, failing fsyncs, lost
objects.

Two rules hold in every test here: a write that raised is never acked, and an
acked write never vanishes - and nothing is deleted before the commit that
replaces it is confirmed.

RLIMIT_FSIZE stands in for a full disk where a SHORT write matters: the
kernel writes what fits and fails the rest, as ENOSPC does.
"""
import errno
import glob
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memd import Memory  # noqa: E402
from memd.core.schema import Kind, MemoryRecord  # noqa: E402
from memd.metrics import METRICS  # noqa: E402
from memd.storage.engine import NamespaceClosedError, StorageEngine  # noqa: E402
from memd.storage.objectstore import LocalLogWriter, LocalObjectStore  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def rec(content: str) -> MemoryRecord:
    return MemoryRecord.create(namespace="n1", kind=Kind.RAW_EVENT, content=content)


def contents(ns) -> list[str]:
    return sorted(r.content for r in ns.export_records()[0])


def reopened(root: str, *, cold: bool = True) -> list[str]:
    """What a later process finds: in the log (export) and - with a cold
    cache - in the index rebuilt from it."""
    if cold:
        shutil.rmtree(os.path.join(root, "_cache"), ignore_errors=True)
    e = StorageEngine(root)
    try:
        ns = e.namespace("n1")
        recs = ns.export_records()[0]
        assert len(ns.index.get_many([r.id for r in recs])) == len(recs), "the index does not serve them"
        return sorted(r.content for r in recs)
    finally:
        e.close()


def crashed_copy(root: str, tmp_path) -> str:
    """The data root as a SIGKILL now would leave it (no cache: a new node)."""
    dst = str(tmp_path / "crashed")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns("_cache"))
    return dst


def fail_manifest(monkeypatch, *, prefix: str = "ns/", times: int = 1, lands: bool = False,
                  method: str = "put_if_match") -> dict:
    """The next `times` manifest commits under `prefix` raise - after they
    took effect, with `lands`."""
    real = getattr(LocalObjectStore, method)
    left = {"n": times}

    def put(self, key, data, *a, **kw):
        if left["n"] and key.startswith(prefix) and key.endswith("manifest.json"):
            left["n"] -= 1
            if lands:
                real(self, key, data, *a, **kw)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, key, data, *a, **kw)

    monkeypatch.setattr(LocalObjectStore, method, put)
    return left


def opens_elsewhere(root: str, ns: str) -> str:
    code = (f"import sys; sys.path.insert(0, {SRC!r})\n"
            "from memd.storage.engine import StorageEngine\n"
            f"try:\n    StorageEngine({root!r}).namespace({ns!r}); print('opened')\n"
            "except Exception as ex: print(type(ex).__name__)\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def fds_under(root: str) -> list[str]:
    out = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            path = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if path.startswith(root):
            out.append(path)
    return out


class full_disk:
    """No file grows past `room` more bytes than the file at `path` has."""

    def __init__(self, path: str, room: int):
        self.limit = os.path.getsize(path) + room

    def __enter__(self):
        self.old = resource.getrlimit(resource.RLIMIT_FSIZE)
        self.handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (self.limit, self.old[1]))

    def __exit__(self, *exc):
        resource.setrlimit(resource.RLIMIT_FSIZE, self.old)
        signal.signal(signal.SIGXFSZ, self.handler)


# --------------------------------------------- durability-1: commit, then delete


def three_segments(root: str) -> StorageEngine:
    e = StorageEngine(root)
    for i in range(3):
        e.namespace("n1").append([rec(f"fact-{i}")])
        e.namespace("n1").rotate()
    e.close()
    return StorageEngine(root)


FACTS = ["fact-0", "fact-1", "fact-2"]


@pytest.mark.parametrize("lands", [False, True], ids=["not-written", "written-but-raised"])
@pytest.mark.parametrize("how", ["close", "evict"])
def test_a_failed_compaction_commit_never_costs_the_old_segments(tmp_path, monkeypatch, how, lands):
    root = str(tmp_path / "d")
    e = three_segments(root)
    e.max_open_namespaces = 1
    ns = e.namespace("n1")
    fail_manifest(monkeypatch, prefix="ns/n1/", lands=lands)
    with pytest.raises(OSError):
        ns.compact()
    if how == "evict":
        e.namespace("other")
        assert e.open_namespaces() == ["other"]
    e.close()
    assert reopened(root) == FACTS


def test_nothing_is_collected_while_no_commit_succeeds(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = three_segments(root)
    ns = e.namespace("n1")
    before = set(glob.glob(f"{root}/ns/n1/seg-*"))
    fail_manifest(monkeypatch, times=100)
    with pytest.raises(OSError):
        ns.compact()
    with pytest.raises(OSError):
        ns.close()
    assert before <= set(glob.glob(f"{root}/ns/n1/seg-*"))
    monkeypatch.undo()
    e.close()
    assert reopened(root) == FACTS


def test_a_full_disk_under_the_index_keeps_the_old_segments(tmp_path, monkeypatch):
    """The compaction fails between writing its segment and the commit."""
    root = str(tmp_path / "d")
    e = three_segments(root)
    ns = e.namespace("n1")
    real = ns.index.flush
    monkeypatch.setattr(ns.index, "flush", lambda: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(OSError):
        ns.compact()
    monkeypatch.setattr(ns.index, "flush", real)
    e.close()
    assert reopened(root) == FACTS


def test_a_failed_commit_is_retried_by_the_next_fold(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = three_segments(root)
    ns = e.namespace("n1")
    fail_manifest(monkeypatch, lands=True)
    with pytest.raises(OSError):
        ns.compact()
    ns.append([rec("later")])   # still the writer: its own landed commit is no other writer's
    ns.rotate()
    e.close()
    assert reopened(root) == FACTS + ["later"]


def on_disk(root: str, text: str) -> list[str]:
    return [p for p in glob.glob(f"{root}/ns/n1/*") if text.encode() in open(p, "rb").read()]


@pytest.mark.parametrize("fault", ["commit", "delete"])
@pytest.mark.parametrize("between", ["nothing", "rotate"])
def test_a_purge_that_failed_is_finished_by_the_next_compaction(tmp_path, monkeypatch, fault,
                                                               between):
    """The failed compaction had already replaced the segment list, so the
    next one did not know the segment that holds the deleted text: it stayed
    on disk until a restart, while the purge read as done."""
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    victim = rec("SECRETTEXT")
    ns.append([victim, rec("keep")])
    ns.rotate()
    ns.append_op({"op": "hard_delete", "id": victim.id, "at": 1, "deadline": 1})
    ns.rotate()     # (the delete is in a segment now, no longer in the ops log)
    assert on_disk(root, "SECRETTEXT")
    scrubs: list = []
    real_scrub = ns.index.scrub
    monkeypatch.setattr(ns.index, "scrub", lambda *a, **kw: scrubs.append(1) or real_scrub(*a, **kw))
    with monkeypatch.context() as mp:
        if fault == "commit":
            fail_manifest(mp)
        else:
            real = LocalObjectStore.delete

            def delete(self, key):
                if "/seg-" in key:
                    raise OSError(errno.EIO, "Input/output error")
                return real(self, key)

            mp.setattr(LocalObjectStore, "delete", delete)
        with pytest.raises(OSError):
            ns.compact()
    assert ns.has_due_deletes() and on_disk(root, "SECRETTEXT")
    if between == "rotate":
        ns.append([rec("later")])
        ns.rotate()
        assert ns.has_due_deletes()
    ns.compact()
    assert not on_disk(root, "SECRETTEXT")
    assert not ns.has_due_deletes()
    assert scrubs, "the index cache was not scrubbed of the text"
    want = ["keep"] + (["later"] if between == "rotate" else [])
    assert contents(ns) == want
    e.close()
    assert reopened(root) == want


# ------------------------------------------------- durability-2: short writes


def test_acked_writes_after_a_short_wal_write_survive(tmp_path):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("before")])
    wal = f"{root}/ns/n1/wal"
    good = os.path.getsize(wal)
    with full_disk(wal, 8000), pytest.raises(OSError):
        ns.append([rec("F" * 300_000)])
    assert os.path.getsize(wal) == good, "a part of the failed frame is still in the log"
    for i in range(3):
        ns.append([rec(f"after-{i}")])
    assert reopened(crashed_copy(root, tmp_path)) == ["after-0", "after-1", "after-2", "before"]
    e.close()
    assert reopened(root) == ["after-0", "after-1", "after-2", "before"]


def test_a_rotate_while_the_disk_is_full_keeps_the_log_readable(tmp_path):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("before")])
    with full_disk(f"{root}/ns/n1/wal", 100):
        with pytest.raises(OSError):
            ns.append([rec("F" * 300)])     # small: it used to wait in Python's buffer
        with pytest.raises(Exception, match="File too large|disk I/O error"):
            ns.rotate()
    for i in range(3):
        ns.append([rec(f"after-{i}")])
    assert reopened(crashed_copy(root, tmp_path)) == ["after-0", "after-1", "after-2", "before"]
    e.close()


@pytest.mark.parametrize("log", ["wal", "ops"])
def test_nothing_is_appended_behind_a_torn_frame_that_could_not_be_cut(tmp_path, monkeypatch, log):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    first, victim = rec("first"), rec("victim")
    ns.append([first, victim])
    ns.append_op({"op": "tombstone", "id": first.id, "at": 1})

    def write():
        if log == "wal":
            ns.append([rec("acked")])
        else:
            ns.append_op({"op": "tombstone", "id": victim.id, "at": 1})

    def torn(self, *a):   # half of it reaches the file, then the disk is full
        data = a[-1]
        with open(f"{root}/ns/n1/{log}", "ab") as f:
            f.write(data[:len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    def stuck(self, key, size):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as mp:
        mp.setattr(LocalObjectStore, "truncate", stuck)
        with mp.context() as mp2:
            if log == "wal":
                mp2.setattr(LocalLogWriter, "write", torn)
            else:
                mp2.setattr(LocalObjectStore, "append", torn)
            with pytest.raises(OSError):
                write()
        with pytest.raises(OSError):
            write()          # the disk writes again, but the torn frame is still there
        with pytest.raises(OSError):
            ns.rotate()      # nor does a seal forget it
    write()
    want = ["acked", "victim"] if log == "wal" else []
    assert reopened(crashed_copy(root, tmp_path)) == want
    e.close()


def test_memory_acks_nothing_it_loses_after_a_full_disk(tmp_path):
    root = str(tmp_path / "d")
    m = Memory(root, encrypt=False, config={"embedder": "hash"})
    m.remember("before", user_id="u")
    wal = glob.glob(f"{root}/**/ns/*/wal", recursive=True)[0]
    big = [{"role": "user", "content": "tool output " + "z" * 30_000, "user_id": "u"}
           for _ in range(10)]
    with full_disk(wal, 4000), pytest.raises(OSError):
        m.add_events(big)
    ids = [m.remember(f"acked fact number {i}", user_id="u") for i in range(3)]
    dst = str(tmp_path / "crashed")
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns("_cache"))
    m.close()
    again = Memory(dst, encrypt=False, config={"embedder": "hash"})
    try:
        assert all(again.get(i) is not None for i in ids)
        assert b"tool output" not in again.export_jsonl()
    finally:
        again.close()


# ------------------------------------------------ durability-3: failed fsyncs


def failing_wal_fsync(monkeypatch, times: int = 10 ** 9) -> dict:
    real = os.fsync
    left = {"n": times, "hits": 0}

    def fsync(fd):
        if left["n"] and os.readlink(f"/proc/self/fd/{fd}").endswith("/wal"):
            left["n"] -= 1
            left["hits"] += 1
            raise OSError(errno.EIO, "Input/output error")
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    return left


def test_a_failed_wal_fsync_is_not_acked(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("ok")])
    failing_wal_fsync(monkeypatch, times=1)
    with pytest.raises(OSError) as ei:
        ns.append([rec("unconfirmed")])
    assert ei.value.errno == errno.EIO
    # The next fsync of the file succeeds - the kernel dropped the pages - so
    # it proves nothing: the next ack needs the log folded into new files.
    ns.append([rec("next")])
    assert len(ns.manifest.segments) == 1
    assert {"ok", "next"} <= set(reopened(crashed_copy(root, tmp_path)))
    e.close()


def test_no_write_is_accepted_while_the_suspect_log_cannot_be_folded(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("ok")])
    failing_wal_fsync(monkeypatch)
    real_put = LocalObjectStore.put
    with pytest.raises(OSError):
        ns.append([rec("unconfirmed")])
    with monkeypatch.context() as mp:
        def put(self, key, data):
            if "/seg-" in key:
                raise OSError(errno.EIO, "Input/output error")
            return real_put(self, key, data)
        mp.setattr(LocalObjectStore, "put", put)
        with pytest.raises(OSError):
            ns.append([rec("refused")])
    monkeypatch.undo()
    ns.append([rec("next")])
    got = contents(ns)
    assert "refused" not in got and {"ok", "next"} <= set(got)
    e.close()


def test_every_waiter_for_a_failed_fsync_raises(tmp_path, monkeypatch):
    e = StorageEngine(str(tmp_path / "d"))
    ns = e.namespace("n1")
    ns.append([rec("ok")])
    inside, go = threading.Event(), threading.Event()

    def sync(self):
        inside.set()
        go.wait(10)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(LocalLogWriter, "sync", sync)
    out: dict = {}

    def write(name):
        try:
            out[name] = ns.append([rec(name)])
        except OSError as ex:
            out[name] = ex

    owner = threading.Thread(target=write, args=("owner",))
    owner.start()
    assert inside.wait(10)
    waiter = threading.Thread(target=write, args=("waiter",))
    waiter.start()
    while ns.manifest.seq < 3:     # its frame is written; it waits for the fsync
        pass
    go.set()
    owner.join(10)
    waiter.join(10)
    monkeypatch.undo()
    assert isinstance(out["owner"], OSError) and isinstance(out["waiter"], OSError), out
    e.close()


@pytest.mark.parametrize("sealed_ok", [True, False])
def test_an_append_racing_a_close_learns_whether_it_is_durable(tmp_path, monkeypatch, sealed_ok):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("ok")])
    waiting, go = threading.Event(), threading.Event()
    real = ns._durably_written

    def late(*a):
        waiting.set()
        go.wait(10)
        return real(*a)

    monkeypatch.setattr(ns, "_durably_written", late)
    out = {}

    def write():
        try:
            out["r"] = ns.append([rec("racing")])
        except Exception as ex:  # noqa: BLE001
            out["r"] = ex

    t = threading.Thread(target=write)
    t.start()
    assert waiting.wait(10)
    if not sealed_ok:
        failing_wal_fsync(monkeypatch)
    ns.close()
    go.set()
    t.join(10)
    monkeypatch.undo()
    e.close()
    if sealed_ok:
        assert isinstance(out["r"], int), out
        assert reopened(root) == ["ok", "racing"]
    else:
        assert isinstance(out["r"], OSError), out


def test_a_seal_waits_for_the_fsync_in_flight(tmp_path, monkeypatch):
    """Sealed under it, the fsync published its offset into the new log, whose
    first writes were then acked unsynced - and its failure was dropped."""
    e = StorageEngine(str(tmp_path / "d"))
    ns = e.namespace("n1")
    ns.append([rec("x" * 5000)])
    inside, go = threading.Event(), threading.Event()

    def sync(self):
        inside.set()
        go.wait(10)

    with monkeypatch.context() as mp:
        mp.setattr(LocalLogWriter, "sync", sync)
        t = threading.Thread(target=lambda: ns.append([rec("y" * 5000)]))
        t.start()
        assert inside.wait(10)
        fold = threading.Thread(target=lambda: ns.compact(force=True))
        fold.start()
        fold.join(0.5)
        assert fold.is_alive() and ns._log_gen == 0, "sealed under an fsync in flight"
        go.set()
        t.join(10)
        fold.join(10)
    assert not t.is_alive() and not fold.is_alive()
    assert ns._synced_pos == 0 and len(contents(ns)) == 2
    e.close()


@pytest.mark.parametrize("fold", ["rotate", "compact"])
def test_a_failed_fsync_is_not_acked_when_a_fold_races_it(tmp_path, monkeypatch, fold):
    """The fsync fails while a fold - whose commit fails too, the same disk -
    seals the log: its only copy is still the log no fsync covered."""
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("before")])
    good = os.path.getsize(f"{root}/ns/n1/wal")
    folded: list = []

    def run():
        try:
            folded.append(getattr(ns, fold)())
        except OSError as ex:
            folded.append(ex)

    t = threading.Thread(target=run)
    with monkeypatch.context() as mp:
        fail_manifest(mp)

        def sync(self):
            if not folded and not t.is_alive():
                t.start()
                t.join(0.5)
            raise OSError(errno.EIO, "Input/output error")

        mp.setattr(LocalLogWriter, "sync", sync)
        with pytest.raises(OSError):
            ns.append([rec("victim")])
        t.join(10)
    assert isinstance(folded[0], OSError), folded
    # the pages the kernel dropped: a crash now leaves what a good fsync covered
    dst = crashed_copy(root, tmp_path)
    os.truncate(f"{dst}/ns/n1/wal", good)
    assert reopened(dst) == ["before"]
    # and the log takes no further frame before it is folded into new files
    assert ns._wal_suspect
    ns.append([rec("next")])
    assert not ns._wal_suspect
    assert {"before", "next"} <= set(reopened(crashed_copy(root, tmp_path)))
    e.close()


# ------------------------------------- durability-4, -5: locks are not leaked


def test_a_full_disk_while_the_lock_is_written_does_not_leak_it(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    real = os.write

    def write(fd, data):
        if os.readlink(f"/proc/self/fd/{fd}").endswith("/.owner"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fd, data)

    monkeypatch.setattr(os, "write", write)
    with pytest.raises(OSError) as ei:
        e.namespace("n1")
    assert ei.value.errno == errno.ENOSPC
    monkeypatch.undo()
    assert not fds_under(root)
    assert opens_elsewhere(root, "n1") == "opened"
    e.namespace("n1").append([rec("x")])
    e.close()


def test_an_index_that_cannot_be_created_does_not_leak_the_lock(tmp_path, monkeypatch):
    import memd.storage.engine as eng

    root = str(tmp_path / "d")
    e = StorageEngine(root)
    with monkeypatch.context() as mp:
        def full(*a, **kw):
            raise OSError(errno.ENOSPC, "No space left on device")
        mp.setattr(eng, "NamespaceIndex", full)
        with pytest.raises(OSError):
            e.namespace("n1")
    assert not fds_under(root)
    e.namespace("n1")
    e.close()


@pytest.mark.parametrize("how", ["close", "evict", "store"])
def test_a_failed_commit_at_close_releases_everything(tmp_path, monkeypatch, how):
    root = str(tmp_path / "d")
    e = StorageEngine(root, max_open_namespaces=1)
    ns = e.namespace("n1")
    ns.append([rec("x")])
    fail_manifest(monkeypatch, prefix="ns/n1/")
    if how == "store":
        with pytest.raises(OSError):
            ns.close()
    elif how == "evict":
        e.namespace("other")
    else:
        e.close()
    monkeypatch.undo()
    assert not [p for p in fds_under(root) if "n1" in p]
    assert opens_elsewhere(root, "n1") == "opened"
    e.close()
    assert reopened(root, cold=False) == ["x"]
    with pytest.raises(NamespaceClosedError):
        ns.append([rec("late")])


def test_a_second_close_never_commits(tmp_path, monkeypatch):
    """After a close that failed to commit, another process may hold it."""
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append([rec("x")])
    fail_manifest(monkeypatch)
    with pytest.raises(OSError):
        ns.close()
    monkeypatch.undo()
    before = open(f"{root}/ns/n1/manifest.json", "rb").read()
    ns.close()
    assert open(f"{root}/ns/n1/manifest.json", "rb").read() == before
    e.close()


def test_memory_close_closes_the_other_namespaces_too(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    m = Memory(root, encrypt=False, config={"embedder": "hash"})
    m.remember("a", user_id="u")
    m.remember("b", user_id="u", namespace="other")
    fail_manifest(monkeypatch, prefix="ns/default/")
    with pytest.raises(OSError):
        m.close()
    monkeypatch.undo()
    assert not [p for p in fds_under(root) if p.endswith(".owner")]


# --------------------------------------------- durability-6: missing segments


def with_a_missing_segment(root: str, away: str):
    e = StorageEngine(root)
    ns = e.namespace("n1")
    first, victim = rec("first"), rec("victim")
    ns.append([first, victim])
    name = ns.rotate()
    ns.append([rec("second")])
    ns.rotate()
    e.close()
    os.rename(f"{root}/ns/n1/{name}", away)
    shutil.rmtree(f"{root}/_cache")
    return name, victim


@pytest.mark.parametrize("compacted", [True, False])
@pytest.mark.parametrize("cold", [True, False])
def test_a_missing_segment_is_reported_kept_and_served_again(tmp_path, caplog, compacted, cold):
    root, away = str(tmp_path / "d"), str(tmp_path / "away")
    name, victim = with_a_missing_segment(root, away)

    e = StorageEngine(root)
    with caplog.at_level("WARNING"):
        ns = e.namespace("n1")
    assert name in caplog.text and "missing" in caplog.text
    assert any("memd_storage_parse_errors_total" in line and 'detail="missing"' in line
               for line in METRICS.render_prometheus().splitlines())
    ns.append_op({"op": "hard_delete", "id": victim.id, "at": 1, "deadline": 0})
    if compacted:
        ns.compact()
        assert name in [s["name"] for s in ns.manifest.segments]
    e.close()
    os.rename(away, f"{root}/ns/n1/{name}")
    # (the delete made meanwhile still applies)
    assert reopened(root, cold=cold) == ["first", "second"]
    assert os.path.exists(f"{root}/ns/n1/{name}")


@pytest.mark.parametrize("fault", ["missing", "damaged"])
@pytest.mark.parametrize("compacted", [True, False])
def test_an_export_says_that_a_segment_is_not_in_it(tmp_path, fault, compacted):
    root = str(tmp_path / "d")
    m = Memory(root, config={"embedder": "hash"}, encrypt=False)
    try:
        m.remember("first", user_id="u")
        ns = m.engine.namespace("default")
        name = ns.rotate()
        m.remember("second", user_id="u")
        ns.rotate()
        assert m.export_stream().skipped == 0
        path = glob.glob(f"{root}/**/{name}", recursive=True)[0]
        if fault == "missing":
            os.rename(path, str(tmp_path / "away"))
        else:
            with open(path, "r+b") as f:
                f.write(b"\0" * 40)
        if compacted:
            m.compact()
        st = m.export_stream()
        assert st.skipped_frames == [{"log": f"ns/default/{name}", "at": 0, "fault": fault}]
        assert st.skipped == m.last_export_skipped_frames == 1
        body = b"".join(st)
        assert b"second" in body and b"first" not in body
        audited = [x for x in m.audit.read() if x["action"] == "export"][-1]
        assert audited["detail"]["skipped_frames"] == st.skipped_frames
        if compacted:   # (before it, a replica refuses: the fold may just have moved)
            from memd.storage.engine import StorageEngine as Engine
            r = Engine(m.engine.store.root, read_only=True, cache_dir=str(tmp_path / "rc"))
            try:
                assert r.namespace("default").export_records()[1] == st.skipped_frames
            finally:
                r.close()
    finally:
        m.close()


def test_a_segment_restored_under_a_running_process_is_served_after_a_compaction(tmp_path):
    root, away = str(tmp_path / "d"), str(tmp_path / "away")
    name, victim = with_a_missing_segment(root, away)
    e = StorageEngine(root)
    ns = e.namespace("n1")
    os.rename(away, f"{root}/ns/n1/{name}")
    ns.compact()
    assert ns.index.get_many([victim.id])
    e.close()
    assert reopened(root, cold=False) == ["first", "second", "victim"]


def test_an_operator_can_give_up_on_a_missing_segment(tmp_path):
    root, away = str(tmp_path / "d"), str(tmp_path / "away")
    name, victim = with_a_missing_segment(root, away)
    e = StorageEngine(root)
    ns = e.namespace("n1")
    ns.append_op({"op": "hard_delete", "id": victim.id, "at": 1, "deadline": 0})
    ns.compact()
    assert ns.pending_hard_deletes == 1
    assert ns.drop_missing_segments() == [name]
    assert ns.pending_hard_deletes == 0 and contents(ns) == ["second"]
    assert ns.drop_missing_segments() == []
    e.close()
    man = json.load(open(f"{root}/ns/n1/manifest.json"))
    assert name not in [s["name"] for s in man["segments"]]


# ------------------------------------------ durability-8: directory entries


def test_a_new_log_syncs_its_directory_before_the_first_ack(tmp_path, monkeypatch):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    r = rec("a")
    ns.append([r])
    ns.rotate()
    real, seen = os.fsync, []

    def fsync(fd):
        seen.append(os.readlink(f"/proc/self/fd/{fd}"))
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    ns_dir = f"{root}/ns/n1"
    ns.append([rec("b")])
    assert ns_dir in seen and f"{ns_dir}/wal" in seen
    seen.clear()
    ns.append([rec("c")])
    assert seen == [f"{ns_dir}/wal"], "a directory fsync per write"
    seen.clear()
    ns.append_op({"op": "tombstone", "id": r.id, "at": 1})
    assert ns_dir in seen
    seen.clear()
    e.namespace("new")
    assert f"{root}/ns" in seen, "the namespace's own directory entry"
    e.close()

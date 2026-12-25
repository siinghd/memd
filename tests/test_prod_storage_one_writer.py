"""Production readiness, one writer: a second Memory in the SAME process, and
a child that inherited a Memory through a fork.

Both used to pass the single-writer check - the lock was counted per process,
and a fork copies it - and then wrote the log beside the first writer.
"""
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
import warnings

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memd import Memory  # noqa: E402
from memd.core.schema import Kind, MemoryRecord  # noqa: E402
from memd.storage.engine import NamespaceBusyError, StorageEngine  # noqa: E402
from memd.storage.objectstore import LeaseLostError  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
CFG = {"embedder": "hash"}


def drop_indexes(root: str) -> None:
    for f in glob.glob(root + "/**/*.sqlite*", recursive=True):
        os.remove(f)


def assert_served(root: str, ids: list[str]) -> None:
    """Every id is in the log, and in an index rebuilt from it."""
    drop_indexes(root)
    m = Memory(root, config=CFG)
    try:
        exported = m.export_jsonl().decode()
        assert not [i for i in ids if i not in exported], "acked, and not in the log"
        assert not [i for i in ids if m.get(i) is None], "acked, and not served"
    finally:
        m.close()


# --------------------------------------------- two Memory objects, one process


def test_two_memories_on_one_path_lose_nothing(tmp_path):
    root = str(tmp_path / "d")
    a = Memory(root, config=CFG)
    ids = list(a.add("alpha before", session_id="s", user_id="u"))
    b = Memory(root, config=CFG)
    ids += b.add("beta before", session_id="t", user_id="u")
    b.close_session("t", user_id="u")      # folds the log and unlinks it
    ids += [a.add(f"alpha acked {i}", session_id="s", user_id="u")[0] for i in range(10)]
    assert all(b.get(i) is not None for i in ids)
    a.close()
    ids += b.add("beta after a closed", user_id="u")   # b takes the namespace over
    b.close()
    assert_served(root, ids)


def test_a_second_memory_without_forwarding_is_refused(tmp_path):
    root = str(tmp_path / "d")
    a = Memory(root, config=CFG, forwarding="off")
    with pytest.raises(NamespaceBusyError, match="another Memory of this process"):
        Memory(root, config=CFG, forwarding="off")
    a.add("still the writer", user_id="u")
    a.close()
    Memory(root, config=CFG, forwarding="off").close()


def test_a_store_dropped_without_a_close_releases_its_lock(tmp_path):
    import gc

    e = StorageEngine(str(tmp_path / "d"))
    e.namespace("n1")
    del e
    gc.collect()
    e = StorageEngine(str(tmp_path / "d"))
    e.namespace("n1")
    e.close()


@pytest.mark.parametrize("forwarding", ["auto", "off"])
def test_a_data_directory_created_again_is_not_busy(tmp_path, forwarding):
    """rm -rf the directory, then a new Memory on it, with the old one never
    closed (a notebook, a test fixture): the old lock guards a deleted file."""
    root = str(tmp_path / "d")
    old = Memory(root, config=CFG, forwarding=forwarding)
    for i in range(4):      # (its checkpoint is newer than the new store's)
        old.add(f"old {i}", user_id="u")
        old.ns.rotate()
    shutil.rmtree(root)
    os.mkdir(root)
    t0 = time.monotonic()
    new = Memory(root, config=CFG, forwarding=forwarding)
    ids = list(new.add("new zero", session_id="s", user_id="u"))
    assert time.monotonic() - t0 < 15, "it waited for a writer that does not exist"
    new.close_session("s", user_id="u")
    new.ns.rotate()
    # the old store neither writes, nor deletes, nor unlocks the new one's
    old.close()
    with pytest.raises(NamespaceBusyError):
        Memory(root, config=CFG, forwarding="off")
    ids += new.add("new one", user_id="u")
    new.close()
    assert_served(root, ids)


def test_a_store_whose_directory_was_deleted_refuses_writes(tmp_path):
    root = str(tmp_path / "d")
    e = StorageEngine(root)
    ns = e.namespace("n1")
    r = MemoryRecord.create(namespace="n1", kind=Kind.RAW_EVENT, content="x")
    ns.append([r])
    shutil.rmtree(f"{root}/ns")
    with pytest.raises(LeaseLostError):
        ns.append([r])          # it would go to the deleted log
    e.namespace("n1").append([r])       # opened again, on a new one
    e.close()
    e = StorageEngine(root)
    assert len(e.namespace("n1").export_records()[0]) == 1
    e.close()


# ------------------------------------------------------------------- a fork


def in_child(fn, timeout: int = 40) -> str:
    """Run `fn` in a forked child: what it returned, or its error's name."""
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)   # fork with threads: the point
        pid = os.fork()
    if pid == 0:
        signal.alarm(timeout)
        try:
            out = str(fn())
        except BaseException as ex:  # noqa: BLE001
            out = f"{type(ex).__name__}: {ex}"
        os.write(w, out.encode())
        os._exit(0)
    os.close(w)
    try:
        with os.fdopen(r, "rb") as f:
            out = f.read().decode()
    finally:
        _, status = os.waitpid(pid, 0)
    assert status == 0, f"the child died with status {status} (14: it hung)"
    return out


CALLS = {
    "add": lambda m: m.add("child", user_id="u"),
    "get": lambda m: m.get("x"),
    "search": lambda m: m.search("x", user_id="u"),
    "eventual search": lambda m: m.search("x", user_id="u", consistency="eventual"),
    "delete": lambda m: m.delete("x"),
    "export": lambda m: m.export_jsonl(),
    "stats": lambda m: m.stats(),
    "compact": lambda m: m.compact(),
    "close_session": lambda m: m.close_session("s", user_id="u"),
    "flush": lambda m: m.flush(),
}


@pytest.mark.parametrize("forwarding", ["auto", "off"])
def test_a_memory_opened_before_a_fork_is_refused_in_the_child(tmp_path, forwarding):
    root = str(tmp_path / "d")
    m = Memory(root, config=CFG, forwarding=forwarding)
    ids = list(m.add("parent", session_id="s", user_id="u"))

    def child():
        bad = []
        for name, call in CALLS.items():
            try:
                call(m)
                bad.append(f"{name}: ran")
            except RuntimeError as ex:
                if type(ex).__name__ != "ForkedProcessError" or "after the fork" not in str(ex):
                    bad.append(f"{name}: {ex!r}")
        m.close()       # returns, and leaves the parent's locks alone
        return bad

    assert in_child(child) == "[]"
    ids += m.add("parent after", user_id="u")
    with pytest.raises(NamespaceBusyError):
        Memory(root, config=CFG, forwarding="off")
    m.close()
    assert_served(root, ids)


def test_a_new_memory_in_the_child_writes_through_the_parent(tmp_path):
    root = str(tmp_path / "d")
    m = Memory(root, config=CFG)
    ids = list(m.add("parent zero", session_id="s", user_id="u"))

    def child():
        c = Memory(root, config=CFG)
        got = [c.add(f"child acked {i}", session_id="k", user_id="u")[0] for i in range(20)]
        assert all(c.get(i) is not None for i in got)
        c.close()
        return ",".join(got)

    got = in_child(child).split(",")
    assert len(got) == 20, got
    m.close_session("s", user_id="u")
    m.close()
    assert_served(root, ids + got)


def test_a_child_does_not_keep_the_namespace_after_the_parent(tmp_path):
    """The parent dies without a close while its child lives on."""
    root = str(tmp_path / "d")
    code = (
        f"import os, sys, time, warnings; sys.path.insert(0, {SRC!r})\n"
        "warnings.simplefilter('ignore')\n"
        "from memd import Memory\n"
        f"m = Memory({root!r}, config={CFG!r}); m.add('one', user_id='u')\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.close(1); os.close(2); time.sleep(60); os._exit(0)\n"
        "print(pid, flush=True); os._exit(0)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    pid = int(out.stdout)
    try:
        m = Memory(root, config=CFG, forwarding="off")
        assert b"one" in m.export_jsonl()
        m.close()
    finally:
        os.kill(pid, signal.SIGKILL)

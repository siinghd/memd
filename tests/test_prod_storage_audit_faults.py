"""Production readiness, the audit ledger while its store fails: a flush that
fails breaks no chain, and the entries it could not write are written by the
next one that succeeds."""
import errno
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memd import Memory  # noqa: E402
from memd.metrics import METRICS  # noqa: E402
from memd.storage.audit import AuditLog, BufferedAuditLog, read_verified  # noqa: E402
from memd.storage.crypto import LocalKeyEnvelope  # noqa: E402
from memd.storage.objectstore import LocalObjectStore, ObjectStore  # noqa: E402

KEY = "ns/n/audit"


class Failing(LocalObjectStore):
    """Its next `left` appends to a ledger raise, after `lands` of the bytes
    ("none", "half" or "all") reached the file and stayed there."""
    left = 0
    lands = "none"

    def append(self, key, data):
        if self.left and key.endswith("audit"):
            self.left -= 1
            n = {"none": 0, "half": len(data) // 2, "all": len(data)}[self.lands]
            if n:
                super().append(key, data[:n])
            raise OSError(errno.ENOSPC, "No space left on device")
        return super().append(key, data)


class FailingObjects(Failing):
    """(as an object store: an append is whole or absent, and one that
    timed out may be either)"""
    open_log = ObjectStore.open_log


def _dropped() -> float:
    return sum(e["value"] for e in METRICS.snapshot()["counters"].get("memd_audit_entries_dropped_total", []))


def _targets(log) -> list[str]:
    return [e["target"] for e in log.read()]


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("cls,lands", [(Failing, "none"), (Failing, "half"), (Failing, "all"),
                                       (FailingObjects, "none"), (FailingObjects, "all")])
def test_a_failed_flush_keeps_the_chain_and_the_entries(tmp_path, cls, lands, encrypted):
    store = cls(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "k")) if encrypted else None
    log = BufferedAuditLog(store, KEY, env, flush_every=2)
    want = []

    def append(n):
        for _ in range(n):
            want.append(f"t{len(want)}")
            log.append("a", "add", want[-1])

    append(2)
    store.left, store.lands = 2, lands
    append(4)                       # two flushes, both fail
    assert store.left == 0
    append(3)
    assert log.verify()
    assert _targets(log) == want
    log.flush()
    again = BufferedAuditLog(store, KEY, env, flush_every=1)      # a restart
    append = again.append
    append("a", "add", "last")
    assert again.verify() and _targets(again) == want + ["last"]
    assert read_verified(store, KEY, env).ok


def test_what_a_failed_flush_left_is_cut_before_the_next_open_too(tmp_path):
    """The process ends while its store still fails."""
    store = Failing(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, flush_every=1)
    log.append("a", "add", "t0")
    store.left, store.lands = 1, "half"
    log.append("a", "add", "t1")
    again = BufferedAuditLog(store, KEY, flush_every=1)
    again.append("a", "add", "t2")
    assert again.verify() and _targets(again) == ["t0", "t2"]


def test_a_store_that_stays_broken_costs_the_newest_entries_not_the_chain(tmp_path, monkeypatch):
    monkeypatch.setattr(BufferedAuditLog, "MAX_KEPT", 10, raising=False)
    store = Failing(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, flush_every=4)
    store.left = 10 ** 9
    before = _dropped()
    for i in range(25):
        log.append("a", "add", f"t{i}")
    assert len(log._buffer) == 10, "the memory it takes has a limit"
    assert _dropped() - before == 15
    store.left = 0
    log.flush()                     # (or the append that the next one is due at)
    log.append("a", "add", "after")
    assert log.verify()
    got = _targets(log)
    assert got == [f"t{i}" for i in range(10)] + ["after"]


def test_a_failed_append_of_the_plain_log_does_not_move_its_chain(tmp_path):
    store = Failing(str(tmp_path / "s"))
    log = AuditLog(store, KEY)
    log.append("a", "add", "t0")
    for lands in ("none", "half", "all"):
        store.left, store.lands = 1, lands
        with pytest.raises(OSError):
            log.append("a", "add", "lost")
    log.append("a", "add", "t1")
    assert log.verify() and _targets(log) == ["t0", "t1"]


def test_a_disk_that_was_full_for_a_moment_does_not_break_the_ledger(tmp_path, monkeypatch):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "audit_flush_every": 1})
    try:
        real, left = LocalObjectStore.append, {"n": 0}

        def append(self, key, data):
            if left["n"] and key.endswith("/audit"):
                left["n"] -= 1
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(self, key, data)

        monkeypatch.setattr(LocalObjectStore, "append", append)
        ids = []
        for n in (0, 1, 0):
            left["n"] = n
            ids += m.add(f"note {len(ids)}", user_id="u")
        assert m.audit.verify()
        assert [e["target"] for e in m.audit.read() if e["action"] == "add"] == ids
    finally:
        m.close()

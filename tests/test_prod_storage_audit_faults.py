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


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("lands", ["none", "all"])
def test_a_failed_append_of_the_plain_log_to_an_object_store_keeps_the_chain(tmp_path, lands, encrypted):
    """Nobody knows whether it landed: the next append writes it first."""
    store = FailingObjects(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "k")) if encrypted else None
    log = AuditLog(store, KEY, env)
    log.append("a", "add", "t0")
    store.left, store.lands = 2, lands
    with pytest.raises(OSError):
        log.append("a", "add", "t1")
    assert AuditLog(store, KEY, env).verify()         # (the process ended here)
    with pytest.raises(OSError):
        log.append("a", "add", "never tried")         # the write of t1 fails again
    log.append("a", "add", "t2")
    assert log.verify() and _targets(log) == ["t0", "t1", "t2"]
    again = AuditLog(store, KEY, env)
    again.append("a", "add", "t3")
    assert again.verify() and _targets(again) == ["t0", "t1", "t2", "t3"]


def test_the_synchronous_mode_is_synchronous_again_once_the_store_works(tmp_path, monkeypatch):
    monkeypatch.setattr(BufferedAuditLog, "MAX_KEPT", 10)
    store = Failing(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, flush_every=1)
    store.left = 10 ** 9
    for i in range(12):
        log.append("a", "add", f"t{i}")
    store.left = 0
    log.append("a", "add", "after")
    # what the store has, not log.read(): that flushes first
    assert [e["target"] for e in read_verified(store, KEY).entries] == [f"t{i}" for i in range(10)] + ["after"]


@pytest.mark.parametrize("cls,lands", [(Failing, "none"), (Failing, "half"), (FailingObjects, "all")])
def test_a_long_backlog_is_written_in_bounded_parts(tmp_path, caplog, cls, lands):
    store = cls(str(tmp_path / "s"))
    offered = []
    real = store.append

    def append(key, data):
        offered.append(data.count(b"\n"))
        return real(key, data)

    store.append = append
    log = BufferedAuditLog(store, KEY, flush_every=1)
    store.left, store.lands = 600, lands
    want = [f"t{i}" for i in range(600)]
    for t in want:
        log.append("a", "add", t)
    assert max(offered) <= 128, "a broken store is offered the whole backlog for every operation"
    assert not caplog.records, "nor does the log get a line for every operation"

    # it works for two parts, then fails again, and the process ends there
    calls = {"n": 0}

    def flaky(key, data):
        calls["n"] += 1
        if calls["n"] > 2:
            store.left = 1
        return append(key, data)

    store.append = flaky
    log.flush()
    store.append, store.left = append, 0
    again = BufferedAuditLog(store, KEY, flush_every=1)
    assert again.verify()
    got = _targets(again)
    assert got == want[:len(got)] and len(got) >= 256
    del again

    log.append("a", "add", "after")
    assert not log._buffer and max(offered) <= 128
    again = BufferedAuditLog(store, KEY, flush_every=1)
    again.append("a", "add", "last")
    assert again.verify() and _targets(again) == want + ["after", "last"]


def test_a_backlog_goes_into_one_segment_when_the_ledger_rotates(tmp_path):
    """Its entries say how much of the ledger they were sealed behind was
    durable, which is not true of the file that a rotation starts."""
    store = Failing(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, flush_every=1)
    log.rotate_bytes = 2000
    store.left = 300
    for i in range(301):
        log.append("a", "add", f"t{i}")
    assert log._segments == 1 and store.size(KEY) == 0
    log.append("a", "add", "after")
    assert log.verify() and _targets(log) == [f"t{i}" for i in range(301)] + ["after"]


def _break_ledgers(monkeypatch) -> dict:
    real, broken = LocalObjectStore.append, {"on": False}

    def append(self, key, data):
        if broken["on"] and key.endswith("/audit"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, key, data)

    monkeypatch.setattr(LocalObjectStore, "append", append)
    return broken


def _adds(m, ns) -> list[str]:
    return [e["target"] for e in m._audit_for(ns).read() if e["action"] == "add"]


def test_a_ledger_that_cannot_be_written_is_not_put_away(tmp_path, monkeypatch):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "audit_flush_every": 1, "audit_max_open": 2})
    try:
        broken = _break_ledgers(monkeypatch)
        broken["on"] = True
        before = _dropped()
        ids = {f"t{i}": m.add("a note", namespace=f"t{i}") for i in range(1, 5)}
        broken["on"] = False
        for ns, want in ids.items():
            assert _adds(m, ns) == want
            assert m._audit_for(ns).verify()
        assert _dropped() == before
        m.add("a note", namespace="t5")
        assert len(m._audits) <= 2, "they go once they are written"
    finally:
        m.close()


def test_ledgers_that_cannot_be_written_have_a_limit_and_their_loss_is_counted(tmp_path, monkeypatch):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "audit_flush_every": 1, "audit_max_open": 2})
    try:
        monkeypatch.setattr(Memory, "AUDIT_KEPT_OPEN", 3, raising=False)
        broken = _break_ledgers(monkeypatch)
        broken["on"] = True
        before = _dropped()
        for i in range(10):
            m._audit_for(f"x{i}").append("a", "add", f"e{i}")
        assert len(m._audits) == 5
        kept = sum(len(log._buffer) for log in m._audits.values())
        assert kept + _dropped() - before == 10
    finally:
        m.close()


@pytest.mark.parametrize("how", ["evicted", "lost", "closed"])
def test_what_a_closing_namespace_cannot_write_is_counted(tmp_path, monkeypatch, how):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "audit_flush_every": 1})
    try:
        broken = _break_ledgers(monkeypatch)
        broken["on"] = True
        before = _dropped()
        log = m._audit_for("t1")
        for i in range(3):
            log.append("a", "add", f"e{i}")
        if how == "closed":
            m.close()
        else:
            m._namespace_closing("t1", lost=how == "lost")
        assert _dropped() - before == 3
        broken["on"] = False
        if how == "evicted":
            log.append("a", "add", "late")      # by a call that still had the ledger
            assert _dropped() - before == 4
            m._audit_for("t1").append("a", "add", "new")
            assert _adds(m, "t1") == ["new"] and m._audit_for("t1").verify()
    finally:
        broken["on"] = False
        m.close()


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


# ------------------------------------------------------------------ rotation


class FailingDelete(LocalObjectStore):
    """Emptying the live ledger raises `left` times: after it did it, or not."""
    left = 0
    done = True

    def truncate(self, key, size):
        if self.left and key == KEY:
            self.left -= 1
            if self.done:
                super().truncate(key, size)
            raise OSError(errno.EIO, "I/O error")
        return super().truncate(key, size)


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("done", [False, True])
def test_a_rotation_that_fails_to_empty_the_ledger_loses_nothing(tmp_path, encrypted, done):
    store = FailingDelete(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "k")) if encrypted else None
    log = BufferedAuditLog(store, KEY, env, flush_every=1)
    log.rotate_bytes = 1500
    store.left, store.done = 3, done
    want = [f"t{i}" for i in range(40)]
    for t in want:
        log.append("a", "add", t)
    assert store.left == 0
    assert _targets(log) == want and log.verify()
    again = BufferedAuditLog(store, KEY, env, flush_every=1)
    assert _targets(again) == want and again.verify()


def test_a_ledger_that_cannot_be_emptied_for_long_still_prunes_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store = FailingDelete(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, None, flush_every=1)
    log.rotate_bytes = 1500
    for i in range(200):
        if i == 60:
            assert log._pruned
            store.left, store.done = 5, False
        log.append("a", "add", f"t{i}")
        got = _targets(log)
        assert got == [f"t{k}" for k in range(i + 1 - len(got), i + 1)] and log.verify()
        assert len(got) == i + 1 or log._segments - log._pruned >= 2
    assert store.left == 0 and log._pruned == log._segments - 3
    assert sorted(k for k in store.list("ns/n") if k[-1].isdigit()) == [
        log._seg_key(n) for n in range(log._pruned, log._segments)]


def test_a_ledger_that_cannot_be_emptied_keeps_its_older_segments(tmp_path, monkeypatch):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store = FailingDelete(str(tmp_path / "s"))
    log = BufferedAuditLog(store, KEY, None, flush_every=1)
    log.rotate_bytes = 1500
    n = 0
    while log._segments < 1:
        log.append("a", "add", f"t{n}")
        n += 1
    store.left, store.done = 10 ** 9, False
    for i in range(n, n + 30):
        log.append("a", "add", f"t{i}")
    assert _targets(log) == [f"t{i}" for i in range(n + 30)] and log.verify()


def test_an_entry_for_a_ledger_that_was_put_away_is_counted(tmp_path):
    log = BufferedAuditLog(LocalObjectStore(str(tmp_path / "s")), KEY, None)
    log.discard()
    before = _dropped()
    log.append("a", "add", "late")
    assert _dropped() == before + 1 and not log.waiting()


@pytest.mark.parametrize("encrypted", [False, True])
def test_a_prune_whose_sidecar_is_lost_keeps_the_chain(tmp_path, monkeypatch, encrypted):
    """The segment is gone and the ledger is empty, but the sidecar is the
    one from before the prune."""
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store = LocalObjectStore(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "keys")) if encrypted else None
    full = []

    def opened():
        log = AuditLog(store, "ns/n/audit", env, rotate_bytes=1200)
        return log
    delete, put = store.delete, store.put_hint

    def put_hint(key, data):
        if full:
            raise OSError(28, "no space")
        return put(key, data)
    monkeypatch.setattr(store, "delete", lambda key: (delete(key), full.append(key)))
    monkeypatch.setattr(store, "put_hint", put_hint)
    log = opened()
    while not full:
        log.append("u", "add", "t")
    assert log.verify()
    full.clear()
    n = len(log.read())
    assert opened().verify()
    opened().append("u", "add", "t")
    assert opened().verify()
    assert len(opened().read()) == n + 1


class Killed(BaseException):
    pass


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("times", [1, 2, 3])
@pytest.mark.parametrize("how", ["killed", "refused", "killed after"])
def test_prunes_that_did_not_finish_are_done_in_order(tmp_path, monkeypatch, how, times, encrypted):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store = LocalObjectStore(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "keys")) if encrypted else None
    real, n = store.delete, 0

    def opened():
        return AuditLog(store, KEY, env, rotate_bytes=900)

    def whole(log):
        got = _targets(log)
        assert log.verify() and got == [f"t{i}" for i in range(n - len(got), n)]
        assert log._segments - log._pruned >= min(3, log._segments)

    def rotate(log):
        nonlocal n
        segs = log._segments
        while log._segments == segs:
            n += 1
            log.append("u", "add", f"t{n - 1}")

    def fails(key):
        if how == "refused":
            raise OSError(errno.EIO, "I/O error")
        if how == "killed after":
            real(key)
        raise Killed
    log = opened()
    while log._segments < 4:
        rotate(log)
    for _ in range(times):
        store.delete = fails
        try:
            rotate(log)
        except Killed:
            log = opened()
        store.delete = real
        whole(log)
        whole(opened())
    for _ in range(times + 1):
        rotate(log)
        whole(log)
        whole(opened())
    # nothing is left behind, and no more than the bound
    assert sorted(k for k in store.list("ns/n") if k[-1].isdigit()) == [
        log._seg_key(i) for i in range(log._segments - 3, log._segments)]


@pytest.mark.parametrize("encrypted", [False, True])
def test_a_prune_whose_answer_is_lost_moves_the_anchor(tmp_path, monkeypatch, encrypted):
    monkeypatch.setattr(AuditLog, "KEEP_SEGMENTS", 3)
    store = LocalObjectStore(str(tmp_path / "s"))
    env = LocalKeyEnvelope(str(tmp_path / "keys")) if encrypted else None
    real, lost = store.delete, []

    def delete(key):
        real(key)
        lost.append(key)
        raise OSError(errno.ETIMEDOUT, "read timed out")
    store.delete = delete
    log = AuditLog(store, KEY, env, rotate_bytes=900)
    while not lost:
        log.append("u", "add", "t")
    assert log.verify()
    assert AuditLog(store, KEY, env, rotate_bytes=900).verify()


class Parts(LocalObjectStore):
    """An object store: a log is parts, and a delete of them can stop half way."""
    open_log = ObjectStore.open_log

    def __init__(self, root, left):
        super().__init__(root)
        self.left, self.parts = left, {}

    def append(self, key, data):
        parts = self.parts.setdefault(key, [])
        parts.append((parts[-1][0] + 1 if parts else 1, data))
        self.put(key, b"".join(d for _, d in parts))
        return self.size(key)

    def log_bound(self, key):
        parts = self.parts.get(key)
        return parts[-1][0] + 1 if parts else None

    def delete_log(self, key, upto):
        old = [p for p in self.parts[key] if p[0] < upto]
        new = [p for p in self.parts[key] if p[0] >= upto]
        kept, self.left = self.left(old) if self.left else [], None
        self.parts[key] = kept + new
        self.put(key, b"".join(d for _, d in self.parts[key]))
        if kept:
            raise OSError(5, "a part was not deleted")


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("left", ["oldest", "middle", "newest"])
def test_a_rotation_on_an_object_store_that_stops_half_way_keeps_the_chain(tmp_path, left, encrypted):
    env = LocalKeyEnvelope(str(tmp_path / "keys")) if encrypted else None
    store = Parts(str(tmp_path / "s"), {"oldest": lambda p: p[:1], "middle": lambda p: p[1:2],
                                        "newest": lambda p: p[-1:]}[left])

    def opened():
        return AuditLog(store, "ns/n/audit", env, rotate_bytes=1200)
    log, n = opened(), 0
    while store.left:
        log.append("u", "add", f"t{n}")
        n += 1
    assert store.size("ns/n/audit")   # (the process ends here)
    for _ in range(3):
        assert opened().verify()
        opened().append("u", "add", f"t{n}")
        n += 1
        assert _targets(opened()) == [f"t{i}" for i in range(n)]
        assert opened().verify()
    # (that delete is done: the next segment begins with no old entry)
    assert b"t0" not in opened()._decode(store.get("ns/n/audit"))

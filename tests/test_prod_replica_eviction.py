"""A replica can be closed (idle, or the table is full) between the moment a
read looks it up and the moment the read holds it. The read then raised
RuntimeError ("re-resolve it via the engine") to the application."""
import pytest

from memd import Memory
from memd.storage.replica import ReplicaUnavailableError

READS = {
    "search": lambda m, rid: [i.content for i in m.search("alpha").items] == ["alpha one"],
    "get": lambda m, rid: m.get(rid)["content"] == "alpha one",
    "find_ids": lambda m, rid: m.find_ids("alpha") == [rid],
    "session_raw_count": lambda m, rid: m.session_raw_count("s") == 1,
}


@pytest.fixture
def replica(tmp_path):
    root = str(tmp_path / "d")
    lead = Memory(root)
    rid = lead.add("alpha one", session_id="s")[0]
    lead.close()
    rep = Memory(root, read_only=True)
    yield rep, rid
    rep.close()


def _evict_after_lookup(rep, monkeypatch, times: int) -> list:
    """The next `times` lookups return a replica that is evicted at once."""
    evicted, look_up = [], rep.engine.reader

    def reader(*a, **kw):
        store, info = look_up(*a, **kw)
        if len(evicted) < times:
            evicted.append(store)
            with rep.engine._lock:
                rep.engine._replicas.pop(store.namespace, None)
            rep.engine._close_replica(store)
        return store, info
    monkeypatch.setattr(rep.engine, "reader", reader)
    return evicted


@pytest.mark.parametrize("read", READS)
def test_a_read_opens_an_evicted_replica_again(replica, monkeypatch, read):
    rep, rid = replica
    evicted = _evict_after_lookup(rep, monkeypatch, times=1)
    assert READS[read](rep, rid)
    assert len(evicted) == 1


def test_a_read_that_never_gets_a_replica_gives_up(replica, monkeypatch):
    # (the error that a router answers by sending the read to the writer)
    rep, _ = replica
    evicted = _evict_after_lookup(rep, monkeypatch, times=100)
    with pytest.raises(ReplicaUnavailableError):
        rep.search("alpha")
    assert 1 < len(evicted) < 10


def test_an_error_of_the_read_itself_is_not_retried(replica, monkeypatch):
    rep, _ = replica
    calls = []

    def fails(*a, **kw):
        calls.append(1)
        raise ReplicaUnavailableError("from the read")
    monkeypatch.setattr(rep, "_search", fails)
    with pytest.raises(ReplicaUnavailableError, match="from the read"):
        rep.search("alpha")
    assert len(calls) == 1

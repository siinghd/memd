"""Concurrent writers, the search cache, and the life of a Memory object."""
import gc
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import memd.engine.memory as mm
from memd.core.schema import now_ms
from memd.engine import forward as fw
from memd.engine.memory import Memory
from memd.pipeline.embedder import Embedder
from memd.storage.engine import _OWNER_FDS, NamespaceClosedError, owner_lock_path, read_owner_lock

CFG = {"embedder": "hash", "reranker": "none", "lexical_backend": "fts5"}


def _mem(root, **cfg) -> Memory:
    return Memory(str(root), encrypt=False, config={**CFG, **cfg})


def _together(fns):
    gate, errors = threading.Barrier(len(fns)), []

    def run(f):
        try:
            gate.wait()
            f()
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)
    ts = [threading.Thread(target=run, args=(f,)) for f in fns]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors


# ------------------------------------------------------------ supersedence

def _current(m, key, user):
    return m.ns.index.entity_cluster(key, scope=mm.Scope(user=user))


def test_concurrent_remembers_of_one_key_leave_one_current_fact(tmp_path):
    m = _mem(tmp_path / "d")
    cities = ["Berlin", "Paris", "Tokyo", "Quito"]
    try:
        for r in range(20):
            _together([lambda c=c: m.remember(f"lives in {c}", entity_keys=["user.city"], user_id=f"u{r}")
                       for c in cities])
            assert len(_current(m, "user.city", f"u{r}")) == 1
        assert not len(m._consolidation_locks), "an idle namespace keeps no lock"
    finally:
        m.close()


def test_concurrent_session_closes_leave_one_current_fact(tmp_path):
    m = _mem(tmp_path / "d")
    cities = ["Berlin", "Paris", "Tokyo", "Quito"]
    try:
        for r in range(10):
            for c in cities:
                m.add(f"I live in {c}", user_id=f"u{r}", session_id=f"{r}-{c}")
            _together([lambda c=c: m.close_session(f"{r}-{c}", user_id=f"u{r}") for c in cities])
            keys = {k for rec in m.ns.index.query_records(
                mm.IndexFilter(scope=mm.Scope(user=f"u{r}"), kinds=("fact",))) for k in rec.entity_keys}
            assert keys
            for k in keys:
                assert len(_current(m, k, f"u{r}")) == 1, k
    finally:
        m.close()


# ------------------------------------------------------------ the search cache

def test_a_search_inside_the_supersedence_window_is_not_served_later(tmp_path, monkeypatch):
    m = _mem(tmp_path / "d")
    try:
        m.remember("the city is Paris", entity_keys=["user.city"], user_id="u")
        real = m._apply_supersedence

        def apply(ns, pairs):
            m.search("which city", user_id="u")
            real(ns, pairs)
        monkeypatch.setattr(m, "_apply_supersedence", apply)
        m.remember("the city is Berlin", entity_keys=["user.city"], user_id="u")
        assert [i.content for i in m.search("which city", user_id="u").items] == ["the city is Berlin"]
    finally:
        m.close()


class _Gated(Embedder):
    name, kind, dim = "sem", "fastembed", 4

    def __init__(self):
        self.gate = threading.Event()

    def embed(self, texts):
        if "query" not in texts[0]:
            self.gate.wait(10)
        return np.array([[1, 0, 0, 0]] * len(texts), dtype=np.float32)


def test_a_vector_that_lands_makes_cached_searches_stale(tmp_path, monkeypatch):
    emb = _Gated()
    monkeypatch.setattr(mm, "resolve_embedder", lambda cfg: emb)
    m = _mem(tmp_path / "d")
    try:
        m.add("the automobile is crimson", user_id="u")
        q = "query vehicle colour"
        assert not m.search(q, user_id="u").items
        emb.gate.set()
        m.flush()
        assert len(m.search(q, user_id="u").items) == 1
    finally:
        emb.gate.set()
        m.close()


def test_epoch_bumps_are_not_lost(tmp_path):
    m = _mem(tmp_path / "d")
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        start = m._qepochs.get("x", 0)
        _together([lambda: [m._bump_epoch("x") for _ in range(5000)]] * 4)
        assert m._qepochs["x"] - start == 20_000
    finally:
        sys.setswitchinterval(old)
        m.close()


def _hits() -> float:
    return sum(x["value"] for x in mm.METRICS.snapshot()["counters"].get("memd_search_cache_hits_total", []))


def test_a_scheduled_fact_appears_when_its_time_comes(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        m.remember("The office door code is 4471", valid_from=now_ms() + 1500)
        m.remember("The office door code changes again", valid_from=now_ms() + 3_600_000)
        assert not m.search("office door code").items
        before = _hits()
        assert not m.search("office door code").items
        assert _hits() == before + 1, "until then the cache still serves"
        time.sleep(1.7)
        assert [i.content for i in m.search("office door code").items] == ["The office door code is 4471"]
        assert _hits() == before + 1
    finally:
        m.close()


# ------------------------------------------------------------ after close()

def _locks(root) -> list[str]:
    return [p for p in _OWNER_FDS.values() if str(root) in p]


def _other_process(root) -> str:
    code = ("from memd import Memory\n"
            f"m = Memory({str(root)!r}, encrypt=False, config={{'embedder': 'hash', 'reranker': 'none', "
            "'forward_wait_s': 5})\nprint(len(m.add('from another process')))\nm.close()\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ))
    return r.stdout.strip() or r.stderr[-400:]


CALLS = {
    "add": lambda m: m.add("late"),
    "add other namespace": lambda m: m.add("late", namespace="other"),
    "add_events": lambda m: m.add_events([{"content": "late"}]),
    "observe": lambda m: m.observe([], "late"),
    "remember": lambda m: m.remember("late"),
    "search": lambda m: m.search("late"),
    "search eventual": lambda m: m.search("late", consistency="eventual"),
    "get": lambda m: m.get("x"),
    "find_ids": lambda m: m.find_ids("late"),
    "forget": lambda m: m.forget("late"),
    "delete": lambda m: m.delete("x"),
    "delete_many": lambda m: m.delete_many(["x"]),
    "close_session": lambda m: m.close_session("s"),
    "export": lambda m: m.export_jsonl(),
    "export_stream": lambda m: list(m.export_stream()),
    "compact": lambda m: m.compact(),
    "stats": lambda m: m.stats(),
    "reembed": lambda m: m.reembed(),
    "flush": lambda m: m.flush(),
    "destroy": lambda m: m.destroy_namespace(),
}


@pytest.mark.parametrize("forwarding", ["auto", "off"])
def test_a_closed_memory_refuses_every_call(tmp_path, forwarding):
    root = tmp_path / "d"
    m = Memory(str(root), encrypt=False, config=CFG, forwarding=forwarding)
    m.add("before")
    m.close()
    for name, call in CALLS.items():
        with pytest.raises(NamespaceClosedError, match="this Memory is closed"):
            call(m)
        assert not _locks(root), name
    m.close()   # a second close does nothing
    with pytest.raises(NamespaceClosedError):
        m.engine.namespace("default")
    assert not _locks(root)
    assert _other_process(root) == "1"


def test_writers_racing_close_lose_nothing_and_hold_nothing(tmp_path):
    root = tmp_path / "d"
    m = _mem(root)
    acked, errors, stop = [], [], threading.Event()

    def work(k):
        while not stop.is_set():
            try:
                acked.extend(m.add(f"w{k}", namespace=f"n{k}" if k else None))
            except NamespaceClosedError:
                return
            except Exception as ex:  # noqa: BLE001
                errors.append(ex)
                return
    ts = [threading.Thread(target=work, args=(k,)) for k in range(3)]
    [t.start() for t in ts]
    time.sleep(0.3)
    m.close()
    n = len(acked)
    [t.join(10) for t in ts]
    stop.set()
    assert not errors, errors
    assert len(acked) == n, "a write was acknowledged after close() returned"
    assert not _locks(root)
    m = _mem(root)
    try:
        assert sum(m.stats(ns)["records"] for ns in ("default", "n1", "n2")) == n
        # every acknowledged write is in the audit ledger too
        assert sum(e["action"] == "add" if isinstance(e, dict) else e.action == "add"
                   for ns in ("default", "n1", "n2") for e in m._audit_for(ns).read()) == n
    finally:
        m.close()


def test_close_waits_for_a_call_that_is_running(tmp_path):
    m = _mem(tmp_path / "d")
    m.add("I live in Paris", session_id="s", user_id="u")
    started, real, out = threading.Event(), m.extractor.extract, []

    def extract(recs):
        started.set()
        time.sleep(0.5)
        return real(recs)
    m.extractor.extract = extract
    t = threading.Thread(target=lambda: out.append(m.close_session("s")))
    t.start()
    started.wait(5)
    m.close()
    t.join(5)
    assert out and out[0]["facts_written"] >= 1


# ------------------------------------------------------------ an interrupted close()

def _raise_once(monkeypatch, obj, name, error):
    """`obj.name` raises `error` the first time and works after that."""
    real, calls = getattr(obj, name), []

    def once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return real(*args, **kwargs)
    monkeypatch.setattr(obj, name, once)


INTERRUPTED_AT = {
    "the drain of running calls": lambda m: (m._calls, "drain"),
    "the endpoint": lambda m: (m._fwd_server, "stop"),
    "the embed worker": lambda m: (m._embed_worker, "stop"),
    "maintenance": lambda m: (m._maint, "stop"),
    "the index flush": lambda m: (m.ns.index, "flush"),
    "the store": lambda m: (m.ns, "close"),
    "the garbage of the store": lambda m: (m.ns, "_collect_garbage_now"),
    "the index": lambda m: (m.ns, "_close_index"),
    "the ownership": lambda m: (m.ns, "_release_ownership"),
    "the engine": lambda m: (m.engine, "close"),
    "another namespace": lambda m: (m.engine.namespace("other"), "_collect_garbage_now"),
}


@pytest.mark.parametrize("where", list(INTERRUPTED_AT))
def test_an_interrupted_close_can_be_completed(tmp_path, monkeypatch, where):
    root = tmp_path / "d"
    m = _mem(root)
    m.add("before")
    m.add("before", namespace="other")
    _raise_once(monkeypatch, *INTERRUPTED_AT[where](m), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        m.close()
    with pytest.raises(NamespaceClosedError):
        m.add("late")
    m.close()
    assert not _locks(root)
    assert _other_process(root) == "1"
    m.close()


@pytest.mark.parametrize("where", ["the lock file is emptied", "the wait for the lock table"])
def test_a_release_that_ctrl_c_interrupts_can_be_completed(tmp_path, monkeypatch, where):
    """The fd was forgotten first, and the finalizer that releases it runs
    once: the second close() reported success and the lock stayed held."""
    from memd.storage import engine as st

    root = tmp_path / "d"
    m = _mem(root)
    m.add("before")
    # (close() has dropped the cache lock when it gets here, so the next use is the owner's)
    real_release = m.ns._release_ownership

    def release(**kw):
        if where == "the lock file is emptied":
            _raise_once(monkeypatch, st.os, "ftruncate", KeyboardInterrupt())
        else:
            lock = st._OWNER_LOCK

            class Interrupted:
                def __enter__(self):
                    monkeypatch.setattr(st, "_OWNER_LOCK", lock)
                    raise KeyboardInterrupt

                def __exit__(self, *exc):
                    pass
            monkeypatch.setattr(st, "_OWNER_LOCK", Interrupted())
        monkeypatch.setattr(m.ns, "_release_ownership", real_release)
        real_release(**kw)
    monkeypatch.setattr(m.ns, "_release_ownership", release)
    with pytest.raises(KeyboardInterrupt):
        m.close()
    m.close()
    assert not _locks(root)
    assert _other_process(root) == "1"


@pytest.mark.parametrize("where", [k for k in INTERRUPTED_AT if k != "the engine"])
def test_a_step_of_close_that_fails_does_not_keep_the_lock(tmp_path, monkeypatch, where):
    """An error (a full disk) is raised after the other steps have run."""
    root = tmp_path / "d"
    m = _mem(root)
    m.add("before")
    m.add("before", namespace="other")
    _raise_once(monkeypatch, *INTERRUPTED_AT[where](m), OSError("disk full"))
    try:
        m.close()
    except OSError as ex:
        assert "disk full" in str(ex)
    assert not _locks(root)
    m.close()
    assert _other_process(root) == "1"


def test_a_store_that_never_closes_cleanly_still_releases_its_lock(tmp_path, monkeypatch):
    root = tmp_path / "d"
    m = _mem(root)
    m.add("before")

    def full(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(m.ns, "_persist_manifest", full)
    with pytest.raises(OSError):
        m.close()
    assert not _locks(root)
    assert _other_process(root) == "1"


def test_a_second_close_waits_for_the_first(tmp_path):
    root = tmp_path / "d"
    m = _mem(root)
    m.add("I live in Paris", session_id="s")
    started, real = threading.Event(), m.extractor.extract

    def extract(recs):
        started.set()
        time.sleep(0.8)
        return real(recs)
    m.extractor.extract = extract
    call = threading.Thread(target=lambda: m.close_session("s"))
    call.start()
    started.wait(5)
    first = threading.Thread(target=m.close)
    first.start()
    time.sleep(0.2)
    m.close()
    assert not _locks(root), "close() returned while the namespace was still held"
    first.join(5)
    call.join(5)


def test_a_close_from_inside_close_returns(tmp_path, monkeypatch):
    """A signal handler that calls close() while close() runs."""
    root = tmp_path / "d"
    m = _mem(root)
    real = m._maint.stop
    monkeypatch.setattr(m._maint, "stop", lambda **kw: (m.close(), real(**kw)))
    t = threading.Thread(target=m.close, daemon=True)
    t.start()
    t.join(20)
    assert not t.is_alive() and not _locks(root)


# ------------------------------------------------------------ a constructor that raises

@pytest.mark.parametrize("bad", [
    {"embedder": "openai"}, {"packing": "bogus"}, {"embed_batch": "x"}, {"pack_mode": "bogus"},
    {"rate_max_writes": "x"}, {"embed_max_queue": "x"}, {"audit_flush_every": "x"}, {"lexical_commit_ms": "x"},
    {"max_replicas": "x"}, {"embed_close_drain_s": "x"}])
def test_a_failed_constructor_leaves_nothing_behind(tmp_path, bad, monkeypatch):
    monkeypatch.delenv("MEMD_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    root = tmp_path / "d"
    before = set(threading.enumerate())
    with pytest.raises(Exception):  # noqa: B017 - whichever error the bad value raises
        _mem(root, **bad)
    gc.collect()
    assert not _locks(root)
    left = [t.name for t in threading.enumerate() if t not in before and t.name.startswith("memd-")]
    assert not left
    m = _mem(root)
    try:
        m.add("opens")
        assert m.ns is not None
    finally:
        m.close()


def test_a_failure_late_in_the_constructor_releases_everything(tmp_path, monkeypatch):
    root = tmp_path / "d"
    before = set(threading.enumerate())
    monkeypatch.setattr(Memory, "_report_vector_health", lambda self, ns: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _mem(root)
    monkeypatch.undo()
    assert not _locks(root)
    assert not [t.name for t in threading.enumerate() if t not in before and t.name.startswith("memd-")]
    assert _other_process(root) == "1"


# ------------------------------------------------------------ forwarding connections

def _endpoint(m):
    ep = fw.parse_holder(read_owner_lock(owner_lock_path(m.engine.store.root, "default")))
    return ep, (ep.host, ep.port, ep.endpoint_id)


def _ping(client, ep, rid="r"):
    return client.call(ep, {"rid": rid, "op": "ping", "ns": "default", "args": {}, "ids": None}, timeout_s=5)


def test_idle_connections_do_not_keep_a_new_caller_out(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "_EVICT_IDLE_S", 0.05, raising=False)
    m = _mem(tmp_path / "d")
    try:
        srv = m._fwd_server
        srv.cfg.max_conns = 8
        ep, key = _endpoint(m)
        old = fw.ForwardClient(srv.cfg, srv.secret, "old")
        for ch in [old._connect(ep) for _ in range(8)]:
            old._give(key, ch)
        time.sleep(0.2)
        new = fw.ForwardClient(srv.cfg, srv.secret, "new")
        assert _ping(new, ep)["ok"]
        # the caller whose connection was closed notices, and goes on
        for i in range(8):
            assert _ping(old, ep, f"o{i}")["ok"]
        assert len(srv._conns) <= 8
        old.close()
        new.close()
    finally:
        m.close()


def test_a_connection_with_a_call_running_is_never_closed_for_a_new_one(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "_EVICT_IDLE_S", 0.0, raising=False)
    m = _mem(tmp_path / "d")
    try:
        srv = m._fwd_server
        srv.cfg.max_conns = 1
        ep, _ = _endpoint(m)
        running, go = threading.Event(), threading.Event()
        real = srv.handler

        def slow(op, ns, args, ids):
            if op == "ping":
                running.set()
                go.wait(10)
            return real(op, ns, args, ids)
        srv.handler = slow
        a, b, out = fw.ForwardClient(srv.cfg, srv.secret, "a"), fw.ForwardClient(srv.cfg, srv.secret, "b"), []
        t = threading.Thread(target=lambda: out.append(_ping(a, ep)))
        t.start()
        assert running.wait(5)
        with pytest.raises(fw._Unreachable):
            _ping(b, ep)
        go.set()
        t.join(5)
        assert out and out[0]["ok"]
        a.close()
        b.close()
    finally:
        m.close()


def test_a_quiet_caller_gives_its_idle_connections_back(tmp_path, monkeypatch):
    monkeypatch.setattr(fw.ForwardClient, "POOL_IDLE_S", 0.3)
    m = _mem(tmp_path / "d")
    try:
        srv = m._fwd_server
        ep, key = _endpoint(m)
        c = fw.ForwardClient(srv.cfg, srv.secret, "c")
        for ch in [c._connect(ep) for _ in range(4)]:
            c._give(key, ch)
        deadline = time.monotonic() + 5
        while srv._conns and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not srv._conns
        assert _ping(c, ep)["ok"]
        c.close()
    finally:
        m.close()


def test_the_holder_waits_longer_than_a_caller_keeps_a_connection():
    assert fw.ForwardClient.POOL_IDLE_S * 1.25 < fw._IDLE_S <= 120

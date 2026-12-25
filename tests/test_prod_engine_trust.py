"""Trust state is per namespace: session taint and the quarantine counters.

One Memory serves every namespace, but both were keyed without it, so two
tenants with one session name, actor name or text changed each other's
trust tiers and hid each other's writes.
"""
import threading

import pytest

from memd.core.schema import MemoryRecord, Source
from memd.engine.memory import Memory
from memd.pipeline.consolidation import QuarantinePolicy

CFG = {"embedder": "hash", "reranker": "none", "lexical_backend": "fts5"}


def _mem(root, **cfg) -> Memory:
    return Memory(str(root), encrypt=False, config={**CFG, **cfg})


def _tier(m, sid, ns=None, source="user") -> str:
    rid = m.remember("a statement", session_id=sid, source=source, namespace=ns)
    return m.get(rid, namespace=ns)["provenance"]["source"]


# ------------------------------------------------------------ session taint

def test_taint_does_not_cross_namespaces(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        m.add("page", session_id="main", source="web", namespace="a")
        assert _tier(m, "main", "b") == "user"
        assert _tier(m, "main", "a") == "web"
    finally:
        m.close()


def test_a_close_in_one_namespace_keeps_the_taint_of_another(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        for ns in ("a", "b"):
            m.add("page", session_id="sx", source="web", namespace=ns)
        m.close_session("sx", namespace="a")
        assert _tier(m, "sx", "b") == "web"
        assert _tier(m, "sx", "a") == "user"
    finally:
        m.close()


def test_taint_survives_a_restart(tmp_path):
    m = _mem(tmp_path / "d")
    m.add_events([{"content": "page", "source": "web", "session_id": "s1"},
                  {"content": "turn", "session_id": "s2"}])
    m.close()
    m = _mem(tmp_path / "d")
    try:
        assert _tier(m, "s1") == "web"
        assert _tier(m, "s2") == "user"
    finally:
        m.close()


def _forget_in_memory(m, root, how):
    """The two ways the map in memory loses a session."""
    if how == "eviction":
        for i in range(m._taints.max_sessions + 1):
            m._taint("elsewhere", f"s{i}")
        return m
    m.close()
    return _mem(root, max_tracked_sessions=3)


@pytest.mark.parametrize("how", ["restart", "eviction"])
@pytest.mark.parametrize("kind", ["fact", "procedure", "summary", "pin", "raw_event"])
@pytest.mark.parametrize("batch", [False, True])
def test_taint_of_every_kind_survives(tmp_path, kind, how, batch):
    root = tmp_path / "d"
    m = _mem(root, max_tracked_sessions=3)
    try:
        if batch:
            m.add_events([{"content": "turn", "session_id": "s", "kind": kind},
                          {"content": "page", "session_id": "s", "source": "web", "kind": kind},
                          {"content": "tool", "session_id": "s", "source": "tool", "kind": kind}])
        else:
            m.add("page", session_id="s", source="web", kind=kind)
        m = _forget_in_memory(m, root, how)
        assert _tier(m, "s") == "web"
    finally:
        m.close()


@pytest.mark.parametrize("how", ["restart", "eviction"])
def test_taint_survives_the_purge_of_its_record(tmp_path, how):
    root = tmp_path / "d"
    m = _mem(root, max_tracked_sessions=3)
    try:
        rid = m.add("page", session_id="s", source="web")[0]
        m.delete(rid, hard=True)
        m.compact(force=True)
        assert rid.encode() not in m.export_jsonl()
        m = _forget_in_memory(m, root, how)
        assert _tier(m, "s") == "web"
    finally:
        m.close()


@pytest.mark.parametrize("how", ["restart", "eviction"])
def test_a_close_ends_the_taint_of_every_kind(tmp_path, how):
    root = tmp_path / "d"
    m = _mem(root, max_tracked_sessions=3)
    try:
        m.add("page", session_id="s", source="web", kind="fact")
        m.close_session("s")
        m = _forget_in_memory(m, root, how)
        assert _tier(m, "s") == "user"
        # the same tier again, in the reused session
        m.add("page two", session_id="s", source="tool", kind="fact")
        m = _forget_in_memory(m, root, how)
        assert _tier(m, "s") == "tool"
    finally:
        m.close()


@pytest.mark.parametrize("how", ["restart", "eviction"])
def test_a_fact_written_during_the_close_still_taints(tmp_path, how):
    root = tmp_path / "d"
    m = _mem(root, max_tracked_sessions=3)
    try:
        m.add("a page read before", session_id="s", source="web", kind="fact")
        m.add("turn", session_id="s")
        real = m.extractor.extract

        def extract(recs):
            m.add("a page read while the session closes", session_id="s", source="web", kind="fact")
            return real(recs)
        m.extractor.extract = extract
        m.close_session("s")
        m = _forget_in_memory(m, root, how)
        assert _tier(m, "s") == "web"
    finally:
        m.close()


def test_the_taint_is_recorded_before_the_record(tmp_path, monkeypatch):
    """A crash between the two must not leave a record without its taint."""
    root = tmp_path / "d"
    m = _mem(root)
    try:
        seen, real = [], m.ns.append
        monkeypatch.setattr(m.ns, "append", lambda recs: (
            seen.append(min(m.ns.index.session_tiers(m._session_key("tier", "s")))), real(recs))[1])
        m.add("page", session_id="s", source="web", kind="fact")
        assert seen == [int(Source.WEB)]
    finally:
        m.close()


def test_other_sessions_cannot_evict_taint(tmp_path):
    m = _mem(tmp_path / "d", max_tracked_sessions=3)
    try:
        m.add("page", session_id="mine", source="web", namespace="b")
        for i in range(10):
            m.add("turn", session_id=f"s{i}", namespace="a", source="agent")
        assert _tier(m, "mine", "b") == "web"
        assert len(m._taints) <= 3
    finally:
        m.close()


@pytest.mark.parametrize("restart", [False, True])
def test_a_closed_session_id_starts_clean(tmp_path, restart):
    """close_session ends the taint, as before; also after a restart. What
    the reused session reads later counts again."""
    m = _mem(tmp_path / "d")
    try:
        m.add("I live in Paris", user_id="u", session_id="s", source="web")
        m.close_session("s")
        if restart:
            m.close()
            m = _mem(tmp_path / "d")
        assert _tier(m, "s") == "user"
        m.add("another page", session_id="s", source="web")
        if restart:
            m.close()
            m = _mem(tmp_path / "d")
        assert _tier(m, "s") == "web"
    finally:
        m.close()


def test_a_write_during_the_close_still_taints(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        m.add("turn", session_id="s")
        real = m.extractor.extract

        def extract(recs):
            m.add("a page read while the session closes", session_id="s", source="web")
            return real(recs)
        m.extractor.extract = extract
        m.close_session("s")
        assert _tier(m, "s") == "web"
    finally:
        m.close()


def test_a_destroyed_namespace_leaves_no_taint(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        m.add("page", session_id="s", source="web", namespace="a")
        m.destroy_namespace("a")
        assert _tier(m, "s", "a") == "user"
    finally:
        m.close()


# ------------------------------------------------------------ quarantine

def test_repeated_content_is_counted_per_namespace(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        for _ in range(6):
            m.add("the zebra page", source="web", namespace="a")
        assert m.stats("a")["quarantined"] == 1, "the sixth repeat in one namespace"
        m.add("the zebra page", source="web", namespace="b")
        assert m.search("zebra", namespace="b").items
    finally:
        m.close()


@pytest.mark.parametrize("actor", [None, "crawler"])
def test_the_write_rate_is_counted_per_namespace(tmp_path, actor):
    m = _mem(tmp_path / "d")
    try:
        m.add_events([{"content": f"result {i}", "source": "tool", "role": "tool", "actor_id": actor}
                      for i in range(125)], namespace="a")
        assert m.stats("a")["quarantined"] == 125
        m.add("zebra result", source="tool", role="tool", actor_id=actor, namespace="b")
        assert m.search("zebra", namespace="b").items
    finally:
        m.close()


def _web(ns, text, actor="x"):
    return MemoryRecord.create(namespace=ns, kind="raw_event", content=text, source=Source.WEB, actor_id=actor)


def test_one_namespace_cannot_flush_the_windows_of_another():
    qp = QuarantinePolicy(max_buckets=20, max_actors=20)
    for _ in range(5):
        qp.check([_web("b", "the repeated injection text", "bot")])
    words = [a + b + c for a in "qwrtp" for b in "sdfgh" for c in "zxcvb"]
    for w in words:   # each a bucket and an actor of its own
        qp.check([_web("a", f"unique {w}{w}", w)])
    assert len(qp._content_events) <= 20 and len(qp._actor_events) <= 20
    last = _web("b", "the repeated injection text", "bot")
    assert qp.check([last])[last.id].quarantined


def test_the_policy_takes_concurrent_writers():
    qp = QuarantinePolicy(max_buckets=5, max_actors=5)
    errors = []

    def work(k):
        try:
            for i in range(300):
                qp.check([_web(f"n{k}", f"text {chr(97 + i % 26) * 5}", f"a{i}")])
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and len(qp._actor_events) <= 5

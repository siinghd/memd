"""Lone surrogates at the write boundary, and the last parity gap.

A lone surrogate (half of a UTF-16 pair: JSON's "\\ud83d" escape without
its partner) is not valid Unicode, and UTF-8 cannot hold it. add_events()
wrote such a record into the WAL (the frame's JSON escapes it); the index
then raised UnicodeEncodeError, and so did every reopen, in replay: the
namespace could not open again. The HTTP server turned it into U+FFFD
(stored) or a 400 that named a codec.

Also: past the folded-text cap, tantivy still indexed the cut compounds
as written, so it found terms that FTS5 cannot ("Москва-Сити" -> сити).
"""
import logging

import pytest

from memd.core.schema import MemoryRecord, Scope
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, _fts_escape
from memd.index.tantivy_lexical import tantivy_available
from memd.metrics import METRICS

TANTIVY = pytest.mark.skipif(not tantivy_available(), reason="memd[fast] (tantivy) is not installed")
F = IndexFilter(scope=Scope(user="u"))
BAD = "half emoji \ud83d end"


def _mem(root, **cfg) -> Memory:
    base = {"embedder": "hash", "reranker": "none", "lexical_backend": "fts5",
            "rate_max_writes": 10 ** 9, "dup_max_repeats": 10 ** 9}
    base.update(cfg)
    return Memory(str(root), encrypt=False, config=base)


def _counter(name: str, **labels) -> float:
    return sum(x["value"] for x in METRICS.snapshot()["counters"].get(name, [])
               if all(x["labels"].get(k) == v for k, v in labels.items()))


# ------------------------------------------------------------ the boundary

@pytest.mark.parametrize("call,field", [
    (lambda m: m.add_events([{"content": BAD, "user_id": "u"}]), "events[0].content"),
    (lambda m: m.add_events([{"content": "ok", "user_id": "u"}, {"content": "ok", "user_id": "u\udc00"}]),
     "events[1].user_id"),
    (lambda m: m.add_events([{"content": "ok", "user_id": "u", "meta": {"tag": "x\ud800"}}]),
     "events[0].meta.tag"),
    (lambda m: m.add_events([{"content": "ok", "user_id": "u", "session_id": "s\ud800"}]), "events[0].session_id"),
    (lambda m: m.add(BAD, user_id="u"), "content"),
    (lambda m: m.add("ok", user_id="u", meta={"k\ud800": 1}), "meta"),
    (lambda m: m.add("ok", user_id="u", agent_id="a\ud800"), "agent_id"),
    (lambda m: m.remember(BAD, user_id="u"), "content"),
    (lambda m: m.remember("ok", user_id="u", entity_keys=["user.\ud800"]), "entity_keys[0]"),
    (lambda m: m.remember("ok", user_id="u", org_id="o\udfff"), "org_id"),
])
def test_a_lone_surrogate_is_refused_before_the_durable_append(tmp_path, call, field):
    root = tmp_path / "d"
    m = _mem(root)
    try:
        m.add("before", user_id="u")
        with pytest.raises(ValueError) as ei:
            call(m)
        msg = str(ei.value)
        assert f"field '{field}" in msg and "lone surrogate at index" in msg and "valid Unicode" in msg, msg
        m.add("after", user_id="u")
        m.flush()
    finally:
        m.close()
    m = _mem(root)  # the namespace opens again: nothing bad reached the log
    try:
        assert {i.content for i in m.search("before after", user_id="u").items} == {"before", "after"}
    finally:
        m.close()


def test_the_storage_append_refuses_one_too(tmp_path):
    """Every write path ends in NamespaceStore.append (extraction, imports, a
    forwarded write served for another process): it refuses as well."""
    m = _mem(tmp_path / "d")
    try:
        rec = MemoryRecord.create(namespace=m.ns.namespace, kind="raw_event", content="fine",
                                  scope=Scope(user="u", session="s\ud800"))
        with pytest.raises(ValueError, match="field 'scope.session' has a lone surrogate at index 1"):
            m.ns.append([rec])
        with pytest.raises(ValueError, match="lone surrogate"):
            m.ns.append_op({"op": "tombstone", "id": "x\ud800", "at": 1})
    finally:
        m.close()


def test_a_bad_record_already_in_the_log_is_skipped_at_replay(tmp_path, monkeypatch, caplog):
    """A log written before the guard (or by an older build) holds such a
    record: replay skips it with a logged, counted error, and the namespace
    opens."""
    import memd.storage.engine as se

    root = tmp_path / "d"
    m = _mem(root)
    m.add("good one", user_id="u")
    # a frame as an older build wrote it: the guard off, the index step fails
    monkeypatch.setattr(se, "_require_unicode_records", lambda records: None, raising=False)
    monkeypatch.setattr(se, "_require_unicode_ops", lambda ops: None, raising=False)
    rec = MemoryRecord.create(namespace=m.ns.namespace, kind="raw_event", content=BAD, scope=Scope(user="u"))
    try:
        m.ns.append([rec])
    except Exception:
        pass
    path = m.ns.index.path
    m.close()
    monkeypatch.undo()
    import os

    for suffix in ("", "-wal", "-shm"):   # no local index: the open replays the log
        if os.path.exists(path + suffix):
            os.unlink(path + suffix)
    before = _counter("memd_replay_records_skipped_total", reason="lone_surrogate")
    with caplog.at_level(logging.ERROR):
        m = _mem(root)
    try:
        assert _counter("memd_replay_records_skipped_total", reason="lone_surrogate") >= before + 1
        assert any("lone surrogate" in r.getMessage() for r in caplog.records)
        assert [i.content for i in m.search("good", user_id="u").items] == ["good one"]
        assert m.get(rec.id) is None
        m.add("still writable", user_id="u")
        m.ns.compact(force=True)   # a fold carries it; the next open skips it again
    finally:
        m.close()
    m = _mem(root)
    try:
        assert {i.content for i in m.search("good writable", user_id="u").items} == {"good one", "still writable"}
    finally:
        m.close()


# ------------------------------------------------------------ HTTP

@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient

    from memd.server.http import create_app

    app = create_app(data_dir=str(tmp_path / "data"), keys_path=str(tmp_path / "keys.json"))
    full, _ = app.state.keystore.create("acme", name="t")
    t = TestClient(app)
    t.headers["Authorization"] = f"Bearer {full}"
    yield t
    app.state.engine.close()


def _post(t, path, raw):
    return t.post(path, content=raw, headers={"content-type": "application/json"})


@pytest.mark.parametrize("path,raw,field", [
    ("/v1/ns/acme/events", '{"events": [{"content": "half \\ud83d", "user_id": "u1"}]}', "events[0].content"),
    ("/v1/ns/acme/events", '{"events": [{"content": "ok", "user_id": "u\\udc00"}]}', "events[0].user_id"),
    ("/v1/ns/acme/memories", '{"content": "ok", "entity_keys": ["k\\ud800"], "user_id": "u1"}',
     "entity_keys[0]"),
    ("/v1/ns/acme/memories", '{"content": "x\\ud800", "user_id": "u1"}', "content"),
])
def test_http_refuses_a_lone_surrogate_in_a_stored_field(client, path, raw, field):
    r = _post(client, path, raw)
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert f"field '{field}' has a lone surrogate at index" in detail and "valid Unicode" in detail, detail
    assert "codec" not in detail and "utf-8" not in detail


def test_http_reads_a_lone_surrogate_in_a_query_as_ufffd(client):
    assert client.post("/v1/ns/acme/events", json={"events": [{"content": "東京タワー", "user_id": "u1"}]}
                       ).status_code == 202
    r = _post(client, "/v1/ns/acme/search", '{"query": "\\ud800 東京", "user_id": "u1"}')
    assert r.status_code == 200 and r.json()["items"], r.text
    r = _post(client, "/v1/ns/acme/find_ids", '{"query": "東京\\udfff", "user_id": "u1"}')
    assert r.status_code == 200, r.text
    r = _post(client, "/v1/ns/acme/search", '{"query": "東京", "user_id": "u\\ud800"}')
    assert r.status_code == 400 and "field 'user_id'" in r.json()["detail"]


# ------------------------------------------------------------ the cap and tantivy

@TANTIVY
def test_past_the_cap_tantivy_finds_what_fts5_finds(tmp_path):
    from tests.test_text_folding import _lane

    m = _mem(tmp_path / "d", lexical_backend="tantivy")
    try:
        tail = " covid-19疫情 Москва-Сити москва Tail東京タワー end"
        docs = ["ﷺ" * 5000 + tail, "plain covid москва note"]
        m.add_events([{"content": c, "user_id": "u"} for c in docs])
        m.flush()
        assert m.ns.index.lexical.drain(30) and m.ns.index.lexical.ready()
        for q in ["covid", "москва", "сити", "疫情", "東京タワー", "tail", "end", "صلى"]:
            expr = " OR ".join(f'"{w}"' for w in _fts_escape(q).split())
            want = sorted(h.record.content[:20] for h in m.ns.index._fts5_bm25(expr, F, 50))
            got = sorted(c[:20] for c in _lane(m, "tantivy", q, limit=50))
            assert got == want, q
    finally:
        m.close()

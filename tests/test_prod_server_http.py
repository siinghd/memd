"""The REST boundary: body size, JSON numbers, time ranges, and a server that
stays reachable while slow calls run."""
import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from memd import Memory
from memd.metrics import METRICS
from memd.server.http import create_app

MIB = 1024 * 1024


@pytest.fixture
def server(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"))
    key, _ = app.state.keystore.create("acme")
    try:
        yield app, TestClient(app), {"Authorization": f"Bearer {key}"}
    finally:
        app.state.engine.close()


# --------------------------------------------------------------- body size

@pytest.mark.parametrize("authed", [True, False])
@pytest.mark.parametrize("path", ["/v1/ns/acme/memories", "/v1/ns/acme/search"])
def test_a_chunked_body_over_the_cap_gets_413(server, authed, path):
    """Raw ASGI: a chunked request has no Content-Length, and the server must
    stop reading near the cap, not at the end of the body."""
    app, _, headers = server
    reads, sent = [], []

    async def receive():
        reads.append(1)
        return {"type": "http.request", "body": b" " * MIB, "more_body": len(reads) < 100}

    async def send(msg):
        sent.append(msg)

    hdrs = [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")]
    if authed:
        hdrs.append((b"authorization", headers["Authorization"].encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "headers": hdrs, "client": ("192.0.2.1", 1), "server": ("t", 80)}
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 413
    assert json.loads(b"".join(m.get("body", b"") for m in sent[1:]))["code"] == "payload_too_large"
    assert len(reads) <= 10
    assert "memd_oversized_requests_total" in METRICS.render_prometheus()


def test_a_chunked_body_under_the_cap_works(server):
    _, c, headers = server
    body = json.dumps({"content": "sent in chunks"}).encode()
    r = c.post("/v1/ns/acme/memories", headers={**headers, "Content-Type": "application/json"},
               content=(body[i:i + 5] for i in range(0, len(body), 5)))
    assert r.status_code == 201, r.text


# ------------------------------------------------------------ JSON numbers

@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_a_number_json_cannot_hold_is_refused(server, token):
    _, c, headers = server
    body = '{"events": [{"content": "x", "meta": {"a": {"b": [1, %s]}}}]}' % token
    r = c.post("/v1/ns/acme/events", content=body,
               headers={**headers, "Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    assert "events[0].meta.a.b[1]" in r.json()["detail"]


def test_the_library_refuses_a_non_finite_meta_number(tmp_path):
    m = Memory(str(tmp_path / "d"))
    try:
        with pytest.raises(ValueError, match="meta"):
            m.add("x", meta={"a": float("nan")})
        with pytest.raises(ValueError, match="meta"):
            m.add_events([{"content": "x", "meta": {"a": float("inf")}}])
    finally:
        m.close()


def test_a_stored_non_finite_number_reads_as_null(server, monkeypatch):
    """Earlier versions acknowledged such records: they must stay readable."""
    from memd.engine import memory as memory_mod

    app, c, headers = server
    with monkeypatch.context() as mp:
        mp.setattr(memory_mod, "_guard_input", lambda *a, **kw: None)
        rid = app.state.engine.add("old", meta={"a": float("nan"), "b": [1.5, float("inf")]},
                                   namespace="acme")
    rid = rid[0] if isinstance(rid, list) else rid
    r = c.get(f"/v1/ns/acme/memories/{rid}", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["meta"] == {"a": None, "b": [1.5, None]}

    def refuse(token):
        raise AssertionError(f"{token} is not JSON")

    exported = c.post("/v1/ns/acme/export", headers=headers).text
    rec = json.loads(exported.splitlines()[0], parse_constant=refuse)
    assert rec["meta"] == {"a": None, "b": [1.5, None]}


# ------------------------------------------------------------- time ranges

@pytest.mark.parametrize("value", [2**63, -2**63 - 1, 10**25])
def test_a_time_outside_64_bits_gets_422(server, value):
    _, c, headers = server
    for path, body in [
        ("search", {"query": "x", "as_of": value}),
        ("find_ids", {"query": "x", "as_of": value}),
        ("forget", {"query": "x", "as_of": value}),
        ("events", {"events": [{"content": "x", "t_event": value}]}),
        ("memories", {"content": "x", "t_event": value}),
        ("memories", {"content": "x", "valid_from": value}),
    ]:
        r = c.post(f"/v1/ns/acme/{path}", json=body, headers=headers)
        assert (path, r.status_code) == (path, 422), r.text
    assert c.post("/v1/ns/acme/memories", json={"content": "ok"}, headers=headers).status_code == 201


# ------------------------------------------- slow calls and the thread pool

def _with_blocked_calls(app, make_calls, probe):
    """Start `make_calls(client)` (they block on `gate`), then await
    `probe(client)` while they hang; returns (seconds, response)."""
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as c:
            calls = [asyncio.create_task(x) for x in make_calls(c)]
            await asyncio.sleep(1.0)
            t0 = time.monotonic()
            try:
                r = await asyncio.wait_for(probe(c), 3)
            finally:
                took = time.monotonic() - t0
                gate.set()
                done = await asyncio.gather(*calls)
            return took, r, done

    gate = app.state.test_gate
    return asyncio.run(run())


def test_health_answers_while_the_thread_pool_is_full(server, monkeypatch):
    app, _, headers = server
    gate = app.state.test_gate = threading.Event()
    monkeypatch.setattr(app.state.engine, "stats", lambda **kw: gate.wait(20) and {})
    took, r, _ = _with_blocked_calls(
        app, lambda c: [c.get("/v1/ns/acme/stats", headers=headers) for _ in range(45)],
        lambda c: c.get("/health"))
    assert r.status_code == 200 and r.json()["ok"] is True
    assert took < 1.0


def test_slow_session_closes_do_not_stop_other_requests(server, monkeypatch):
    app, _, headers = server
    gate = app.state.test_gate = threading.Event()
    monkeypatch.setattr(app.state.engine, "close_session",
                        lambda *a, **kw: gate.wait(20) and {"facts": 0})
    keys = [app.state.keystore.create("acme")[0] for _ in range(5)]
    took, r, done = _with_blocked_calls(
        app, lambda c: [c.post(f"/v1/ns/acme/sessions/s{i}/close",
                               headers={"Authorization": f"Bearer {keys[i % 5]}"}) for i in range(45)],
        lambda c: c.get("/v1/ns/acme/stats", headers=headers))
    assert r.status_code == 200 and took < 1.5
    assert {d.status_code for d in done} == {200}, "closes past the limit wait, none is refused"

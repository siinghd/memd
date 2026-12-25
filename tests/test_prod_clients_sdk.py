"""The Python REST client: ids stay inside their URL segment, an unknown
keyword is refused (it was dropped, and with it the scope filter), pack()
takes a long user message, and an error never repeats the user's text."""
import inspect

import httpx
import pytest
from fastapi.testclient import TestClient

from memd import Memory
from memd.sdk.client import HostedError, HostedMemory
from memd.server.http import _route_label, create_app

ADMIN = "admin-key-for-tests-0123456789"


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMD_EMBEDDER", "hash")
    app = create_app(data_dir=str(tmp_path / "data"), keys_path=str(tmp_path / "keys.json"),
                     admin_key=ADMIN)
    with TestClient(app) as tc:
        yield app, tc


def _transport(tc) -> httpx.MockTransport:
    """The app behind the client's own httpx, so its URL handling (dot
    segments, escapes) is under test: the target goes on as httpx sends it."""
    def send(req: httpx.Request) -> httpx.Response:
        r = tc.request(req.method, "http://testserver" + req.url.raw_path.decode(), content=req.read(),
                       headers=dict(req.headers), follow_redirects=False)
        return httpx.Response(r.status_code, headers=dict(r.headers), content=r.content)
    return httpx.MockTransport(send)


def _sdk(tc, key=ADMIN, ns="acme") -> HostedMemory:
    return HostedMemory(key, base_url="http://testserver", namespace=ns, transport=_transport(tc))


def _records(app, ns) -> int:
    return app.state.engine.stats(namespace=ns)["records"]


# ------------------------------------------------------------ URL segments

@pytest.mark.parametrize("evil", ["../../victim", "..", "../", ".", "", "x/../../../victim", "..\\.."])
@pytest.mark.parametrize("who", ["admin", "override"])
def test_a_record_id_never_leaves_its_url_segment(server, evil, who):
    app, tc = server
    key = ADMIN if who == "admin" else app.state.keystore.create("acme", scope_override=True)[0]
    app.state.engine.remember("kept", namespace="victim")
    app.state.engine.remember("kept too", namespace="acme")
    h = _sdk(tc, key)
    with pytest.raises(ValueError):
        h.delete(evil)
    with pytest.raises(ValueError):
        h.get(evil)
    assert (_records(app, "victim"), _records(app, "acme")) == (1, 1)


@pytest.mark.parametrize("call", [
    lambda h, ns: h.stats(namespace=ns), lambda h, ns: h.export_jsonl(namespace=ns),
    lambda h, ns: h.compact(namespace=ns), lambda h, ns: h.destroy_namespace(ns),
    lambda h, ns: h.search("q", namespace=ns), lambda h, ns: h.find_ids("q", namespace=ns),
    lambda h, ns: h.forget("q", namespace=ns), lambda h, ns: h.add("q", namespace=ns),
    lambda h, ns: h.remember("q", namespace=ns), lambda h, ns: h.close_session("s", namespace=ns),
])
def test_a_namespace_never_leaves_its_url_segment(call):
    sent = []
    h = HostedMemory("k", transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200)))
    for ns in ("..", "../status", "."):
        with pytest.raises(ValueError):
            call(h, ns)
    assert not sent


def test_destroying_the_empty_namespace_is_not_destroying_the_default_one():
    sent = []
    h = HostedMemory("k", transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200)))
    with pytest.raises(ValueError):
        h.destroy_namespace("")
    assert not sent


@pytest.mark.parametrize("sid", ["slack/C1/99", "s#2", "a?b=c", "50% off", "x/close", "日本/1"])
def test_any_session_id_that_add_accepts_can_be_closed(server, sid):
    app, tc = server
    h = _sdk(tc)
    h.add("My name is Priya and I work at Initech", user_id="u1", session_id=sid)
    assert h.close_session(sid)["raw_considered"] == 1


def test_an_empty_session_id_is_still_no_route(server):
    _, tc = server
    r = tc.post("/v1/ns/acme/sessions//close", headers={"Authorization": f"Bearer {ADMIN}"})
    assert r.status_code == 404


def test_session_ids_keep_the_route_template_as_metric_label(server):
    app, tc = server
    want = "/v1/ns/:ns/sessions/:id/close"
    assert _route_label("/v1/ns/acme/sessions/s1/close") == want
    assert _route_label("/v1/ns/acme/sessions/slack/C1/99/close") == want
    assert _route_label("/v1/ns/acme/sessions//close") == "other"
    assert _route_label("/v1/ns/acme/sessions/close") == "other"
    from memd.metrics import METRICS

    _sdk(tc).close_session("label#probe")
    assert f'route="{want}"' in METRICS.render_prometheus()


def test_a_redirect_is_not_a_successful_delete():
    h = HostedMemory("k", transport=httpx.MockTransport(
        lambda r: httpx.Response(307, headers={"location": "https://elsewhere/"})))
    with pytest.raises(HostedError) as ex:
        h.delete("01ABC")
    assert ex.value.status == 307 and "redirect" in str(ex.value)


# --------------------------------------------------------------- keywords

CALLS = {
    "add": lambda h, **k: h.add("x", **k),
    "add_events": lambda h, **k: h.add_events([{"content": "x"}], **k),
    "remember": lambda h, **k: h.remember("x", **k),
    "observe": lambda h, **k: h.observe([{"role": "user", "content": "x"}], "y", **k),
    "search": lambda h, **k: h.search("x", **k),
    "pack": lambda h, **k: h.pack([{"role": "user", "content": "x"}], **k),
    "get": lambda h, **k: h.get("x", **k),
    "delete": lambda h, **k: h.delete("x", **k),
    "close_session": lambda h, **k: h.close_session("x", **k),
    "stats": lambda h, **k: h.stats(**k),
    "export_jsonl": lambda h, **k: h.export_jsonl(**k),
    "status": lambda h, **k: h.status(**k),
    "compact": lambda h, **k: h.compact(**k),
    "destroy_namespace": lambda h, **k: h.destroy_namespace(**k),
    "find_ids": lambda h, **k: h.find_ids("x", **k),
    "forget": lambda h, **k: h.forget("x", confirm=True, **k),
}


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("kw", [{"bogus": 1}, {"user": "bob"}])
def test_an_unknown_keyword_is_refused_before_any_request(name, kw):
    sent = []
    h = HostedMemory("k", transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, json={})))
    with pytest.raises(TypeError, match=next(iter(kw))):
        CALLS[name](h, **kw)
    assert not sent


def test_an_unknown_event_key_is_refused(server):
    app, tc = server
    with pytest.raises(TypeError, match=r"events\[1\].*'user'"):
        _sdk(tc).add_events([{"content": "a", "user_id": "u"}, {"content": "b", "user": "bob"}])
    assert _records(app, "acme") == 0


@pytest.mark.parametrize("name", ["add", "add_events", "remember", "observe", "search", "pack", "get",
                                  "delete", "close_session", "find_ids", "forget"])
def test_the_scope_parameters_are_those_of_the_embedded_method(name):
    scope = {"user_id", "session_id", "agent_id", "org_id", "namespace"}
    embedded = set(inspect.signature(getattr(Memory, name)).parameters)
    hosted = set(inspect.signature(getattr(HostedMemory, name)).parameters)
    assert embedded & scope <= hosted


def test_every_keyword_the_facade_forwards_is_accepted(server):
    _, tc = server
    m = Memory(api_key=ADMIN, base_url="http://testserver", namespace="acme", transport=_transport(tc))
    rid = m.add("the wifi password is hunter2", user_id="u", session_id="s", meta={"a": 1})[0]
    m.add_events([{"content": "e", "user_id": "u", "role": "user", "t_event": 1, "meta": {}}])
    m.remember("likes tea", user_id="u", entity_keys=["k"])
    m.observe([{"role": "user", "content": "hi"}], "yo", user_id="u")
    assert m.search("wifi", user_id="u", consistency="strong", max_staleness_ms=5).items
    assert len(m.pack([{"role": "user", "content": "wifi password"}], user_id="u")) == 2
    assert m.get(rid, history=True)["id"] == rid
    m.close_session("s", user_id="u")
    assert m.find_ids("wifi password", user_id="u", as_of=None)
    m.stats(), m.status(), m.compact(), m.export_jsonl()
    assert rid in m.forget("wifi password", user_id="u")
    assert m.delete_many([rid, "", None]) == 0      # as embedded: an empty id is no id
    assert m.destroy_namespace() is True
    m.close()


# -------------------------------------------------------- long input, errors

def test_pack_takes_a_user_message_longer_than_a_query(server):
    _, tc = server
    h = _sdk(tc)
    h.add("the secret plan is to ship on friday", user_id="u")
    msgs = [{"role": "user", "content": "secret plan " * 1500}]
    out = h.pack(msgs, user_id="u")
    assert len(out) == 2 and out[0]["role"] == "system" and out[1] is msgs[0]


def test_a_validation_error_does_not_repeat_the_users_text(server):
    _, tc = server
    with pytest.raises(HostedError) as ex:
        _sdk(tc).search("secret plan " * 1500)
    assert ex.value.status == 422 and ex.value.code == "validation_error"
    assert "secret" not in str(ex.value)
    assert "query" in str(ex.value) and "10000" in str(ex.value)

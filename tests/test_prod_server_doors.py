"""What a request may address: the target must be the same on every node, an
empty scope id must not mean everybody, and an id must reach its record."""
import asyncio
import contextlib
import http.client
import json
import threading
import time
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("uvicorn")

from memd.core.schema import MemoryRecord  # noqa: E402
from memd.server import cluster as cl  # noqa: E402
from memd.server.auth import KeyStore  # noqa: E402
from memd.server.cluster import ClusterConfig, ClusterMiddleware, Decision  # noqa: E402
from memd.server.http import _route_label, create_app  # noqa: E402

ADMIN = "doors-admin-key"
H = {"Authorization": f"Bearer {ADMIN}"}
SECRET = "s" * 20


@pytest.fixture
def app(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"), admin_key=ADMIN)
    try:
        yield app
    finally:
        app.state.engine.close()


@contextlib.contextmanager
def _served(app):
    """`app` on a real port: a test client would resolve the dots itself."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None, lifespan="off"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        while not server.started:
            time.sleep(0.01)
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        t.join(10)


def _raw(port, method, path, body=None, headers=H):
    """The path is sent byte for byte."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        data = b"" if body is None else json.dumps(body).encode()
        c.putrequest(method, path)
        for k, v in {**headers, "Content-Type": "application/json", "Content-Length": len(data)}.items():
            c.putheader(k, v)
        c.endheaders(data)
        r = c.getresponse()
        text = r.read()
        return r.status, json.loads(text)
    finally:
        c.close()


class _Registry:
    def forget_url(self, node):
        pass


class _Router:
    """Every namespace is at `url` (None: here)."""

    def __init__(self, url=None):
        self.url, self.registry = url, _Registry()

    def resolve(self, ns, exclude):
        if self.url is None:
            return Decision("local", "n2")
        return Decision("wait") if exclude else Decision("proxy", "n2", self.url)

    def still_serving(self, *a):
        return True

    def forget(self, ns):
        pass


@contextlib.contextmanager
def _two_nodes(app):
    """(entry node, owner node): the app is the owner's."""
    cfg = ClusterConfig("n1", "http://127.0.0.1:1", SECRET, route_retry_s=0.2)
    with _served(ClusterMiddleware(app, _Router(), cfg)) as owner:
        with _served(ClusterMiddleware(app, _Router(f"http://127.0.0.1:{owner}"), cfg)) as entry:
            yield entry, owner


DOTS = ["..", ".", "%2e%2e", "%2E.", "../../gamma", "..%2F..%2Fgamma", "x/..", "x%2f..", "a%5C..%5Cb"]


@pytest.mark.parametrize("seg", DOTS)
def test_a_dot_segment_destroys_nothing_on_any_node(app, seg):
    eng = app.state.engine
    for ns in ("acme", "gamma"):
        eng.remember("likes tea", namespace=ns)
    with _two_nodes(app) as (entry, owner), _served(app) as single:
        for port in (entry, owner, single):
            status, body = _raw(port, "DELETE", f"/v1/ns/acme/memories/{seg}")
            assert (status, body["code"]) == (404, "not_found") and "segment" in body["detail"], body
            assert _raw(port, "POST", f"/v1/ns/acme/sessions/{seg}/close")[0] == 404
        for ns in ("acme", "gamma"):
            assert eng.has_namespace(ns) and eng.stats(namespace=ns)["records"] == 1


@pytest.mark.parametrize("rid", ["%2e%2e", "a..b", "...", "a|b", "100%", "é日", "a#b", "a?b", "a;b", "//x", "x/"])
def test_an_id_reaches_the_owner_unchanged(app, rid):
    _import(app, rid)
    path = "/v1/ns/acme/memories/" + quote(rid, safe="")
    with _two_nodes(app) as (entry, _):
        status, body = _raw(entry, "GET", path)
        assert (status, body.get("id")) == (200, rid)
        assert _raw(entry, "DELETE", path)[0] == 200
        assert _raw(entry, "GET", path)[0] == 404


def test_a_path_that_the_http_client_would_change_is_not_proxied(app, monkeypatch):
    """The backstop: whatever normalisation the client library has."""
    import httpx

    app.state.engine.remember("likes tea", namespace="acme")
    build = httpx.AsyncClient.build_request

    def shorten(self, method, url, **kw):
        return build(self, method, str(url).replace("/memories/x", ""), **kw)

    monkeypatch.setattr(httpx.AsyncClient, "build_request", shorten)
    with _two_nodes(app) as (entry, _):
        assert _raw(entry, "DELETE", "/v1/ns/acme/memories/x")[0] == 400
    assert app.state.engine.stats(namespace="acme")["records"] == 1


# ------------------------------------------------- the routing header

def _route(method, path, *, ts=None, secret=SECRET):
    ts = f"{time.time() if ts is None else ts:.3f}"
    return {**H, "X-Memd-Route": f"n1|{ts}|1.2.3.4|{cl._sign(secret, 'n1', ts, '1.2.3.4', method, path)}"}


def test_a_routed_request_whose_signature_does_not_verify_is_refused(app):
    """An entry node of an earlier version signs the path it got and sends
    the one its HTTP client made of it."""
    app.state.engine.remember("likes tea", namespace="acme")
    with _two_nodes(app) as (_, owner):
        for hdrs in (_route("DELETE", "/v1/ns/acme/memories/.."),
                     _route("DELETE", "/v1/ns/acme", secret="t" * 20),
                     {**H, "X-Memd-Route": "junk"}):
            status, body = _raw(owner, "DELETE", "/v1/ns/acme", headers=hdrs)
            assert (status, body["code"]) == (403, "bad_route_header")
        assert app.state.engine.stats(namespace="acme")["records"] == 1
        # a signature that verifies, but late (a clock that is off): direct
        ok = _route("GET", "/v1/ns/acme/stats", ts=time.time() - 3600)
        assert _raw(owner, "GET", "/v1/ns/acme/stats", headers=ok)[0] == 200


# ------------------------------------------------- a node on IPv6

def test_an_ipv6_host_is_advertised_with_brackets(monkeypatch):
    monkeypatch.setenv("MEMD_CLUSTER_SECRET", SECRET)
    monkeypatch.delenv("MEMD_ADVERTISE_URL", raising=False)
    assert ClusterConfig.from_env("n1", host="::1", port=8700).advertise_url == "http://[::1]:8700"
    assert ClusterConfig.from_env("n1", host="10.0.0.1", port=1).advertise_url == "http://10.0.0.1:1"
    monkeypatch.setenv("MEMD_HOST", "")  # every interface, as "::" and 0.0.0.0
    with pytest.raises(ValueError, match="advertise"):
        ClusterConfig.from_env("n1", port=8700)


@pytest.mark.parametrize("url", ["http://::1:48251", "http://", "http://:8700", "http://h:x",
                                 "http://h:1/?a=b", "http://h:1/#f", "http://h:99999", "http://h:0"])
def test_an_advertise_url_no_peer_can_use_is_refused(url):
    with pytest.raises(ValueError, match="advertise URL"):
        ClusterConfig("n1", url, SECRET)


@pytest.mark.parametrize("url", ["http://::1:48251", "http://127.0.0.1:99999", "http://127.0.0.1:0",
                                 "ftp://127.0.0.1:1"])
def test_a_peer_with_an_unusable_url_is_unreachable_not_a_500(app, url):
    cfg = ClusterConfig("n1", "http://127.0.0.1:1", SECRET, route_retry_s=0.2)
    with _served(ClusterMiddleware(app, _Router(url), cfg)) as entry:
        status, body = _raw(entry, "GET", "/v1/ns/acme/stats")
    assert (status, body["code"]) == (503, "namespace_unavailable")


# ------------------------------------------------- empty scope ids

_READS = [("search", {"query": "tea"}), ("find_ids", {"query": "tea"}), ("forget", {"query": "tea"}),
          ("forget", {"query": "tea", "confirm": True})]


@pytest.mark.parametrize("field", ["user_id", "session_id", "agent_id", "org_id"])
def test_an_empty_scope_id_is_refused_on_every_route(app, field):
    c, eng = TestClient(app), app.state.engine
    for user in ("alice", "bob"):
        eng.remember(f"{user} likes tea", user_id=user, namespace="acme")
    pinned, _ = app.state.keystore.create("acme", pinned_user="alice")
    calls = [*_READS, ("memories", {"content": "tea"}), ("events", {"events": [{"content": "tea"}]})]
    for headers in (H, {"Authorization": f"Bearer {pinned}"}):
        for route, body in calls:
            bad = ({"events": [{**body["events"][0], field: ""}]} if route == "events"
                   else {**body, field: ""})
            r = c.post(f"/v1/ns/acme/{route}", json=bad, headers=headers)
            assert r.status_code == 422 and field in r.text, (route, r.status_code, r.text)
    assert eng.stats(namespace="acme")["records"] == 2
    # null is "not set", as before
    assert len(c.post("/v1/ns/acme/find_ids", json={"query": "tea", field: None},
                      headers=H).json()["ids"]) == 2


def test_a_key_pinned_to_the_empty_user_is_not_an_unpinned_key(app, tmp_path, capsys):
    from memd import cli
    from memd.hosted.store import AdminStore

    with pytest.raises(ValueError, match="pin"):
        app.state.keystore.create("acme", pinned_user="")
    assert cli.main(["key", "create", "--ns", "acme", "--pin-user", "", "--data", str(tmp_path / "k")]) == 1
    assert "Traceback" not in capsys.readouterr().err
    store = AdminStore(str(tmp_path / "admin.db"))
    try:
        org = store.create_org("o")
        with pytest.raises(ValueError, match="pin"):
            store.create_key(org["id"] if isinstance(org, dict) else org, "acme", pinned_user="")
    finally:
        store.close()
    # one that an earlier version stored
    ks: KeyStore = app.state.keystore
    key, kid = ks.create("acme", pinned_user="alice")
    ks._keys[kid]["pinned_user"] = ""
    r = TestClient(app).get("/v1/ns/acme/stats", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 403 and "pin" in r.json()["detail"]


def test_key_migrate_skips_a_key_with_an_empty_pin(tmp_path, capsys):
    from memd import cli
    from memd.hosted.store import AdminStore

    data = tmp_path / "data"
    data.mkdir()
    ks = KeyStore(str(data / "keys.toml.json"))
    _, good = ks.create("acme", pinned_user="alice")
    _, bad = ks.create("acme", pinned_user="PLACEHOLDER")
    path = data / "keys.toml.json"
    path.write_text(path.read_text().replace("PLACEHOLDER", ""))
    store = AdminStore.for_data_root(str(data))
    try:
        org = store.create_org("o")
        assert cli.main(["key", "migrate", "--hosted", "--org", org, "--data", str(data)]) == 0
        out = capsys.readouterr()
        assert json.loads(out.out) == {"migrated": 1, "skipped": 1, "org": org}
        assert bad in out.err and "pin" in out.err
        assert [k["key_id"] for k in store.list_keys()] == [good]
    finally:
        store.close()


# ------------------------------------------------- ids with a slash

def _import(app, rid, ns="acme"):
    rec = MemoryRecord.create(ns, "fact", f"odd id {rid}", record_id=rid)
    app.state.engine._ns_for(ns).append([rec])


@pytest.mark.parametrize("rid", ["a/b", "a/b/c", "/lead", "trail/", "x/close", "line\nbreak", "slack/C1/99/x"])
def test_a_record_id_with_a_slash_can_be_read_and_deleted(app, rid):
    from tests.test_prod_clients_sdk import _sdk

    _import(app, rid)
    mem = _sdk(TestClient(app), key=ADMIN)
    assert mem.get(rid)["id"] == rid
    assert mem.delete(rid) is True
    assert mem.get(rid) is None


@pytest.mark.parametrize("proxied", [False, True])
def test_one_slash_after_a_record_id_is_not_part_of_it(app, proxied):
    _import(app, "tea")
    _import(app, "both")
    _import(app, "both/")
    base = "/v1/ns/acme/memories"
    with _two_nodes(app) as (entry, owner):
        port = entry if proxied else owner
        assert _raw(port, "GET", f"{base}/tea/")[1]["id"] == "tea"
        # an escaped slash is always a part of the id
        assert _raw(port, "GET", f"{base}/tea%2F")[0] == 404
        assert _raw(port, "DELETE", f"{base}/tea%2F")[0] == 404
        status, body = _raw(port, "DELETE", f"{base}/tea/")
        assert (status, body["deleted"]) == (200, "tea")
        assert _raw(port, "GET", f"{base}/tea")[0] == 404
        # an id that ends with a slash wins, and a repeated delete of it does
        # not go on to the other record
        assert _raw(port, "GET", f"{base}/both/")[1]["id"] == "both/"
        assert _raw(port, "DELETE", f"{base}/both/")[1]["deleted"] == "both/"
        assert _raw(port, "DELETE", f"{base}/both/")[0] == 404
        assert _raw(port, "GET", f"{base}/both/")[0] == 404
        assert _raw(port, "GET", f"{base}/both")[1]["id"] == "both"
        assert _raw(port, "DELETE", f"{base}//")[0] == 404


def test_a_slash_after_an_id_does_not_show_another_users_record(app):
    app.state.engine.remember("bob likes tea", user_id="bob", namespace="acme")
    rid = app.state.engine.find_ids("tea", namespace="acme")[0]
    key, _ = app.state.keystore.create("acme", pinned_user="alice")
    c, h = TestClient(app), {"Authorization": f"Bearer {key}"}
    for method in ("GET", "DELETE"):
        assert c.request(method, f"/v1/ns/acme/memories/{rid}/", headers=h).status_code == 404
    assert app.state.engine.get(rid, namespace="acme")


def test_a_session_id_with_a_line_break_can_be_closed(app):
    from tests.test_prod_clients_sdk import _sdk

    mem = _sdk(TestClient(app), key=ADMIN)
    mem.add("I prefer tea", session_id="a\nb", user_id="u")
    mem.close_session("a\nb")  # (a 404 raises)


def test_slash_ids_keep_the_other_routes_the_label_and_the_replica_read(app):
    want = "/v1/ns/:ns/memories/:id"
    assert _route_label("/v1/ns/acme/memories/a/b") == want
    assert _route_label("/v1/ns/acme/memories/") == "other"
    c = TestClient(app)
    # a trailing slash on the collection still redirects
    r = c.post("/v1/ns/acme/memories/", json={"content": "x"}, headers=H, follow_redirects=False)
    assert r.status_code == 307

    def wants(path):
        return ClusterMiddleware._wants_replica(
            {"method": "GET", "path": path, "headers": [(b"x-memd-read-consistency", b"eventual")]})
    assert wants("/v1/ns/acme/memories/a/b") and wants("/v1/ns/acme/memories/a\nb")
    assert not wants("/v1/ns/acme/memories/") and not wants("/v1/ns/acme/stats")


# ------------------------------------------------- MCP: forget one id

def _mcp(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import memd.engine.memory as em
    from memd.server.mcp_server import build_mcp

    made = []

    class Mem(em.Memory):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(em, "Memory", Mem)
    mcp = build_mcp(str(tmp_path / "mcp"), "m")

    def forget(**kw):
        res = asyncio.run(mcp.call_tool("memory_forget", kw))
        content = getattr(res, "content", res)
        return json.loads(content[0].text)
    return made[0], forget


def test_mcp_forget_deletes_one_record_by_id(tmp_path, monkeypatch):
    mem, forget = _mcp(tmp_path, monkeypatch)
    try:
        old = mem.remember("lives in Lisbon", entity_keys=["user.city"], user_id="alice")
        new = mem.remember("lives in Porto", entity_keys=["user.city"], user_id="alice")
        # a user filter still applies to an id
        assert forget(query_or_id=old, user_id="bob", confirm=True) == {"deleted": []}
        seen = forget(query_or_id=old)
        assert seen["count"] == 1
        assert seen["will_delete"] == [{"id": old, "content": "lives in Lisbon"}]
        assert forget(query_or_id=old, confirm=True, user_id="alice") == {"deleted": [old]}
        assert mem.get(old) is None and mem.get(new) is not None
        assert forget(query_or_id=old, confirm=True) == {"deleted": []}
        # text is still a query
        assert forget(query_or_id="Porto", confirm=True) == {"deleted": [new]}
    finally:
        mem.close()


def test_mcp_forget_by_id_keeps_to_the_records_a_user_can_see(tmp_path, monkeypatch):
    mem, forget = _mcp(tmp_path, monkeypatch)
    try:
        shared = mem.remember("the office is in Porto")
        assert forget(query_or_id=shared, user_id="bob")["count"] == 1
        assert forget(query_or_id=shared, user_id="", confirm=True) == {"deleted": [shared]}
        private = mem.remember("alice likes tea", user_id="alice")
        assert forget(query_or_id=private, user_id="")["count"] == 0
    finally:
        mem.close()

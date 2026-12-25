"""Keys and pre-auth throttling, as an operator meets them:

- a rotated (or removed) MEMD_ADMIN_KEY stops working, and the key file never
  holds it;
- a key pinned to one user cannot export the namespace;
- failed logins behind a shared address do not lock out valid keys.
"""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from memd.server import auth as auth_mod
from memd.server.auth import KeyStore, hash_secret
from memd.server.http import create_app

STRUCTURED = "memd_ops_ab12cd34_deadbeefcafebabe"


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


def _status(tmp_path, admin_key, *bearers):
    """Boot a server with `admin_key` on one data root; the status each
    bearer gets."""
    app = create_app(data_dir=str(tmp_path / "data"), admin_key=admin_key)
    try:
        c = TestClient(app)
        return [c.get("/v1/status", headers=_bearer(b)).status_code for b in bearers]
    finally:
        app.state.engine.close()


def _records(tmp_path):
    p = tmp_path / "data" / "keys.toml.json"
    return json.loads(p.read_text()) if p.exists() else []


def _legacy_admin(key, kid):
    """The record a server before this change wrote for MEMD_ADMIN_KEY."""
    parts = key.split("_")
    structured = len(parts) == 4 and parts[0] == "memd"
    return {"key_id": parts[2] if structured else kid, "name": "admin",
            "hash": hash_secret(parts[3]) if structured else "",
            "full_hash": "" if structured else hash_secret(key),
            "namespace": "*", "pinned_user": None, "scope_override": True, "created": 1}


# ------------------------------------------------------- the operator key

@pytest.mark.parametrize("old", ["old-leaked-admin", STRUCTURED])
def test_a_rotated_admin_key_stops_working(tmp_path, old):
    assert _status(tmp_path, old, old) == [200]
    assert _status(tmp_path, "new-admin", old, "new-admin") == [401, 200]
    assert _status(tmp_path, None, old, "new-admin") == [401, 401]


@pytest.mark.parametrize("key", ["one-admin-key", STRUCTURED])
def test_the_key_file_never_holds_the_admin_key(tmp_path, key):
    for _ in range(3):
        assert _status(tmp_path, key, key) == [200]
    assert _records(tmp_path) == []


@pytest.mark.parametrize("old", ["old-leaked-admin", STRUCTURED])
def test_an_upgrade_drops_the_admin_records_of_earlier_versions(tmp_path, old):
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "keys.toml.json"
    path.write_text(json.dumps([]))
    ks = KeyStore(str(path))
    tenant, _ = ks.create("acme")
    # an operator's own '*' key with the same name is not the environment's key
    minted, _ = ks.create("*", name="admin", scope_override=True)
    path.write_text(json.dumps(_records(tmp_path) + [_legacy_admin(old, f"0000000{i}") for i in range(3)]))

    assert _status(tmp_path, None, old, minted, tenant) == [401, 200, 200]
    assert len(_records(tmp_path)) == 2, "the server start removes the old records from the file"
    assert _status(tmp_path, old, old, minted, tenant) == [200, 200, 200]


def test_a_legacy_record_a_peer_writes_back_is_not_honoured(tmp_path):
    """A node of an earlier version on the same state directory writes its
    records again: neither the reload nor the merge may adopt them."""
    path = tmp_path / "k.json"
    ks = KeyStore(str(path), admin_key="new-admin")
    path.write_text(json.dumps([_legacy_admin("old-leaked-admin", "00000001")]))
    assert ks.authenticate("old-leaked-admin") is None
    full, _ = ks.create("acme")
    assert ks.authenticate("old-leaked-admin") is None
    assert ks.authenticate("new-admin") and ks.authenticate(full)
    assert [r["namespace"] for r in json.loads(path.read_text())] == ["acme"]


# --------------------------------------------------- export and pinned keys

def _seed_two_users(c, headers):
    for user in ("alice", "bob"):
        r = c.post("/v1/ns/acme/memories", headers=headers,
                   json={"content": f"the secret of {user}", "user_id": user})
        assert r.status_code == 201, r.text


def test_a_pinned_key_cannot_export_other_users(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"))
    try:
        ks, c = app.state.keystore, TestClient(app)
        plain = _bearer(ks.create("acme")[0])
        pinned = _bearer(ks.create("acme", pinned_user="bob")[0])
        override = _bearer(ks.create("acme", pinned_user="bob", scope_override=True)[0])
        _seed_two_users(c, plain)
        r = c.post("/v1/ns/acme/export", headers=pinned)
        assert r.status_code == 403 and r.json()["code"] == "forbidden"
        assert "secret of" not in r.text
        for h in (plain, override):
            r = c.post("/v1/ns/acme/export", headers=h)
            assert r.status_code == 200 and "secret of alice" in r.text
    finally:
        app.state.engine.close()


def test_a_hosted_pinned_key_cannot_export_other_users(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMD_BILLING_JOBS", "0")
    app = create_app(data_dir=str(tmp_path / "data"), hosted=True)
    try:
        store, c = app.state.hosted.store, TestClient(app)
        org = store.create_org("acme-org")
        org = org["id"] if isinstance(org, dict) else org
        plain = _bearer(store.create_key(org, "acme", scopes=["memory"])[0])
        pinned = _bearer(store.create_key(org, "acme", scopes=["memory"], pinned_user="bob")[0])
        _seed_two_users(c, plain)
        r = c.post("/v1/ns/acme/export", headers=pinned)
        assert r.status_code == 403 and "secret of" not in r.text
        assert c.post("/v1/ns/acme/export", headers=plain).status_code == 200
    finally:
        app.state.hosted.close()
        app.state.engine.close()


# ------------------------------------------------- the auth-failure limiter

@pytest.mark.parametrize("flood", ["/v1/status", "/metrics"])
@pytest.mark.parametrize("wrong", [None, "memd_acme_00000000_wrong"])
def test_failures_from_a_shared_address_do_not_lock_out_valid_keys(tmp_path, flood, wrong):
    app = create_app(data_dir=str(tmp_path / "data"), admin_key="weak-admin")
    try:
        c = TestClient(app)
        good = _bearer(app.state.keystore.create("acme")[0])
        bad = _bearer(wrong) if wrong else {}
        assert {c.get(flood, headers=bad).status_code for _ in range(30)} == {401}
        for path in ("/v1/status", "/metrics"):
            assert c.get(path, headers=good).status_code == 200
            # ... and that success does not end the block for the attacker
            for blocked in ({}, _bearer("memd_acme_00000000_guess")):
                r = c.get(path, headers=blocked)
                assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
            # MEMD_ADMIN_KEY is a string the operator chose, so it can be
            # guessable: a right guess must look like a wrong one
            assert c.get(path, headers=_bearer("weak-admin")).status_code == 429
    finally:
        app.state.engine.close()


def test_one_warning_when_an_untrusted_proxy_forwards(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(auth_mod, "_proxy_warned", False, raising=False)
    app = create_app(data_dir=str(tmp_path / "data"))
    try:
        good = _bearer(app.state.keystore.create("acme")[0])
        with caplog.at_level(logging.WARNING):
            # uvicorn already resolved the client of a proxy it trusts
            trusted = TestClient(app, client=("198.51.100.7", 0))
            trusted.get("/v1/status", headers={**good, "X-Forwarded-For": "198.51.100.7"})
            local = TestClient(app, client=("127.0.0.1", 5))
            local.get("/v1/status", headers={**good, "X-Forwarded-For": "198.51.100.7"})
            assert "FORWARDED_ALLOW_IPS" not in caplog.text
            proxy = TestClient(app, client=("10.0.0.2", 5))
            for i in range(3):
                proxy.get("/v1/status", headers={**good, "X-Forwarded-For": f"198.51.100.{i}"})
        hits = [r for r in caplog.records if "FORWARDED_ALLOW_IPS" in r.getMessage()]
        assert len(hits) == 1 and "10.0.0.2" in hits[0].getMessage()
    finally:
        app.state.engine.close()


def test_the_cluster_router_uses_the_same_client_rule(caplog, monkeypatch):
    from memd.server.cluster import ClusterMiddleware

    monkeypatch.setattr(auth_mod, "_proxy_warned", False, raising=False)
    xff = [(b"x-forwarded-for", b"198.51.100.7, 10.0.0.9")]
    with caplog.at_level(logging.WARNING):
        assert ClusterMiddleware._client_of({"client": ("127.0.0.1", 1), "headers": xff}) == "fwd:198.51.100.7"
        assert ClusterMiddleware._client_of({"client": None, "headers": []}) == "unknown"
        assert "FORWARDED_ALLOW_IPS" not in caplog.text
        assert ClusterMiddleware._client_of({"client": ("10.0.0.2", 1), "headers": xff}) == "10.0.0.2"
    assert "FORWARDED_ALLOW_IPS" in caplog.text

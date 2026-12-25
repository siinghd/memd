"""Pass 11: attack tests for HTTP boundary behaviors that had only unit-level
coverage, plus verification that spoofed proxy identity cannot dodge the
pre-auth failure limiter.

Attacks attempted here (all must FAIL):
  - credential stuffing from one host -> locked out; a valid generated key
    still works, because clients behind one proxy share the host
  - oversized request body -> rejected before handler work (413)
  - X-Forwarded-For spoofing from a non-loopback peer -> ignored; the real
    peer's bucket takes the failures (spoofing cannot reset or split state)
"""
import httpx
from fastapi.testclient import TestClient

from memd.server.auth import KeyStore
from memd.server.http import create_app


def _app(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"), keys_path=str(tmp_path / "keys.json"))
    ks: KeyStore = app.state.keystore
    full, _kid = ks.create("acme", name="t")
    return app, full


def test_credential_stuffing_locks_out_every_further_guess(tmp_path):
    """FailureLimiter is keyed by client host: after enough bad attempts, a
    further bad key gets 429 from that host (brute force must not be free).
    A valid generated key passes: refusing it let 30 anonymous requests lock
    out every client behind the same proxy (tests/test_prod_server_auth.py)."""
    app, full = _app(tmp_path)
    t = TestClient(app)
    try:
        r0 = t.get("/v1/status", headers={"Authorization": f"Bearer {full}"})
        assert r0.status_code == 200, "valid key works pre-attack"
        for i in range(35):  # max_failures=30/window
            r = t.get("/v1/status", headers={"Authorization": f"Bearer memd_acme_wrong_{i}"})
            assert r.status_code in (401, 429)
        r = t.get("/v1/status", headers={"Authorization": f"Bearer {full}"})
        assert r.status_code == 200, "a valid key is not a guess"
        r = t.get("/v1/status", headers={"Authorization": "Bearer memd_acme_wrong_again"})
        assert r.status_code == 429, "a valid request must not end the lockout"
    finally:
        app.state.engine.close()


def test_oversized_body_rejected_with_413(tmp_path):
    app, full = _app(tmp_path)
    t = TestClient(app)
    try:
        big = "x" * (9 * 1024 * 1024)  # > MAX_BODY_BYTES (8 MiB)
        r = t.post("/v1/ns/acme/events",
                   json={"events": [{"content": big, "user_id": "u1"}]},
                   headers={"Content-Length": str(len(big) + 64)})
        assert r.status_code == 413
        assert "detail" in r.json()
    finally:
        app.state.engine.close()


def test_xff_spoof_from_non_loopback_is_ignored(tmp_path):
    """A remote client rotating X-Forwarded-For identities must NOT get a
    fresh limiter bucket per spoofed hop: from a non-loopback peer the header
    is ignored, so every failure lands on the REAL peer's bucket and the
    lockout bites exactly as if no spoofing had been attempted."""
    app, full = _app(tmp_path)
    t = TestClient(app)
    try:
        for i in range(35):
            r = t.get("/v1/status",
                      headers={"Authorization": f"Bearer memd_acme_bad_{i}",
                               "X-Forwarded-For": f"10.0.{i}.7"})
            assert r.status_code in (401, 429)
        # identity rotation bought the attacker nothing: the real peer is
        # locked out of guessing, whatever address it claims next
        r = t.get("/v1/status", headers={"Authorization": "Bearer memd_acme_bad_again",
                                         "X-Forwarded-For": "203.0.113.9"})
        assert r.status_code == 429, (
            "spoofed XFF must not rotate/split limiter state: lockout applies")
    finally:
        app.state.engine.close()

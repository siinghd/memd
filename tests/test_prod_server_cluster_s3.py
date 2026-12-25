"""Two real nodes on one bucket (skipped without MEMD_TEST_S3_ENDPOINT)."""
import http.client

import httpx

from tests.test_cluster_router import H, _remember, fleet_factory, kms, s3  # noqa: F401


def test_a_dot_segment_does_not_destroy_a_namespace_through_a_node(fleet_factory):
    """Two real nodes: the entry node's HTTP client made DELETE
    /v1/ns/doors of DELETE /v1/ns/doors/memories/.."""
    f = fleet_factory()
    ports = [int(f.start(n).rsplit(":", 1)[1]) for n in ("n1", "n2")]
    assert _remember(f.urls["n1"], "doors", "likes tea").status_code == 201
    for port in ports:
        for path in ("/v1/ns/doors/memories/..", "/v1/ns/other/memories/../../doors",
                     "/v1/ns/doors/memories/%2e%2e"):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.putrequest("DELETE", path)
            c.putheader("Authorization", H["Authorization"])
            c.endheaders()
            assert c.getresponse().status == 404
            c.close()
    r = httpx.get(f"{f.urls['n2']}/v1/ns/doors/stats", headers=H, timeout=30)
    assert r.json()["records"] == 1

"""The listener the Fly.io template asks for, and the container healthcheck."""
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "src")


def _free_port() -> int:
    """A port that is free on both IPv4 and IPv6 loopback."""
    with socket.create_server(("::", 0), family=socket.AF_INET6, dualstack_ipv6=True) as s:
        return s.getsockname()[1]


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def _healthcheck_command() -> str:
    with open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8") as f:
        dockerfile = f.read()
    m = re.search(r'^HEALTHCHECK .*?CMD python -c "(.*)"$', dockerfile, re.M)
    assert m, "the Dockerfile has no HEALTHCHECK in the expected form"
    return m[1]


@pytest.mark.parametrize("host, listen", [
    ("::", None), ("::0", None), ("0:0:0:0:0:0:0:0", None),
    ("::1", "::1"), ("0.0.0.0", "0.0.0.0"), ("127.0.0.1", "127.0.0.1"), ("localhost", "localhost")])
def test_only_the_ipv6_wildcard_becomes_a_listener_on_both_families(host, listen):
    from memd.server.http import listen_host

    assert listen_host(host) == listen


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="this host has no dual-stack IPv6")
@pytest.mark.parametrize("argv, host", [
    (["-m", "memd.cli", "serve", "--http"], "::"),
    (["-m", "memd.server.http"], "::0")])  # another spelling of the same address
def test_host_double_colon_answers_ipv4_and_ipv6_and_the_healthcheck(tmp_path, argv, host):
    port = _free_port()
    env = {**os.environ, "PYTHONPATH": SRC, "MEMD_DATA": str(tmp_path / "d"), "MEMD_EMBEDDER": "hash",
           "MEMD_ADMIN_KEY": "admin-key-admin-key-admin-key", "MEMD_HOST": host, "MEMD_PORT": str(port)}
    log = tmp_path / "server.log"
    with open(log, "wb") as out:
        p = subprocess.Popen([sys.executable, *argv], env=env, stdout=out, stderr=out)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                assert _get(f"http://[::1]:{port}/health")["ok"] is True
                break
            except OSError:
                assert p.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.1)
        assert _get(f"http://127.0.0.1:{port}/health")["ok"] is True
        check = [sys.executable, "-c", _healthcheck_command()]
        ok = subprocess.run(check, env=env, capture_output=True, text=True, timeout=30)
        assert ok.returncode == 0, ok.stderr[-500:]
    finally:
        p.terminate()
        p.wait(timeout=60)
    # and it reports a server that is gone
    assert subprocess.run(check, env=env, capture_output=True, timeout=30).returncode != 0

"""Production readiness: the creation of the forwarding secret
(<data dir>/forward.secret), on file systems with and without hard links.

Every process on a data directory must use one secret, and a crash or a
power cut while the file is created must not keep memd from an open later.
"""
import errno
import os
import subprocess
import sys
import time

import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)

from memd import Memory  # noqa: E402
from memd.engine import forward as fw  # noqa: E402

CFG = fw.ForwardConfig()

NO_LINK = """
import errno, os, sys, time
sys.path.insert(0, {src!r})
def no_link(*a, **k):
    raise PermissionError(errno.EPERM, "Operation not permitted")
if {no_links!r}:
    os.link = no_link
from memd.engine import forward as fw
d = sys.argv[1]
"""


def _child(body: str, *args: str, no_links: bool = True) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", NO_LINK.format(src=SRC, no_links=no_links) + body, *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.fixture
def no_links(monkeypatch):
    def link(*a, **k):
        raise PermissionError(errno.EPERM, "Operation not permitted")
    monkeypatch.setattr(os, "link", link)


@pytest.fixture(autouse=True)
def _short_settle(monkeypatch):
    monkeypatch.setattr(fw, "SECRET_SETTLE_S", 0.1, raising=False)


def _file(d) -> str:
    return os.path.join(str(d), fw.SECRET_FILE)


@pytest.mark.parametrize("left", [b"", b"0123456789abcdef", b"\0" * 64],
                         ids=["empty", "short", "never written"])
@pytest.mark.parametrize("links", [True, False])
def test_an_open_recovers_from_a_file_that_a_crash_left(tmp_path, monkeypatch, request, links, left):
    if not links:
        request.getfixturevalue("no_links")
    with open(_file(tmp_path), "wb") as f:
        f.write(left)
    os.chmod(_file(tmp_path), 0o600)
    m = Memory(str(tmp_path), encrypt=False)
    try:
        assert m._fwd is not None
        secret = open(_file(tmp_path)).read()
        assert len(secret) == 64 and int(secret, 16)
        assert os.stat(_file(tmp_path)).st_mode & 0o777 == 0o600
        assert fw.load_secret(CFG, str(tmp_path)) == secret
    finally:
        m.close()
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


def test_a_kill_at_any_step_of_the_creation_leaves_no_partial_file(tmp_path):
    """Without hard links the file was created empty, then written."""
    body = """
step = int(sys.argv[2]); n = [0]
def at(name):
    real = getattr(os, name)
    def call(*a, **k):
        n[0] += 1
        if n[0] == step:
            os._exit(9)
        return real(*a, **k)
    setattr(os, name, call)
for name in ("open", "write", "fsync", "replace", "close", "unlink"):
    at(name)
fw.load_secret(fw.ForwardConfig(), d)
"""
    for step in range(1, 60):
        d = tmp_path / str(step)
        d.mkdir()
        p = _child(body, str(d), str(step))
        _, err = p.communicate(timeout=60)
        assert p.returncode in (0, 9), err
        if os.path.exists(_file(d)):
            assert os.path.getsize(_file(d)) == 64, f"killed at step {step}"
        if p.returncode == 0:
            break
    assert step > 5 and p.returncode == 0


def test_the_content_is_durable_before_the_name(tmp_path, monkeypatch, no_links):
    calls = []
    for name in ("fsync", "replace"):
        real = getattr(os, name)
        monkeypatch.setattr(os, name, lambda *a, _r=real, _n=name: (calls.append(_n), _r(*a))[1])
    fw.load_secret(CFG, str(tmp_path))
    assert calls == ["fsync", "replace", "fsync"]     # the file, the name, the directory


@pytest.mark.parametrize("left", [None, b""], ids=["no file", "empty file"])
@pytest.mark.parametrize("mixed", [False, True], ids=["no links", "some with links"])
def test_processes_that_start_together_use_one_secret(tmp_path, left, mixed):
    body = """
fw.SECRET_SETTLE_S = 0.05
real = fw._read_secret
def slow(path):
    got = real(path)
    time.sleep(0.01)        # what was read is old when it is acted on
    return got
fw._read_secret = slow
while time.time() < float(sys.argv[2]): pass
print(fw.load_secret(fw.ForwardConfig(), d))
"""
    for round_ in range(2):
        d = tmp_path / str(round_)
        d.mkdir()
        if left is not None:
            open(_file(d), "wb").close()
            os.chmod(_file(d), 0o600)
        start = str(time.time() + 1.5)
        ps = [_child(body, str(d), start, no_links=not (mixed and i % 2)) for i in range(6)]
        got = []
        for p in ps:
            out, err = p.communicate(timeout=60)
            assert p.returncode == 0, err
            got.append(out.strip())
        assert set(got) == {open(_file(d)).read()}


def test_a_creation_in_progress_is_waited_for(tmp_path, monkeypatch, no_links):
    """0.5.2 creates the file empty and writes it a moment later."""
    import threading
    monkeypatch.setattr(fw, "SECRET_SETTLE_S", 5.0)
    fd = os.open(_file(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    t = threading.Timer(0.2, lambda: (os.write(fd, b"a" * 64), os.close(fd)))
    t.start()
    try:
        assert fw.load_secret(CFG, str(tmp_path)) == "a" * 64
    finally:
        t.join()


def test_without_links_and_without_locks_forwarding_is_off(tmp_path, monkeypatch, no_links, caplog):
    """Nothing there makes one secret certain, so none is made; the open
    goes on without write forwarding, as for a file that it cannot trust."""
    import fcntl

    def flock(*a):
        raise OSError(errno.ENOLCK, "No locks available")
    with monkeypatch.context() as mp:
        mp.setattr(fcntl, "flock", flock)
        with pytest.raises(OSError):
            fw.load_secret(CFG, str(tmp_path))
    assert not os.path.exists(_file(tmp_path))

    def refuse(*a):
        raise OSError(errno.ENOLCK, "No locks available")
    monkeypatch.setattr(fw, "_create_secret", refuse)
    m = Memory(str(tmp_path / "d"), encrypt=False)
    try:
        assert m._fwd is None and "write forwarding is off" in caplog.text
        m.add("works", user_id="u")
    finally:
        m.close()

"""Power loss: what an fsync covered is all that a power cut keeps.

The SIGKILL tests (test_pass19_sigkill, tests/fuzz/test_crash_oracle) kill
the process, and the page cache survives that: they pass without a single
fsync. Here a workload (adds, batches, remember, deletes, close_session,
rotate, compact with a due purge, snapshot, a destroyed namespace, close and
reopen; plain and encrypted) runs once with every file system call recorded.
Then, for many moments of it, the test builds disk states that a power cut
at that moment permits (tests/fuzz/powerloss.py says which), opens memd on
each and compares it with what was acknowledged (tests/fuzz/power_check.py).

With strace the recording holds the I/O of SQLite and of tantivy, so the local
indexes are torn as well. Without it (macOS, a container without ptrace), Python-level hooks
record memd's own files and the states have no local index.

The seeds fix what is chosen; record ids and thread timing vary per run. The
large part is slow (MEMD_RUN_SLOW=1 or -m slow): MEMD_POWER_SEEDS picks its
seeds ("0-6", "3,9"), MEMD_POWER_POINTS the crash points of each. A failing
seed leaves its first disk states in the test's tmp_path under failed/.
"""
import os
import re

import pytest

from .fuzz.power_sweep import params, record, second_cut, strace_works, sweep
from .fuzz.powerloss import Trace, differences, parse_strace

STRACE = strace_works()


def _seeds() -> list[int]:
    out: list[int] = []
    for part in os.environ.get("MEMD_POWER_SEEDS", "0-6").split(","):
        lo, _, hi = part.strip().partition("-")
        out += range(int(lo), int(hi)) if hi else [int(lo)]
    return out


@pytest.mark.parametrize("seed", [0, 1], ids=["plain", "encrypted"])
def test_no_power_cut_costs_an_acknowledged_write(seed, tmp_path):
    P = params(seed)
    trace, _ = record(str(tmp_path), P, use_strace=STRACE)
    rep = sweep(str(tmp_path), trace, P, points=16, corners=1, randoms=1, seed=seed, sqlite=STRACE,
                keep=str(tmp_path / "failed"))
    print(rep)
    assert not rep.failed, str(rep)
    assert rep.states >= 25, f"too few distinct states to mean anything: {rep}"


@pytest.mark.skipif(not STRACE, reason="needs strace")
def test_the_hooks_and_strace_record_the_same_calls(tmp_path):
    """The Python-level hooks miss no call on memd's own files."""
    trace, hooked = record(str(tmp_path), params(1), use_strace=True, hooks=True)
    calls = hooked.calls()
    own = [k for k, call in enumerate(calls) if call]
    assert len({calls[k][0] for k in own}) > 15   # (files and directories)
    assert differences(trace, hooked) == []
    # and the comparison is not blind: it sees each call that a hook misses
    for k in own:
        assert differences(trace, hooked.without(k)), f"nobody misses {calls[k][:2]}"


def _strace(tmp_path, *lines: str) -> Trace:
    """The trace of these lines; {root} is the data root, and "..." a string
    that strace prints in hex."""
    def hexed(m):
        return '"' + "".join(f"\\x{b:02x}" for b in m[1].replace("{root}", str(tmp_path / "root")).encode()) + '"'
    log = tmp_path / "log"
    log.write_text("".join(re.sub(r'"([^"]*)"', hexed, line) + "\n" for line in lines))
    return parse_strace(str(log), Trace(str(tmp_path / "root")))


def test_a_file_that_gets_the_number_of_a_closing_one_is_recorded(tmp_path):
    """The kernel frees the number before close() returns, so on a busy host
    another thread has it, from an open that returns first."""
    t = _strace(tmp_path,
                '1 openat(AT_FDCWD, "{root}/a", O_WRONLY|O_CREAT, 0600) = 5',
                '1 close(5 <unfinished ...>',
                '2 openat(AT_FDCWD, "{root}/b", O_WRONLY|O_CREAT, 0600) = 5',
                '1 <... close resumed>) = 0',
                '2 write(5, "data", 4) = 4',
                '2 fsync(5) = 0')
    assert [(call[0], call[1]) for call in t.calls()] == [("", "creat"), ("", "creat"), ("b", "write"), ("b", "fsync")]


OPEN = '1 openat(AT_FDCWD, "{root}/wal", O_WRONLY|O_CREAT|O_APPEND, 0600) = 5'


def test_only_calls_that_overlap_may_change_places(tmp_path):
    """An fsync of one thread and an append of another: when they overlap,
    either may return first. When they do not, the order is a fact."""
    def trace(*lines):
        return _strace(tmp_path, OPEN, *lines)
    fsync_first = trace('1 fsync(5) = 0', '2 write(5, "x", 1) = 1')
    overlap = trace('1 fsync(5 <unfinished ...>', '2 write(5, "x", 1) = 1', '1 <... fsync resumed>) = 0')
    write_first = trace('2 write(5, "x", 1) = 1', '1 fsync(5) = 0')
    assert differences(fsync_first, overlap) == differences(overlap, write_first) == []
    assert differences(fsync_first, write_first)
    # one thread has no overlap: any other order of its calls is a difference
    assert differences(trace('1 fsync(5) = 0', '1 write(5, "x", 1) = 1'),
                       trace('1 write(5, "x", 1) = 1', '1 fsync(5) = 0'))


def test_a_close_that_strace_splits_does_not_take_the_next_file_of_its_number(tmp_path):
    """The kernel frees the number at once: another thread can get it before
    strace prints the end of the close."""
    def x(b: bytes) -> str:
        return '"' + "".join(f"\\x{c:02x}" for c in b) + '"'
    base = tmp_path / "run"
    name = x(os.fsencode(base / "data"))
    log = tmp_path / "strace"
    log.write_text("\n".join([
        f'1 openat(AT_FDCWD, {name}, O_WRONLY|O_CREAT, 0600) = 5',
        "1 close(5 <unfinished ...>",
        f'2 openat(AT_FDCWD, {name}, O_WRONLY|O_APPEND) = 5',
        "1 <... close resumed>) = 0",
        f'2 write(5, {x(b"entry")}, 5) = 5']) + "\n")
    trace = parse_strace(str(log), Trace(str(base), str(tmp_path / "journal"), cwd=str(tmp_path)))
    assert [op[5] for op in trace.ops if op[2] == "write"] == [b"entry"]


QUICK_BREAKS = {"wal-fsync": "LOST", "wal-dir-fsync": "LOST", "ops-fsync": "UNDONE"}
SLOW_BREAKS = {"put-fsync": "FAILED|LOST", "key-fsync": "FAILED|LOST|AUDIT", "destroy-dir-fsync": "destroy"}


@pytest.mark.parametrize("what", [*QUICK_BREAKS, *(pytest.param(b, marks=pytest.mark.slow) for b in SLOW_BREAKS)])
def test_a_removed_flush_is_detected(what, tmp_path):
    """The proof that the checker can see: without one fsync (or the fsync
    of one directory), it reports the loss."""
    P = params(1, lex="fts5", **{"break": what})
    trace, _ = record(str(tmp_path), P, use_strace=False)
    rep = sweep(str(tmp_path), trace, P, points=60, corners=1, randoms=1, seed=1, sqlite=False, stop_at=1)
    assert rep.failed, f"no loss seen without {what}: {rep}"
    want = {**QUICK_BREAKS, **SLOW_BREAKS}[what]
    assert any(w in rep.failed[0] for w in want.split("|")), rep.failed[0]


@pytest.mark.slow
@pytest.mark.parametrize("seed", _seeds())
def test_power_cuts_at_many_points(seed, tmp_path):
    P = params(seed, rounds=1 + seed % 2)
    points = int(os.environ.get("MEMD_POWER_POINTS", "150"))
    keep = str(tmp_path / "failed")
    trace, _ = record(str(tmp_path), P, use_strace=STRACE)
    rep = sweep(str(tmp_path), trace, P, points=points, corners=2, randoms=3, seed=seed, sqlite=STRACE, keep=keep)
    print(P, rep)
    assert not rep.failed, f"{P}\n{rep}"
    if STRACE:
        rep = second_cut(str(tmp_path), trace, P, cuts=3, points=points // 6, randoms=2, seed=seed, keep=keep)
        print("a second cut:", rep)
        assert not rep.failed, f"{P}\n{rep}"

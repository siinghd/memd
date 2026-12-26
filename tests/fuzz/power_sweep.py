"""Record a power_child workload and check memd on the disk states that a
power cut permits at its crash points."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pickle
import queue
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from memd.index.tantivy_lexical import tantivy_available

from .power_check import check
from .powerloss import Disk, Trace, parse_strace, strace_argv, write_tree

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
CHILD = os.path.join(HERE, "power_child.py")

# (names, data): what persisted of the directory entries, and of the file
# data, that no fsync covered. The last is a killed process, not a power cut
CORNERS = (("none", "none"), ("all", "none"), ("all", "zero"), ("none", "all"), ("all", "all"))
RANDOM = (("some", "mixed"), ("all", "mixed"), ("some", "all"), ("all", "sectors"), ("prefix", "prefix"),
          ("some", "sectors"), ("all", "blocks"), ("some", "zero"), ("all", "prefix"))


@contextlib.contextmanager
def quick(P: dict):
    """The settings of the workload that are no configuration. And: the
    checker opens thousands of small stores one after another: no
    fsync, no idle waits of the worker threads, no log output."""
    from memd.storage.audit import AuditLog
    from memd.storage.engine import NamespaceStore

    ledger = AuditLog.ROTATE_BYTES, AuditLog.KEEP_SEGMENTS
    snapshots = NamespaceStore.SNAPSHOT_MIN_RECORDS
    if P["audit_rotate"]:
        AuditLog.ROTATE_BYTES, AuditLog.KEEP_SEGMENTS = P["audit_rotate"], 3
    if P["snap"]:
        NamespaceStore.SNAPSHOT_MIN_RECORDS = 5
    fsync, get, level = os.fsync, queue.Queue.get, logging.root.manager.disable
    os.fsync = lambda fd: None
    # (a worker looks at its stop flag between two waits, and close() joins it)
    queue.Queue.get = lambda q, block=True, timeout=None: get(q, block, timeout and min(timeout, 0.005))
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        AuditLog.ROTATE_BYTES, AuditLog.KEEP_SEGMENTS = ledger
        NamespaceStore.SNAPSHOT_MIN_RECORDS = snapshots
        os.fsync = fsync
        queue.Queue.get = get
        logging.disable(level)


def params(seed: int, **kw) -> dict:
    """Seeds 0 and 1 are the plain and the encrypted default; the others
    vary what folds, purges and rotates when. Half of the seeds run the bm25
    lane on tantivy, where it is installed."""
    rng = random.Random(seed)
    P = {"seed": seed, "enc": bool(seed % 2), "rounds": 1, "deadline": 1, "audit": 1, "snap": True,
         "audit_rotate": 0, "rotate_bytes": 1 << 20,
         "lex": "tantivy" if seed % 4 in (1, 2) and tantivy_available() else "fts5"}
    if seed > 1:
        P.update(deadline=rng.choice((1, 1, 10**9)), audit=rng.choice((1, 4, 32)), snap=rng.random() < 0.7,
                 audit_rotate=rng.choice((0, 1500)), rotate_bytes=rng.choice((6000, 1 << 20)))
    return {**P, **kw}


def strace_works() -> bool:
    exe = shutil.which("strace")
    return bool(exe) and subprocess.run([exe, "-f", "-o", os.devnull, "true"], capture_output=True).returncode == 0


def record(work: str, P: dict, *, use_strace: bool, hooks: bool = False, start: dict | None = None,
           name: str = "run") -> tuple[Trace, Trace | None]:
    """Run the workload -> (its trace, the trace of the Python-level hooks).
    Without strace the first is the second, and SQLite's I/O is not in it."""
    root = os.path.join(work, name, "data")
    if start is None:
        os.makedirs(os.path.dirname(root))   # (memd creates the data root itself)
    else:
        write_tree(root, start)
    base = os.path.dirname(root)
    journal, pfile = os.path.join(work, name + ".journal"), os.path.join(work, name + ".json")
    hfile = os.path.join(work, name + ".hooks") if hooks or not use_strace else ""
    trace = Trace(base, journal, cwd=work)
    with open(pfile, "w") as f:
        json.dump(P, f)
    argv = [sys.executable, CHILD, SRC, root, journal, pfile, hfile]
    sfile = os.path.join(work, name + ".strace")
    if use_strace:
        argv = strace_argv(sfile) + argv
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MEMD_POWER_BASE": base}
    done = subprocess.run(argv, cwd=work, env=env, capture_output=True, text=True, timeout=280)
    assert done.returncode == 0, f"the workload failed: {done.stderr[-3000:]}"
    hooked = None
    if hfile:
        hooked = Trace(base, journal, cwd=work)
        with open(hfile, "rb") as f:
            vars(hooked).update(pickle.load(f))   # (this child wrote it just now)
    if use_strace:
        parse_strace(sfile, trace)
        os.unlink(sfile)
    else:
        trace = hooked
    shutil.rmtree(base)
    return trace, hooked


@dataclass
class Report:
    points: int = 0
    states: int = 0      # distinct ones, each opened by memd
    failed: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (f"{self.points} crash points, {self.states} distinct disk states, {len(self.failed)} of "
                "them wrong" + "".join("\n  " + f for f in self.failed[:12]))


def crash_points(trace: Trace, n: int | None, rng: random.Random) -> list[int]:
    """Numbers of operations done when the power goes. None: every one. Else
    `n` of them: half right after an acknowledgment, where the most is
    promised, and half anywhere."""
    if n is None:
        return list(range(len(trace.ops) + 1))
    acks = [k + 1 for k, op in enumerate(trace.ops) if op[2] == "mark" and '"t": "a"' in op[3]]
    out = set(rng.sample(acks, min(len(acks), n // 2)))
    rest = [k for k in range(len(trace.ops) + 1) if k not in out]
    return sorted(out | set(rng.sample(rest, min(len(rest), n - len(out)))))


def sweep(work: str, trace: Trace, P: dict, *, points: int | None, corners: int, randoms: int, seed: int = 0,
          sqlite: bool = True, before: list[str] = (), stop_at: int = 0, keep: str = "") -> Report:
    """Check `corners` of CORNERS and `randoms` random states at each crash
    point (in turn when fewer than all). sqlite=False: the trace has no
    SQLite I/O, so the states have no local index."""
    rng = random.Random(seed)
    rep = Report()
    wanted = set(crash_points(trace, points, rng))
    disk, marks, seen = Disk(trace), list(before), set()
    root = os.path.join(work, "state")
    turn = 0
    for k in range(len(trace.ops) + 1):
        if k:
            op = trace.ops[k - 1]
            disk.apply(op)
            if op[2] == "mark":
                marks.append(op[3])
        if k not in wanted:
            continue
        rep.points += 1
        plans = [CORNERS[(turn + i) % len(CORNERS)] for i in range(corners)]
        plans += [RANDOM[(turn + i) % len(RANDOM)] for i in range(randoms)]
        turn += 1
        for i, (names, data) in enumerate(plans):
            srng = random.Random(f"{seed}:{k}:{i}")
            tree = disk.state(names, data, srng)
            tree = {p[len("data/"):]: v for p, v in tree.items() if p.startswith("data/")}
            if not sqlite:
                tree = {p: v for p, v in tree.items() if not p.startswith("store/_cache/")}
            h = hashlib.sha256(str(len(marks)).encode())
            for p in sorted(tree):
                h.update(repr((p, tree[p] is None, len(tree[p] or b""))).encode() + (tree[p] or b""))
            if h.digest() in seen:
                continue
            seen.add(h.digest())
            rep.states += 1
            shutil.rmtree(root, ignore_errors=True)
            write_tree(root, tree)
            with quick(P):
                bad = check(root, marks, P, cold=srng.random() < 0.5)
            if bad:
                rep.failed.append(f"[op {k} of {len(trace.ops)}, names={names} data={data}, "
                                  f"seed {seed}:{k}:{i}] " + "; ".join(bad[:4]))
                if keep and len(rep.failed) <= 5:
                    write_tree(os.path.join(keep, str(len(rep.failed))), tree)
                if stop_at and len(rep.failed) >= stop_at:
                    shutil.rmtree(root, ignore_errors=True)
                    return rep
    shutil.rmtree(root, ignore_errors=True)
    return rep


def marks_until(trace: Trace, k: int) -> list[str]:
    return [op[3] for op in trace.ops[:k] if op[2] == "mark"]


def second_cut(work: str, trace: Trace, P: dict, *, cuts: int, points: int, randoms: int, seed: int = 0,
               keep: str = "") -> Report:
    """Cut the power, let memd recover and work on - and cut it again,
    mostly while it recovers."""
    rng = random.Random(f"second {seed}")
    total = Report()
    for c in range(cuts):
        k = rng.randrange(len(trace.ops) // 10, len(trace.ops))
        disk = Disk(trace)
        for op in trace.ops[:k]:
            disk.apply(op)
        tree = disk.state(*rng.choice(RANDOM), rng)
        tree = {p[len("data/"):]: v for p, v in tree.items() if p.startswith("data/")}
        P2 = {**P, "session": c + 1}
        again, _ = record(work, P2, use_strace=True, start=tree, name=f"again{c}")
        opened = next(i for i, op in enumerate(again.ops) if op[2] == "mark" and '"t": "a"' in op[3])
        again.ops = again.ops[:opened + (len(again.ops) - opened) // 3]
        rep = sweep(work, again, P2, points=points, corners=1, randoms=randoms, seed=seed * 1000 + c,
                    before=marks_until(trace, k), keep=os.path.join(keep, f"again{c}") if keep else "")
        total.points += rep.points
        total.states += rep.states
        total.failed += [f"(first cut at op {k}) {f}" for f in rep.failed]
    return total

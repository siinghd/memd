"""Power-loss child: one deterministic workload on a Memory, with every
intent and every acknowledgment written to a journal outside the data root.

The parent runs it under strace; the journal's write calls then sit in the
trace between the calls of memd, which tells what was acknowledged when. It
never closes cleanly at the end (os._exit).

argv: src root journal params.json hooks-file ("" = no Python-level recorder)
params: seed, enc, rounds, deadline, audit (flush_every), audit_rotate (a
        ledger segment's bytes), rotate_bytes, snap, session (> 0: the store
        is what a power cut left of an earlier session), lex (lexical_backend),
        break (SABOTAGE)
"""
import json
import os
import pickle
import random
import sys
import threading
import time

src, root, journal, params, hooks_out = sys.argv[1:6]
sys.path[:0] = [src, os.path.dirname(os.path.abspath(__file__))]
with open(params) as f:
    P = json.load(f)

from memd.engine.memory import Memory  # noqa: E402
from memd.storage import audit, crypto, engine, objectstore  # noqa: E402,F401


def _no_fsync_in(cls, method: str, when=lambda *a, **kw: True) -> None:
    """`method` of `cls` without the fsyncs that it makes."""
    real = getattr(cls, method)
    local = threading.local()
    fsync = os.fsync

    def quiet(fd):
        if not getattr(local, "off", False):
            fsync(fd)

    def call(*a, **kw):
        local.off = when(*a, **kw)
        try:
            return real(*a, **kw)
        finally:
            local.off = False
    os.fsync = quiet
    setattr(cls, method, staticmethod(call) if isinstance(cls.__dict__[method], staticmethod) else call)


# the flushes that a test removes, to prove that the checker sees the loss
SABOTAGE = {
    "wal-fsync": lambda: _no_fsync_in(objectstore.LocalLogWriter, "sync"),
    "wal-dir-fsync": lambda: _no_fsync_in(objectstore.LocalLogWriter, "__init__"),
    "ops-fsync": lambda: _no_fsync_in(objectstore.LocalObjectStore, "append",
                                      lambda _self, key, _data: key.endswith("/ops")),
    "put-fsync": lambda: _no_fsync_in(objectstore.LocalObjectStore, "put"),
    "key-fsync": lambda: _no_fsync_in(crypto.LocalKeyEnvelope, "_write_secret"),
    "destroy-dir-fsync": lambda: _no_fsync_in(objectstore.LocalObjectStore, "remove_prefix"),
}
if P.get("snap"):
    engine.NamespaceStore.SNAPSHOT_MIN_RECORDS = 5
if P.get("audit_rotate"):
    audit.AuditLog.ROTATE_BYTES, audit.AuditLog.KEEP_SEGMENTS = P["audit_rotate"], 3

trace = None
if hooks_out:
    from powerloss import Hooks, Trace

    trace = Trace(os.environ["MEMD_POWER_BASE"], journal, cwd=os.getcwd())
    Hooks(trace).install()
if P.get("break"):   # (on top of the hooks, or they would still see the call)
    SABOTAGE[P["break"]]()

jfd = os.open(journal, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
jlock = threading.Lock()
rng = random.Random(P["seed"])
serial = [P.get("session", 0) * 1_000_000]   # (numbers no earlier session used)


def J(**kw) -> None:
    with jlock:
        os.write(jfd, json.dumps(kw).encode() + b"\n")


def text(what: str) -> str:
    """A unique content: a word of its own, and enough bytes that some
    records span sectors and pages."""
    with jlock:
        serial[0] += 1
        n = serial[0]
        size = rng.choice((0, 40, 300, 700, 3000))
    return f"w{P['seed']}x{n} {what} " + "pad " * (size // 4)


def do(op: str, fn, texts=(), ids=(), ns="default"):
    """Run one operation between its intent and its acknowledgment."""
    with jlock:
        serial[0] += 1
        n = serial[0]
    J(t="i", n=n, op=op, ns=ns, texts=list(texts), ids=list(ids))
    got = fn()
    out = {} if got is None else got
    J(t="a", n=n, **out)
    return out


def rows(m) -> dict:
    """What the index serves now: {id: [content, superseded_by]}."""
    m.ns.index.flush()
    with m.ns.index._lock:
        cur = m.ns.index._con.execute("SELECT id, content, superseded_by FROM records WHERE deleted=0")
        return {i: [c, s] for i, c, s in cur.fetchall()}


CFG = {"embedder": "hash", "rate_max_writes": 10**9, "dup_max_repeats": 10**9, "lexical_backend": P["lex"],
       "hard_delete_deadline_ms": P["deadline"], "audit_flush_every": P["audit"], "forwarding": "off"}
live: list[str] = []
facts: dict[str, list[str]] = {}


def opened() -> Memory:
    m = Memory(root, encrypt=P["enc"], config=CFG)
    m.engine.wal_rotate_bytes = m.ns.wal_rotate_bytes = P.get("rotate_bytes", 1 << 20)
    return m


def add(m, ns="default"):
    t = text("note")
    out = do("add", lambda: {"ids": m.add(t, user_id="u", namespace=ns)}, [t], ns=ns)
    if ns == "default":
        live.extend(out["ids"])


def add_events(m, session=None):
    ts = [text("event") for _ in range(rng.randint(2, 6))]
    out = do("add_events", lambda: {"ids": m.add_events(
        [{"content": t, "user_id": "u", "session_id": session} for t in ts])}, ts)
    live.extend(out["ids"])


def remember(m, key):
    t = text(f"fact of {key}")

    def run():
        rid = m.remember(t, entity_keys=[key], user_id="u")
        sup = {}
        for old in facts.get(key, []):
            r = m.ns.index.get_by_id(old, include_deleted=True)
            if r is not None and not r.deleted and r.time.superseded_by:
                sup[old] = r.time.superseded_by
        facts.setdefault(key, []).append(rid)
        return {"ids": [rid], "sup": sup}
    live.extend(do("remember", run, [t])["ids"])


def delete(m, n, hard):
    ids = [live.pop(rng.randrange(len(live))) for _ in range(min(n, len(live)))]
    if n == 1 and ids:
        do("hard" if hard else "delete", lambda: m.delete(ids[0], hard=hard) and None, ids=ids)
    elif ids:
        do("hard" if hard else "delete", lambda: m.delete_many(ids, hard=hard) and None, ids=ids)


def close_session(m, key):
    add_events(m, session=key)
    t = text("turn: my name is Ada and I live in Paris.")
    out = do("add", lambda: {"ids": m.add(t, user_id="u", session_id=key)}, [t])
    live.extend(out["ids"])

    def run():
        m.close_session(key, user_id="u")
        return {"rows": rows(m)}
    now = do("close_session", run)["rows"]
    live.extend(i for i in now if i not in live)


def parallel(m):
    """Appends that share an fsync: several frames wait for it at a time."""
    ts = [[text("parallel") for _ in range(3)] for _ in range(3)]
    got: list[str] = []

    def run(mine):
        for t in mine:
            got.extend(do("add", lambda t=t: {"ids": m.add(t, user_id="u")}, [t])["ids"])
    threads = [threading.Thread(target=run, args=(mine,)) for mine in ts]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    live.extend(sorted(got))


def compact(m):
    if P["deadline"] < 1000:
        time.sleep(P["deadline"] / 1000 + 0.002)   # the hard deletes are due
    do("compact", lambda: m.compact() and None)


def reopen(m, wipe=False) -> Memory:
    do("close", lambda: m.close())
    if wipe:   # another node: the index comes from the snapshot, or a replay
        cache = os.path.join(root, "store", "_cache")
        for fn in sorted(os.listdir(cache)):
            if not os.path.isdir(os.path.join(cache, fn)):
                os.unlink(os.path.join(cache, fn))
    got: list[Memory] = []
    do("open", lambda: got.append(opened()))
    return got[0]


got: list[Memory] = []
do("open", lambda: got.append(opened()))
m = got[0]
if P.get("session"):
    live = sorted(rows(m))
    J(t="rows", rows=rows(m))   # what the recovery found is the state from here on
for r in range(P["rounds"]):
    for _ in range(2):
        add(m)
    add_events(m)
    remember(m, "city")
    parallel(m)
    delete(m, 1, hard=False)
    delete(m, 1, hard=True)
    remember(m, "city")
    if r % 2 == 0:
        do("rotate", lambda: m.ns.rotate("power") and None)
    delete(m, 8, hard=bool(r % 2))
    add(m, ns="side")
    close_session(m, f"s{r}")
    delete(m, 2, hard=True)
    compact(m)
    do("destroy", lambda: m.destroy_namespace("side") and None, ns="side")
    add_events(m)
    m = reopen(m, wipe=bool(r % 2 == 0))
    add(m)
    delete(m, 2, hard=False)
if trace is not None:
    m.flush()
    with open(hooks_out, "wb") as f:
        pickle.dump(vars(trace), f)
os._exit(0)

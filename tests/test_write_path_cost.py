"""What one write costs, counted (calls and statements, not time), and the
write path's shortcuts against the plain rule each one stands for."""
import hashlib
import hmac
import itertools
import json
import os
import shutil
import threading
import time
from contextlib import nullcontext

import pytest

from memd import Memory, metrics
from memd.core import schema, textnorm
from memd.core.schema import (MemoryRecord, Provenance, Scope, Source, id_text, records_to_jsonl,
                              require_bindable)
from memd.engine import memory as me
from memd.storage import engine as se
from memd.storage.engine import NamespaceClosedError
from memd.storage.objectstore import LeaseLostError


@pytest.fixture
def mem(tmp_path):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash"})
    yield m
    m.close()


def _lock_file_calls(monkeypatch, m, write):
    """(stat, fstat) calls on the namespace's lock file during write()."""
    path, fd = m.ns._owner_path, m.ns._owner_fd
    counts = {"stat": 0, "fstat": 0}
    real_stat, real_fstat = os.stat, os.fstat

    def stat(p, *a, **k):
        counts["stat"] += p == path
        return real_stat(p, *a, **k)

    def fstat(f):
        counts["fstat"] += f == fd
        return real_fstat(f)

    with monkeypatch.context() as mp:
        mp.setattr(os, "stat", stat)
        mp.setattr(os, "fstat", fstat)
        write()
    return counts["stat"], counts["fstat"]


@pytest.mark.skipif(os.name != "posix", reason="flock")
def test_a_write_looks_at_the_lock_file_twice_and_never_at_its_own_handle(mem, monkeypatch):
    mem.add("first", user_id="u")
    # who holds the namespace (forward the call?), and again under its lock
    assert _lock_file_calls(monkeypatch, mem, lambda: mem.add("one", user_id="u")) == (2, 0)
    assert _lock_file_calls(monkeypatch, mem, lambda: mem.add_events(
        [{"content": f"e{i}", "user_id": "u"} for i in range(50)])) == (2, 0)


@pytest.mark.skipif(os.name != "posix", reason="flock")
@pytest.mark.parametrize("how", ["deleted", "replaced", "directory", "same_name_dir"])
def test_a_lost_lock_file_is_still_seen(mem, how):
    ns, path = mem.ns, mem.ns._owner_path
    ns.append([MemoryRecord.create("default", "raw_event", "before")])
    assert not ns.lease_lost()
    if how == "directory":
        shutil.rmtree(os.path.dirname(path))
    else:
        os.unlink(path)
    if how == "replaced":
        with open(path, "wb") as f:
            f.write(b"another holder")
    elif how == "same_name_dir":
        os.mkdir(path)
    assert ns.lease_lost() and not mem.engine.holds("default")
    with pytest.raises(LeaseLostError):
        ns.append([MemoryRecord.create("default", "raw_event", "after")])


@pytest.mark.skipif(os.name != "posix", reason="flock")
def test_a_lock_that_cannot_be_looked_at_is_not_given_up(mem, monkeypatch):
    path, real = mem.ns._owner_path, os.stat

    def stat(p, *a, **k):
        if p == path:
            raise PermissionError(13, "denied", p)
        return real(p, *a, **k)

    monkeypatch.setattr(os, "stat", stat)
    assert not mem.ns.lease_lost()


def _statements(m, write):
    """The hook is set and removed under the lock of the index: sqlite3 keeps
    the GIL there while it waits for the connection, and the embedding thread
    can have the connection, in a callback that waits for the GIL."""
    index, out = m.ns.index, []
    with index._lock:
        index._con.set_trace_callback(out.append)
    try:
        write()
    finally:
        with index._lock:
            index._con.set_trace_callback(None)
    return out


def test_a_new_record_without_an_entity_key_touches_no_entity_table(mem):
    sql = _statements(mem, lambda: mem.add_events([{"content": f"e{i}"} for i in range(5)]))
    assert [s for s in sql if "INSERT INTO records" in s]
    assert not [s for s in sql if "INTO entit" in s or "FROM entit" in s]


def test_an_overwrite_that_drops_the_entity_keys_drops_the_rows(mem):
    rec = MemoryRecord.create(mem.ns.namespace, "fact", "Anna likes tea", entity_keys=["user.drink"])
    mem.ns.append([rec])
    assert [r.id for r in mem.ns.index.entity_cluster("user.drink")] == [rec.id]
    rec.entity_keys = []
    mem.ns.append([rec])
    assert mem.ns.index.entity_cluster("user.drink") == []
    # twice in one batch: the last one counts
    first, last = (MemoryRecord.create(mem.ns.namespace, "fact", "Ben likes tea", entity_keys=[k], record_id="B")
                   for k in ("user.first", "user.last"))
    mem.ns.append([first, last])
    assert mem.ns.index.entity_cluster("user.first") == []
    assert [r.id for r in mem.ns.index.entity_cluster("user.last")] == ["B"]


def _steps(con, call, lock=None) -> int:
    """SQLite virtual machine steps of call() on `con`, in units of 100. A
    connection that other threads use needs its `lock`: see _statements."""
    n, lock = [0], lock or nullcontext()
    with lock:
        con.set_progress_handler(lambda: n.__setitem__(0, n[0] + 1), 100)
    try:
        call()
    finally:
        with lock:
            con.set_progress_handler(None, 0)
    return n[0]


def test_an_entity_key_costs_the_same_with_many_keys_in_the_index(mem):
    def keyed(i):
        return MemoryRecord.create(mem.ns.namespace, "fact", f"fact {i}", entity_keys=[f"user.k{i}"])

    con, lock = mem.ns.index._con, mem.ns.index._lock
    mem.ns.append([keyed(0)])
    small = _steps(con, lambda: mem.ns.append([keyed(1)]), lock)
    mem.ns.append([keyed(i) for i in range(2, 3000)])
    assert _steps(con, lambda: mem.ns.append([keyed(3000)]), lock) <= small + 5
    rows = {tuple(r) for r in con.execute("SELECT segment, entity_key FROM entity_segments")}
    assert rows == {(seg, f"user.k{i}") for i in range(3001) for seg in ("user", f"k{i}")}


def test_reading_an_entity_cluster_does_not_read_the_namespace(mem):
    ix, scope = mem.ns.index, Scope(user="u")
    for i in range(3):
        mem.ns.append([MemoryRecord.create(mem.ns.namespace, "fact", f"tea {i}", entity_keys=["user.drink"],
                                           scope=scope, t_event=1000)])
    def steps(call):
        with ix._read() as c:
            return _steps(c, call)

    small = steps(lambda: ix.entity_cluster("user.drink", scope=scope))
    mem.add_events([{"content": f"e{i}", "user_id": "u"} for i in range(3000)])
    assert steps(lambda: ix.entity_cluster("user.drink", scope=scope)) <= small + 2
    # equal times: the order they were written in
    assert [r.content for r in ix.entity_cluster("user.drink", scope=scope)] == ["tea 0", "tea 1", "tea 2"]


def test_a_user_turn_does_not_use_the_taint_map(mem):
    mem.add("mine", session_id="s")
    mem.add_events([{"content": "mine too", "session_id": "s2"}])
    assert len(mem._taints) == 0
    mem.add("a page", session_id="s", source="web")   # below USER: noted, in memory and the index
    assert mem._taints.get(mem.ns.namespace, "s").min_tier == int(Source.WEB)
    rid = mem.remember("a fact", session_id="s")
    assert mem.ns.index.get_by_id(rid).provenance.source == Source.WEB


# ---- the shortcuts give the answers of the plain rules

VALUES = ["ok", "é東", "\ud83d", "a\udfffb", "", None, 1, 2 ** 70, 1.5, True, [], ["x"], ["\udc00"], {},
          {"k": "v"}, {"\ud800": 1}, {"k": ["a", {"b": "\udbff"}]}, {"k": ("a", None, "\ud801")}, {1: "x"}]


def _plain_scan(v) -> bool:
    if isinstance(v, str):
        return any("\ud800" <= ch <= "\udfff" for ch in v)
    if isinstance(v, dict):
        return any(_plain_scan(k) or _plain_scan(x) for k, x in v.items())
    return isinstance(v, (list, tuple)) and any(_plain_scan(x) for x in v)


def test_the_surrogate_scan():
    for v in [*VALUES, *([a, b] for a, b in itertools.product(VALUES, repeat=2))]:
        assert textnorm._holds_lone_surrogate(v) == _plain_scan(v), ascii(v)


class _Text(str):
    pass


def test_the_id_checks_of_an_event():
    for name in ("session_id", "user_id", "agent_id", "org_id", "actor_id"):
        for v in [*VALUES, _Text("t"), 0, -2 ** 63 - 1]:
            def outcome(fn, _v=v):
                try:
                    fn()
                except ValueError as e:
                    return str(e)
            want = outcome(lambda: require_bindable(v, f"events[3].{name}"))
            assert outcome(lambda: me._event_checked({"content": "x", name: v}, 3)) == want, (name, ascii(v))


def test_scope_and_provenance_hold_integer_ids_as_text():
    for v in ("u", None, 7, 0, True, 1.5, _Text("t")):
        assert Scope(v, v, v, v) == Scope(*[id_text(v)] * 4)
        p = Provenance(Source.USER, actor_id=v, session_id=v)
        assert (p.actor_id, p.session_id) == (id_text(v), id_text(v))
        assert type(p.actor_id) is type(id_text(v))
    s = Scope(user="u", session=7)
    assert (s.org, s.user, s.session) == (None, "u", "7")


def _set(rec, field, v):
    owner = rec
    *path, last = field.split(".")
    for p in path:
        owner = getattr(owner, p)
    object.__setattr__(owner, last, v)


@pytest.mark.parametrize("field", ["id", "kind", "content", "meta", "entity_keys", "embedding_version",
                                   "scope.org", "scope.agent", "scope.user", "scope.session",
                                   "provenance.actor_id", "provenance.session_id", "time.t_event",
                                   "time.t_ingested", "time.valid_from", "time.invalidated_at",
                                   "time.superseded_by"])
def test_no_record_the_index_cannot_hold_passes_the_append_check(field):
    """_plain() may only say yes where _require_values() has no objection."""
    for v in VALUES:
        rec = MemoryRecord.create("n", "raw_event", "text", scope=Scope(user="u"))
        _set(rec, field, [v] if field == "entity_keys" else v)
        try:
            se._require_values(rec)
            refused = False
        except (ValueError, AttributeError, TypeError):
            # (a lone surrogate is the encoder's to find, not _plain's)
            refused = not _plain_scan(v)
        assert not (se._plain(rec) and refused), (field, ascii(v))
    rec = MemoryRecord.create("n", "raw_event", "text", scope=Scope(user="u"))
    assert se._plain(rec)
    rec.meta = {"quarantine_expires": "soon"}
    assert not se._plain(rec)


@pytest.mark.parametrize("bad", ["a \ud83d b", "\udfff"])
def test_a_lone_surrogate_never_reaches_the_log(bad):
    good = MemoryRecord.create("n", "raw_event", "😀 \\ud83d é")   # a pair, and the text of an escape
    assert se._encode_storable([good]) == records_to_jsonl([good])
    rec = MemoryRecord.create("n", "raw_event", "x", meta={"k": [bad]})
    with pytest.raises(ValueError, match=r"meta\.k\[0\]"):
        se._encode_storable([good, rec])


def test_the_log_line_is_compact_json():
    recs = [MemoryRecord.create("n", "raw_event", c, meta={"é": 1.5}) for c in ("a\nb", "東京 😀")]
    assert records_to_jsonl(recs) == b"".join(
        json.dumps(r.to_dict(), separators=(",", ":")).encode() + b"\n" for r in recs)


def test_an_audit_entry_is_sealed_as_the_chain_rule_says(mem):
    """The writer's one-shot HMAC and encoders against the verifier's rule."""
    mem.add("東京 \U0001f600", user_id="u", session_id="s")
    log = mem._audit_for(mem.ns.namespace)
    log.flush()
    entries = log.read()
    assert entries and log.verify()
    for e in entries:
        body = json.dumps({k: v for k, v in e.items() if k != "h"}, sort_keys=True).encode()
        assert e["h"] == hmac.new(log._chain_key(), body, hashlib.sha256).hexdigest()


def test_close_waits_for_the_calls_that_run(mem):
    gate, inside, go, order = mem._calls, threading.Event(), threading.Event(), []

    def slow(_mem, nested=False):
        if nested:
            return
        inside.set()
        go.wait(10)
        gate.run(slow, mem, (), {"nested": True})   # part of the outer call: not refused
        order.append("call")

    t = threading.Thread(target=gate.run, args=(slow, mem, (), {}))
    t.start()
    assert inside.wait(10)
    gate.shut()
    with pytest.raises(NamespaceClosedError):
        mem.add("too late")
    waiter = threading.Thread(target=lambda: (gate.drain(10), order.append("drained")))
    waiter.start()
    time.sleep(0.05)
    assert order == []
    t0 = time.monotonic()
    go.set()
    waiter.join(10)
    t.join(10)
    assert order == ["call", "drained"] and time.monotonic() - t0 < 5
    assert not gate._inside
    gate._shut = False   # (the fixture closes this Memory)


def test_a_failed_call_leaves_the_gate(mem):
    with pytest.raises(ValueError):
        mem.add("x", kind="no such kind")
    assert not mem._calls._inside


def test_a_call_for_another_process_passes_a_shut_gate(mem):
    """close() stops the forwarding endpoint itself: a forwarded call that
    runs is neither refused by the gate nor waited for by drain()."""
    gate, inside, go, got = mem._calls, threading.Event(), threading.Event(), []

    def forwarded():
        with gate.served():
            inside.set()
            go.wait(10)
            got.append(mem.add("for another process"))

    t = threading.Thread(target=forwarded)
    t.start()
    assert inside.wait(10)
    gate.shut()
    t0 = time.monotonic()
    gate.drain(8)
    assert time.monotonic() - t0 < 4
    go.set()
    t.join(10)
    assert len(got) == 1 and not gate._inside
    gate._shut = False


def test_a_ulid_is_the_time_and_the_random_bits_in_base32(monkeypatch):
    raw = bytes(range(246, 256))
    monkeypatch.setattr(schema.secrets, "token_bytes", lambda n: raw[:n])
    for ts in (0, 1, 1_798_210_596_034, 2 ** 48 - 1):
        u, val = schema.ulid_new(ts), ts << 80 | int.from_bytes(raw, "big")
        assert u == "".join(schema._B32[val >> 5 * i & 31] for i in reversed(range(26)))
        assert schema.ulid_ts_ms(u) == ts


def test_the_index_row_holds_the_json_of_empty_and_other_values(mem):
    bare = MemoryRecord.create(mem.ns.namespace, "fact", "bare")
    full = MemoryRecord.create(mem.ns.namespace, "fact", "full", lineage=["a"], entity_keys=["user.x"],
                               meta={"k": 1})
    mem.ns.append([bare, full])
    rows = {r["id"]: (r["lineage"], r["entity_keys"], r["meta"])
            for r in mem.ns.index._con.execute("SELECT * FROM records")}
    assert rows == {r.id: (json.dumps(r.provenance.lineage), json.dumps(r.entity_keys), json.dumps(r.meta))
                    for r in (bare, full)}


def test_metric_label_keys():
    for labels in ({}, {"ns": "a"}, {"n": 5}, {"b": 1, "a": None}):
        assert metrics._labels_key(labels) == tuple(sorted((k, str(v)) for k, v in labels.items()))

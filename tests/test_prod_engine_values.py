"""Values the index cannot hold, at the write boundary and in an old log.

A time past signed 64 bits, or a list where an id belongs, was written to
the WAL first and refused by SQLite after that. Every replay then raised:
one bad call and the namespace could not open again. The write must raise
ValueError before anything is logged, and a log that holds such a record
already must open.
"""
import json
import os
import sqlite3

import pytest

from memd.core.schema import MemoryRecord, Scope
from memd.engine.memory import Memory
from memd.metrics import METRICS
from memd.storage.engine import _frame_encode, _wal_stamp

BIG = 2 ** 70


def _mem(root, **cfg) -> Memory:
    base = {"embedder": "hash", "reranker": "none", "lexical_backend": "fts5"}
    return Memory(str(root), encrypt=False, config={**base, **cfg})


def _skipped(reason: str) -> float:
    return sum(x["value"] for x in METRICS.snapshot()["counters"].get("memd_replay_records_skipped_total", [])
               if x["labels"].get("reason") == reason)


def _drop_index(path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.unlink(path + suffix)


BAD_CALLS = {
    "add t_event too big": lambda m, rid: m.add("x", t_event=2 ** 63),
    "add t_event too small": lambda m, rid: m.add("x", t_event=-2 ** 63 - 1),
    "add t_event not a number": lambda m, rid: m.add("x", t_event="2026-01-01"),
    "add t_event nan": lambda m, rid: m.add("x", t_event=float("nan")),
    "add t_event inf": lambda m, rid: m.add("x", t_event=float("inf")),
    "add user_id list": lambda m, rid: m.add("x", user_id=["u1"]),
    "add user_id huge int": lambda m, rid: m.add("x", user_id=BIG),
    "add session_id dict": lambda m, rid: m.add("x", session_id={"a": 1}),
    "add actor_id list": lambda m, rid: m.add("x", actor_id=["a"]),
    "add meta list": lambda m, rid: m.add("x", meta=[1]),
    "add user_id false": lambda m, rid: m.add("x", user_id=False),
    "add user_id true": lambda m, rid: m.add("x", user_id=True),
    "add user_id 0.0": lambda m, rid: m.add("x", user_id=0.0),
    "add session_id false": lambda m, rid: m.add("x", session_id=False),
    "add actor_id false": lambda m, rid: m.add("x", actor_id=False),
    "add_events agent_id false": lambda m, rid: m.add_events([{"content": "ok"}, {"content": "x", "agent_id": False}]),
    "observe user_id false": lambda m, rid: m.observe([{"role": "user", "content": "x"}], "y", user_id=False),
    "remember org_id 0.0": lambda m, rid: m.remember("x", org_id=0.0),
    # (they matched the records of user "0", user "1")
    "search user_id false": lambda m, rid: m.search("x", user_id=False),
    "find_ids user_id true": lambda m, rid: m.find_ids("x", user_id=True),
    "forget user_id 0.0": lambda m, rid: m.forget("x", user_id=0.0),
    "close_session user_id false": lambda m, rid: m.close_session("s", user_id=False),
    "session_raw_count user_id false": lambda m, rid: m.session_raw_count("s", user_id=False),
    "add link target list": lambda m, rid: m.add("x", kind="link", meta={"target": ["b"]}),
    "add link type none": lambda m, rid: m.add("x", kind="link", meta={"target": "b", "link_type": None}),
    "add_events t_event": lambda m, rid: m.add_events([{"content": "ok"}, {"content": "x", "t_event": BIG}]),
    "add_events user_id list": lambda m, rid: m.add_events([{"content": "x", "user_id": ["a"]}]),
    "remember t_event": lambda m, rid: m.remember("x", t_event=BIG),
    "remember valid_from": lambda m, rid: m.remember("x", valid_from=BIG),
    "remember valid_from text": lambda m, rid: m.remember("x", valid_from="soon"),
    "remember org_id list": lambda m, rid: m.remember("x", org_id=["o"]),
    "add quarantine_expires text": lambda m, rid: m.add("x", meta={"quarantine_expires": "x"}),
    "add quarantine_expires big": lambda m, rid: m.add("x", meta={"quarantine_expires": BIG}),
    "add quarantine_expires list": lambda m, rid: m.add("x", meta={"quarantine_expires": [1]}),
    "add_events quarantine_expires": lambda m, rid: m.add_events(
        [{"content": "ok"}, {"content": "x", "meta": {"quarantine_expires": "x"}}]),
    "search as_of": lambda m, rid: m.search("x", as_of=2 ** 63),
    "search as_of text": lambda m, rid: m.search("x", as_of="2026-01-01"),
    "find_ids as_of": lambda m, rid: m.find_ids("x", as_of=2 ** 63),
    "forget as_of": lambda m, rid: m.forget("x", as_of="2026-01-01"),
    "delete list": lambda m, rid: m.delete([rid]),
    "delete empty list": lambda m, rid: m.delete([]),
    "delete hard dict": lambda m, rid: m.delete({"id": rid}, hard=True),
    "delete_many nested": lambda m, rid: m.delete_many([[rid]]),
}


@pytest.mark.parametrize("name", list(BAD_CALLS))
def test_a_value_the_index_cannot_hold_is_refused_before_the_log(tmp_path, name):
    root = tmp_path / "d"
    m = _mem(root)
    try:
        rid = m.add("precious memory")[0]
        seq = m.ns.manifest.seq
        with pytest.raises(ValueError):
            BAD_CALLS[name](m, rid)
        assert m.ns.manifest.seq == seq, "the refused call reached the log"
        m.add("still writable")
        path = m.ns.index.path
    finally:
        m.close()
    _drop_index(path)   # the reopen replays the whole log
    m = _mem(root)
    try:
        assert {i.content for i in m.search("precious writable").items} == {"precious memory", "still writable"}
    finally:
        m.close()


def test_the_error_names_the_field(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        with pytest.raises(ValueError, match="'t_event'"):
            m.add("x", t_event=BIG)
        with pytest.raises(ValueError, match=r"'events\[1\].t_event'"):
            m.add_events([{"content": "ok"}, {"content": "x", "t_event": BIG}])
        with pytest.raises(ValueError, match="'valid_from'"):
            m.remember("x", valid_from=-BIG)
        with pytest.raises(ValueError, match="'as_of'"):
            m.search("x", as_of=BIG)
        with pytest.raises(ValueError, match="'meta.quarantine_expires'"):
            m.add("x", meta={"quarantine_expires": "x"})
        with pytest.raises(ValueError, match=r"'events\[0\].user_id'"):
            m.add_events([{"content": "x", "user_id": ["a"]}])
    finally:
        m.close()


@pytest.mark.parametrize("t_event,stored", [
    (1.5e12, 1_500_000_000_000), ("1500000000000", 1_500_000_000_000),
    (2 ** 63 - 1, 2 ** 63 - 1), (-2 ** 63, -2 ** 63), (0, 0),
])
def test_times_that_worked_still_work(tmp_path, t_event, stored):
    root = tmp_path / "d"
    m = _mem(root)
    try:
        a = m.add("zebra raw", t_event=t_event)[0]
        b = m.remember("zebra fact", t_event=t_event, valid_from=-5.0)
        path = m.ns.index.path
        assert m.get(a)["time"]["t_event"] == stored
    finally:
        m.close()
    _drop_index(path)
    m = _mem(root)
    try:
        assert m.get(a)["time"]["t_event"] == m.get(b)["time"]["t_event"] == stored
        assert len(m.search("zebra").items) == 2
    finally:
        m.close()


def test_integer_ids_still_work(tmp_path):
    """An application's integer user id worked before the lone-surrogate
    check, which joined the ids as strings and raised after the append."""
    root = tmp_path / "d"
    m = _mem(root)
    try:
        m.add("zebra of 42", user_id=42, session_id=7)
        m.remember("zebra fact of 42", user_id=42)
        path = m.ns.index.path
    finally:
        m.close()
    _drop_index(path)
    m = _mem(root)
    try:
        # in v0.5.2 only the text of the id found them
        assert len(m.search("zebra", user_id="42").items) == 2
        assert len(m.search("zebra", user_id=42).items) == 2
        assert len(m.find_ids("zebra", user_id=42)) == 2
        assert not m.search("zebra", user_id="43").items
    finally:
        m.close()


def test_user_zero_is_a_user(tmp_path):
    """0 is false in Python: a record of user 0 was stored without an owner,
    so every other user's search found it."""
    m = _mem(tmp_path / "d")
    try:
        m.add("zebra event", user_id=0)
        m.add_events([{"content": "zebra batch", "user_id": 0}])
        m.remember("zebra fact", user_id=0)
        assert len(m.search("zebra", user_id=0).items) == 3
        assert not m.search("zebra", user_id=1).items
    finally:
        m.close()


def test_actor_zero_is_an_actor(tmp_path):
    """Integer 0 was replaced by the default actor, in the record and in the
    audit log. An empty actor still means the default."""
    m = _mem(tmp_path / "d")
    try:
        added = m.add("p", actor_id=0, user_id=5)[0]
        batched = m.add_events([{"content": "q", "actor_id": 0, "user_id": 5}])[0]
        remembered = m.remember("r", actor_id=0, user_id=5)
        for rid in (added, batched, remembered):
            assert m.get(rid)["provenance"]["actor_id"] == "0"
        actors = {e["target"]: e["actor"] for e in m.audit.read()}
        assert (actors[added], actors[remembered]) == ("0", "0")
        assert m.get(m.add("s", actor_id="", user_id=5)[0])["provenance"]["actor_id"] == "user:5"
    finally:
        m.close()


def test_closing_the_session_of_user_zero_takes_no_other_users_rows(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        m.add("I live in Oslo", user_id=0, session_id=5)
        m.add_events([{"content": "I work at Initech", "user_id": 7, "session_id": 5},
                      {"content": "I live in Paris", "user_id": 7, "session_id": 5}])
        m.add("nobody said this", session_id=5)
        for user in (0, "0"):
            assert m.session_raw_count(5, user_id=user) == 2   # (a row without an owner counts)
        assert m.session_raw_count(5, user_id="") == 1         # as in search(): no user's rows
        assert m.session_raw_count(5) == 4
        assert m.close_session(5, user_id=0)["raw_considered"] == 2
        assert not m.search("Initech Paris", user_id=7, kinds=["fact"]).items
    finally:
        m.close()


@pytest.mark.parametrize("field,value", [
    ("t_event", 2 ** 63), ("t_ingested", BIG), ("valid_from", BIG), ("invalidated_at", BIG)])
def test_the_storage_append_refuses_one_too(tmp_path, field, value):
    m = _mem(tmp_path / "d")
    try:
        rec = MemoryRecord.create(namespace=m.ns.namespace, kind="raw_event", content="fine")
        setattr(rec.time, field, value)
        with pytest.raises(ValueError, match=field):
            m.ns.append([rec])
        with pytest.raises(ValueError, match="'op.id'"):
            m.ns.append_op({"op": "tombstone", "id": ["x"], "at": 1})
        with pytest.raises(ValueError, match="'op.at'"):
            m.ns.append_op({"op": "tombstone", "id": "x", "at": BIG})
        m.add("still writable")
    finally:
        m.close()


def _poison(root, mutate=None, op=None) -> str:
    """A namespace with one good record and, after it, a frame an older build
    logged: a record changed by `mutate`, or an op. Returns the bad id."""
    m = _mem(root)
    m.add("good one")
    ns, seq = m.ns, m.ns.manifest.seq + 1
    rec = MemoryRecord.create(namespace=ns.namespace, kind="raw_event", content="bad one", scope=Scope(user="u"))
    path, store = ns.index.path, m.engine.store
    wal, ops = (os.path.join(store.root, k) for k in (ns.wal_key, ns.ops_key))
    m.close()
    if op is None:
        d = rec.to_dict()
        mutate(d)
        payload = _wal_stamp((json.dumps(d, separators=(",", ":")) + "\n").encode(), seq)
    else:
        payload = json.dumps({**op, "seq": seq}).encode()
    with open(wal if op is None else ops, "ab") as f:
        f.write(_frame_encode(payload))
    _drop_index(path)
    return rec.id


@pytest.mark.parametrize("mutate,reason", [
    (lambda d: d["time"].update(t_event=BIG), "time_out_of_range"),
    (lambda d: d["time"].update(valid_from=BIG), "time_out_of_range"),
    (lambda d: d["time"].update(t_event="2026-01-01"), "time_out_of_range"),
    (lambda d: d["scope"].update(user=["u1"]), "unindexable_value"),
    (lambda d: d["provenance"].update(session_id={"a": 1}), "unindexable_value"),
    (lambda d: d.update(kind="link", meta={"target": ["b"]}), "unindexable_value"),
])
def test_a_namespace_that_holds_such_a_record_opens(tmp_path, mutate, reason, caplog):
    root = tmp_path / "d"
    bad = _poison(root, mutate)
    before = _skipped(reason)
    m = _mem(root)
    try:
        assert _skipped(reason) >= before + 1
        assert any(bad in r.getMessage() for r in caplog.records)
        assert [i.content for i in m.search("good").items] == ["good one"]
        assert m.get(bad) is None
        assert bad.encode() in m.export_jsonl(), "the export must still hold the record"
        m.add("still writable")
        m.compact(force=True)
        assert bad.encode() in m.export_jsonl(), "a compaction must keep it"
        path = m.ns.index.path
    finally:
        m.close()
    _drop_index(path)
    m = _mem(root)
    try:
        assert {i.content for i in m.search("good writable").items} == {"good one", "still writable"}
    finally:
        m.close()


@pytest.mark.parametrize("expires", ["x", [1], {"a": 1}])
@pytest.mark.parametrize("quarantined", [False, True])
def test_a_logged_quarantine_expiry_that_is_no_time_does_not_stop_a_fold(tmp_path, expires, quarantined):
    """Compaction and export raised for good, so a hard delete never purged."""
    root = tmp_path / "d"
    m = _mem(root)
    secret = m.add("secret data")[0]
    m.close()
    meta = {"quarantine_expires": expires, "k": 1, **({"quarantined": True} if quarantined else {})}
    bad = _poison(root, lambda d: d.update(meta=meta))
    m = _mem(root)
    try:
        assert bad.encode() in m.export_jsonl()
        m.delete(secret, hard=True)
        m.compact(force=True)
        kept = [json.loads(line) for line in m.export_jsonl().splitlines()]
        # a record in quarantine stays there: no expiry can release it
        assert [d["meta"] for d in kept if d["id"] == bad] == [
            {"k": 1, **({"quarantined": True} if quarantined else {})}]
        assert len(m.search("bad").items) == (0 if quarantined else 1)
    finally:
        m.close()
    for d, _, names in os.walk(root / "store"):
        for n in names:
            with open(os.path.join(d, n), "rb") as f:
                assert b"secret data" not in f.read(), n


def test_a_logged_quarantine_op_with_a_bad_expiry_folds(tmp_path):
    root = tmp_path / "d"
    m = _mem(root)
    rid = m.add("held back")[0]
    m.close()
    _poison(root, op={"op": "quarantine", "id": rid, "flag": True, "expires": "x"})
    m = _mem(root)
    try:
        m.compact(force=True)
        assert rid.encode() in m.export_jsonl()
        assert not [i for i in m.search("held").items if i.id == rid]
        with pytest.raises(ValueError, match="op.expires"):
            m.ns.append_op({"op": "quarantine", "id": rid, "flag": True, "expires": "x"})
    finally:
        m.close()


def test_a_logged_meta_that_is_not_an_object_reads_back(tmp_path):
    root = tmp_path / "d"
    bad = _poison(root, lambda d: d.update(meta=[1]))
    m = _mem(root)
    try:
        assert m.get(bad)["meta"] == {"not_an_object": [1]}
        m.compact(force=True)
        assert len(m.search("one").items) == 2
    finally:
        m.close()


@pytest.mark.parametrize("op", [
    {"op": "tombstone", "id": ["x"], "at": 1},
    {"op": "tombstone", "id": [], "at": 1},
    {"op": "hard_delete", "id": {"a": 1}, "deadline": 1},
    {"op": "supersede", "old": "x", "new": ["y"], "at": 1},
])
def test_a_namespace_that_holds_such_an_op_opens(tmp_path, op):
    root = tmp_path / "d"
    _poison(root, op=op)
    m = _mem(root)
    try:
        assert [i.content for i in m.search("good").items] == ["good one"]
        m.add("still writable")
        m.compact(force=True)
        assert len(m.export_jsonl().splitlines()) == 2
    finally:
        m.close()


def test_a_logged_delete_with_a_bad_time_still_deletes(tmp_path):
    root = tmp_path / "d"
    m = _mem(root)
    rid = m.add("delete me")[0]
    m.close()
    _poison(root, op={"op": "tombstone", "id": rid, "at": BIG})
    m = _mem(root)
    try:
        assert m.get(rid) is None
        assert rid.encode() not in m.export_jsonl()
    finally:
        m.close()


def test_the_storage_append_refuses_a_bad_quarantine_expiry(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        rec = MemoryRecord.create(namespace="default", kind="raw_event", content="x",
                                  meta={"quarantine_expires": "x"})
        seq = m.ns.manifest.seq
        with pytest.raises(ValueError, match="quarantine_expires"):
            m.ns.append([rec])
        assert m.ns.manifest.seq == seq
        for ok in (None, 1, 2 ** 62):
            m.add("fine", meta={"quarantine_expires": ok})
        m.compact(force=True)
    finally:
        m.close()


def test_http_a_time_out_of_range_is_a_client_error(tmp_path):
    from fastapi.testclient import TestClient

    from memd.server.http import create_app

    app = create_app(data_dir=str(tmp_path / "data"), keys_path=str(tmp_path / "keys.json"))
    full, _ = app.state.keystore.create("acme", name="t")
    c = TestClient(app, raise_server_exceptions=False)
    c.headers["Authorization"] = f"Bearer {full}"
    try:
        for path, body in (("events", {"events": [{"content": "x", "t_event": 2 ** 63}]}),
                           ("memories", {"content": "x", "t_event": 2 ** 63}),
                           ("memories", {"content": "x", "valid_from": 2 ** 63})):
            r = c.post(f"/v1/ns/acme/{path}", json=body)
            assert r.status_code in (400, 422), r.text
            assert c.post("/v1/ns/acme/memories", json={"content": "good"}).status_code == 201
    finally:
        app.state.engine.close()


# ------------------------------------------- such a value in an old index, not only in the log

@pytest.mark.parametrize("lexical", ["fts5", "auto"])
@pytest.mark.parametrize("older_build_wrote", ["the file", "a row after a downgrade"])
@pytest.mark.parametrize("column,value", [
    ("t_event", "2024-01-01"), ("t_event", float("inf")), ("valid_from", "soon"), ("invalidated_at", "never")])
def test_an_index_row_with_a_time_that_is_none_is_left_out_at_open(
        tmp_path, column, value, older_build_wrote, lexical, caplog):
    """v0.5.2 put t_event="2024-01-01" in the index. Nothing read the record
    again from the log, so every search that met the row failed."""
    root = tmp_path / "d"
    m = _mem(root, lexical_backend=lexical)
    good = m.add("alice prefers coffee", user_id="alice")[0]
    half = m.add("carol tried coffee once")[0]
    bad = m.remember("bob drinks coffee on trips", user_id="bob", entity_keys=["user.drink"])
    m._embed_worker.drain(30)
    path = m.ns.index.path
    m.close()
    con = sqlite3.connect(path)
    con.execute(f"UPDATE records SET {column}=? WHERE id=?", (value, bad))
    con.execute("UPDATE records SET t_event=1.5 WHERE id=?", (half,))
    if older_build_wrote == "the file":
        con.execute("UPDATE meta SET v='3' WHERE k='schema_version'")
    else:
        con.execute("UPDATE meta SET v='0' WHERE k='folded_hwm'")
    con.commit()
    con.close()

    before = _skipped("time_out_of_range")
    m = _mem(root, lexical_backend=lexical)
    try:
        assert _skipped("time_out_of_range") == before + 1
        assert any(bad in r.getMessage() for r in caplog.records)
        assert {i.id for i in m.search("coffee").items} == {good, half}
        assert m.search("what is the latest coffee?").items
        assert set(m.find_ids("coffee")) == {good, half}
        assert m.get(bad) is None
        assert m.get(half)["time"]["t_event"] == 1      # as the log reads back
        assert bad.encode() in m.export_jsonl(), "the export must still hold the record"
        assert m.ns.index._con.execute("SELECT count(*) FROM entities").fetchone()[0] == 0
        m.ns.index._con.execute("INSERT INTO fts(fts, rank) VALUES('integrity-check', 1)")
        new = m.add("dave likes coffee")[0]             # (its rowid is not the removed row's)
        assert {i.id for i in m.search("coffee").items} == {good, half, new}
    finally:
        m.close()
    m = _mem(root, lexical_backend=lexical)
    try:
        assert _skipped("time_out_of_range") == before + 1, "removed once, not at each open"
        assert {i.id for i in m.search("coffee").items} == {good, half, new}
    finally:
        m.close()


# --------------------------------------------------------- one check for each record, at every door

def test_a_record_is_checked_once_on_the_write_path(tmp_path, monkeypatch):
    from memd.storage import engine as st

    m = _mem(tmp_path / "d")
    calls = []
    real_fault, real_dict = st._index_fault, MemoryRecord.to_dict
    monkeypatch.setattr(st, "_index_fault", lambda r: calls.append("fault") or real_fault(r))
    monkeypatch.setattr(MemoryRecord, "to_dict", lambda r: calls.append("dict") or real_dict(r))
    try:
        m.add_events([{"content": f"event {i}", "user_id": "u"} for i in range(20)])
        assert calls.count("fault") <= 20
        assert calls.count("dict") == 20, "one walk: the one that makes the log frame"
    finally:
        m.close()


HIGH, LOW = "\ud83d", "\ude00"


@pytest.mark.parametrize("text", [
    HIGH, LOW, LOW + HIGH, HIGH + "x" + LOW, "\U0001f600" + LOW, HIGH + "\U0001f600",
    # the escape written out as text, next to a real half
    "\\ud83d" + LOW, HIGH + "\\ude00", "\\" + HIGH, "\\\\ud83d" + LOW])
@pytest.mark.parametrize("where", ["content", "meta value", "meta key", "nested", "user", "entity", "lineage"])
def test_the_storage_append_refuses_a_lone_surrogate_anywhere(tmp_path, where, text):
    m = _mem(tmp_path / "d")
    try:
        rec = MemoryRecord.create(namespace=m.ns.namespace, kind="fact", content="fine")
        if where == "content":
            rec.content = text
        elif where == "user":
            rec.scope = Scope(user=text)
        elif where == "entity":
            rec.entity_keys = [text]
        elif where == "lineage":
            rec.provenance.lineage = [text]
        else:
            rec.meta = {"meta value": {"a": text}, "meta key": {text: 1}, "nested": {"a": [{"b": (text,)}]}}[where]
        fine = MemoryRecord.create(namespace=m.ns.namespace, kind="fact", content="fine too")
        seq = m.ns.manifest.seq
        with pytest.raises(ValueError, match="lone surrogate"):
            m.ns.append([fine, rec])
        assert m.ns.manifest.seq == seq
    finally:
        m.close()


@pytest.mark.parametrize("text", ["\U0001f600", "\\ud83d", "\\ud83d\\ude00", "\uac00\ud7a3", "\\\U0001f600"])
def test_valid_text_that_resembles_a_surrogate_is_stored(tmp_path, text):
    m = _mem(tmp_path / "d")
    try:
        rid = m.add_events([{"content": text, "meta": {text: text}}])[0]
        got = m.get(rid)
        assert got["content"] == text and got["meta"][text] == text
    finally:
        m.close()

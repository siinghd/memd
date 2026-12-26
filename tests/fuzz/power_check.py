"""Power-loss checker: what a memd store must hold after a power cut, from
the journal of what was acknowledged before it - and whether it does."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3

from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter
from memd.storage.engine import _op_batch


class Expect:
    """The acknowledged state after the journal lines `marks`, and what the
    operations in flight may have added to it."""

    def __init__(self, marks: list[str]):
        self.live: dict[str, str] = {}               # id -> content
        self.sup: dict[str, str] = {}                # id -> the id that superseded it
        self.dead: set[str] = set()
        self.purged: dict[str, str] = {}             # hard-deleted, and a compaction ran since
        self.hard: dict[str, str] = {}
        self.side: dict[str, str] = {}
        self.side_dead: set[str] = set()
        self.side_gone = False
        self.side_known = True   # no operation on it was cut short
        self.audited: set[str] = set()
        flight: dict[int, dict] = {}
        for line in marks:
            e = json.loads(line)
            if e["t"] == "i":
                flight[e["n"]] = e
            elif e["t"] == "rows":   # a session that recovered: what it found is the state
                self.live = {i: c for i, (c, _s) in e["rows"].items()}
                self.sup = {i: s for i, (_c, s) in e["rows"].items() if s}
                self.side_known &= not any(f["ns"] == "side" for f in flight.values())
                flight.clear()
            elif e["t"] == "a":
                self._acked(flight.pop(e["n"]), e)
        self.flight = list(flight.values())
        self.maybe_dead = {i for f in self.flight if f["op"] in ("delete", "hard") for i in f["ids"]}

    def _acked(self, i: dict, a: dict) -> None:
        op = i["op"]
        if op in ("add", "add_events", "remember"):
            got = dict(zip(a["ids"], i["texts"], strict=True))
            if i["ns"] == "side":
                self.side.update(got)
                self.side_gone = False
                return
            self.live.update(got)
            self.sup.update(a.get("sup") or {})
            if op != "add_events":
                self.audited.update(a["ids"])
        elif op in ("delete", "hard"):
            for rid in i["ids"]:
                self.dead.add(rid)
                text = self.live.pop(rid)
                if op == "hard":
                    self.hard[rid] = text
        elif op == "close_session":
            self.live = {rid: c for rid, (c, _s) in a["rows"].items()}
            self.sup = {rid: s for rid, (_c, s) in a["rows"].items() if s}
        elif op == "compact":
            self.purged.update(self.hard)
        elif op == "destroy":
            self.side_dead.update(self.side)
            self.side, self.side_gone, self.side_known = {}, True, True

    def problems(self, got: dict[str, tuple[str, str | None]], what: str, short: bool = False) -> list[str]:
        """What is wrong with `got`, the {id: (content, superseded_by)} that
        `what` serves. `short`: a cut between two ops ended the ops log, so
        an unacknowledged delete can be there in part."""
        out = []
        for rid, text in self.live.items():
            if rid not in got:
                if rid not in self.maybe_dead:
                    out.append(f"{what}: LOST the acknowledged {rid} ({text[:12]})")
            elif got[rid][0] != text:
                out.append(f"{what}: WRONG CONTENT of {rid}")
        for rid in self.dead & set(got):
            out.append(f"{what}: UNDONE the acknowledged delete of {rid}")
        superseding = any(f["op"] in ("remember", "close_session") for f in self.flight)
        for rid, new in self.sup.items():
            if rid in got and got[rid][1] != new and not superseding:
                out.append(f"{what}: UNDONE the supersede of {rid} (now {got[rid][1]})")
        extra = {rid: c for rid, (c, _s) in got.items() if rid not in self.live and rid not in self.dead}
        texts = set(extra.values())
        for f in self.flight:
            mine = texts & set(f["texts"])
            if mine and len(mine) != len(set(f["texts"])):
                out.append(f"{what}: HALF-APPLIED {f['op']}: {len(mine)} of {len(f['texts'])} records")
            texts -= mine
            if f["op"] in ("delete", "hard"):
                left = [i for i in f["ids"] if i in got]
                if left and len(left) != len(f["ids"]) and not short:
                    out.append(f"{what}: HALF-APPLIED {f['op']}: {len(left)} of {len(f['ids'])} not deleted")
        if texts and not any(f["op"] == "close_session" for f in self.flight):
            out.append(f"{what}: UNKNOWN records {[t[:24] for t in sorted(texts)][:3]}")
        return out


def _exported(m: Memory, ns: str | None = None) -> dict[str, tuple[str, str | None]]:
    out = {}
    for line in m.export_jsonl(namespace=ns).splitlines():
        d = json.loads(line)
        out[d["id"]] = (d["content"], (d.get("time") or {}).get("superseded_by"))
    return out


def _short_append(m: Memory) -> bool:
    """Whether the ops log holds an append whose last ops are missing. (The
    open leaves one only if the log ended exactly between two of its ops.)"""
    spans: list = []
    m.ns._scan_ops(m.ns.store.get(m.ns.ops_key) or b"", None, spans)
    ends = [(_op_batch(op), op["seq"]) for _at, op in spans]
    return any(batch[1] != seq and (i + 1 == len(ends) or ends[i + 1][0] != batch)
               for i, (batch, seq) in enumerate(ends))


def _indexed(m: Memory) -> dict[str, tuple[str, str | None]]:
    ix = m.ns.index
    ix.flush()
    with ix._lock:
        return {i: (c, s) for i, c, s in ix._con.execute(
            "SELECT id, content, superseded_by FROM records WHERE deleted=0").fetchall()}


def _agree(m: Memory, what: str) -> tuple[dict, list[str]]:
    exp, idx = _exported(m), _indexed(m)
    out = []
    if m.ns.last_export_skipped:
        out.append(f"{what}: the export left out {m.ns.last_export_skipped}")
    for name, a, b in (("only the index has", idx, exp), ("only the log has", exp, idx)):
        only = sorted(set(a) - set(b))
        if only:
            out.append(f"{what}: INDEX AND LOG DISAGREE: {name} {[(i, a[i][0][:12]) for i in only[:3]]}")
    diff = [i for i in set(exp) & set(idx) if exp[i] != idx[i]]
    if diff:
        out.append(f"{what}: INDEX AND LOG DISAGREE on {diff[:3]}")
    return exp, out


def _unfound(m: Memory, texts: dict[str, str], what: str) -> list[str]:
    """Live records that the bm25 lane (FTS5 or tantivy) does not find by
    the word that only they have."""
    f = IndexFilter(include_quarantined=True)
    lost = [rid for rid, text in texts.items()
            if rid not in {h.record.id for h in m.ns.index.search_bm25(text.split()[0], f, limit=50)}]
    return [f"{what}: SEARCH does not find {len(lost)} of {len(texts)} live records: {lost[:3]}"] if lost else []


def _index_sound(path: str, what: str) -> list[str]:
    con = sqlite3.connect(path)
    try:
        bad = con.execute("PRAGMA integrity_check").fetchone()[0]
        con.execute("INSERT INTO fts(fts, rank) VALUES('integrity-check', 1)")
        return [] if bad == "ok" else [f"{what}: CORRUPT INDEX: {bad}"]
    except sqlite3.DatabaseError as ex:
        return [f"{what}: CORRUPT INDEX: {ex}"]
    finally:
        con.close()


def _purged_text(root: str, purged: dict[str, str]) -> list[str]:
    """Files that still hold a purged text (its first word is unique)."""
    con = sqlite3.connect(os.path.join(root, "store", "_cache", "default.sqlite"))
    try:
        # a fact extracted from a purged turn repeats its words, and stays: in
        # the files too when it is soft-deleted
        others = " ".join(c for i, c in con.execute("SELECT id, content FROM records") if i not in purged)
    finally:
        con.close()
    needles = {rid: text.split()[0].encode() + b" " for rid, text in purged.items()
               if text.split()[0] + " " not in others}
    out = []
    for rel, data in _files(root):
        left = [rid for rid, n in needles.items() if n in data]
        if left:
            out.append(f"PURGED TEXT of {left[:2]} is back in {rel}")
    return out


def check(root: str, marks: list[str], P: dict, cold: bool) -> list[str]:
    """Open memd on the state in `root` and compare it with the journal; then
    write, and open once more (`cold`: without the local index)."""
    want = Expect(marks)
    cfg = {"embedder": "hash", "rate_max_writes": 10**9, "dup_max_repeats": 10**9,
           "lexical_backend": P["lex"], "hard_delete_deadline_ms": P["deadline"],
           "audit_flush_every": P["audit"], "forwarding": "off", "vector_selfheal": False}

    def opened() -> Memory:
        return Memory(root, encrypt=P["enc"], config=cfg)

    out: list[str] = []
    step = "open"
    m = None
    try:
        # (looked at before anything opens it)
        side_there = os.path.exists(os.path.join(root, "store", "ns", "side", "manifest.json"))
        m = opened()
        exp, bad = _agree(m, "after the cut")
        out += bad + want.problems(exp, "after the cut", _short_append(m))
        if not m.audit.verify():
            out.append("AUDIT CHAIN broken after the cut")
        elif P["audit"] == 1 and not P.get("audit_rotate"):   # (each entry is flushed; none is pruned)
            lost = want.audited - {e["target"] for e in m.audit.read()}
            if lost:
                out.append(f"AUDIT ENTRIES lost: {sorted(lost)[:3]}")
        step = "search"
        known = {i: c for i, c in want.live.items() if i in exp and exp[i][1] is None}
        out += _unfound(m, known, "after the cut")
        for rid, text in list(want.live.items())[-2:]:
            if rid in exp and exp[rid][1] is None:
                hits = m.search(text.split()[0], user_id="u", budget_tokens=100_000).items
                if rid not in {h.id for h in hits}:
                    out.append(f"after the cut: SEARCH does not find {rid}")
        step = "side namespace"
        busy = not want.side_known or any(f["ns"] == "side" for f in want.flight)
        if want.side_gone and side_there and not busy:
            out.append("UNDONE the destroy of a namespace")
        if want.side and not busy:
            got = _exported(m, "side")
            if {i: c for i, (c, _s) in got.items()} != want.side:
                out.append(f"side namespace: {len(got)} records, {len(want.side)} acknowledged")
        step = "write"
        new = m.add("wpost after the cut", user_id="u")
        new += m.add_events([{"content": f"wpost{k} after", "user_id": "u"} for k in range(3)])
        gone = [i for i in list(exp)[:1]] + new[-1:]
        for rid in gone:
            m.delete(rid)
        after = {**exp, **{i: None for i in new}}
        for rid in gone:
            after.pop(rid)
        step = "close"
        m.close()
        m = None
        out += _index_sound(os.path.join(root, "store", "_cache", "default.sqlite"), "after the cut")
        if not P["enc"] and want.purged:
            out += _purged_text(root, want.purged)
        step = "second open"
        if cold:
            shutil.rmtree(os.path.join(root, "store", "_cache"))
        m = opened()
        again, bad = _agree(m, "second open")
        out += bad
        out += _unfound(m, {i: c for i, c in known.items() if i in again}, "second open")
        if set(again) != set(after):
            out.append(f"second open: LOST {sorted(set(after) - set(again))[:3]}, "
                       f"UNDONE {sorted(set(again) - set(after))[:3]}")
        if any(again[i] != v for i, v in after.items() if v is not None and i in again):
            out.append("second open: other contents than the first")
        if not m.audit.verify():
            out.append("AUDIT CHAIN broken at the second open")
    except Exception as ex:  # noqa: BLE001 - what the test looks for
        out.append(f"{step.upper()} FAILED: {type(ex).__name__}: {str(ex)[:300]}")
    finally:
        if m is not None:
            try:
                m.close()
            except Exception as ex:  # noqa: BLE001
                out.append(f"CLOSE FAILED: {type(ex).__name__}: {str(ex)[:200]}")
    return out


def _files(root: str):
    for dp, _dirs, files in os.walk(root):
        for fn in files:
            p = os.path.join(dp, fn)
            with open(p, "rb") as f:
                yield os.path.relpath(p, root), f.read()

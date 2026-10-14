"""Findings of a review of the CJK and folding work.

  - A long CJK query became one OR term per character pair: 50,000
    characters gave ~50,000 terms (26 s on FTS5 against 44 ms before).
  - NFKC can expand text ("ﷺ" is 18 characters): the folded terms of one
    record had no size limit (11x the content).
  - A hyphenated word glued to CJK ("COVID-19疫情很严重") was found by
    tantivy but not by FTS5: its two parts were in different columns.
  - The pattern extractor's key slug kept only [a-z0-9]: "I prefer чай" and
    "I prefer 寿司" both had the key "user.pref.", and superseded each other.
  - The migration found the rows to fold with GLOB, which stops at a NUL.
  - A row that an older build wrote into a v3 index (folded NULL) was never
    filled in.
  - Two processes that opened one v2 index at the same time both ran the
    migration: the fts table was malformed.
  - A lone surrogate in a query raised UnicodeEncodeError from search().
"""
import os
import random
import sqlite3
import subprocess
import sys
import time

import pytest

from memd.core.schema import MemoryRecord, Scope, Source
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, NamespaceIndex, _fts_escape
from memd.index.tantivy_lexical import tantivy_available
from tests.test_cjk import _as_v2_store

TANTIVY = pytest.mark.skipif(not tantivy_available(), reason="memd[fast] (tantivy) is not installed")
BACKENDS = ["fts5", pytest.param("tantivy", marks=TANTIVY)]
F = IndexFilter(scope=Scope(user="u"))
# the children import the memd this test imported
SRC = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["memd"].__file__)))


def _mem(root, backend: str, **cfg) -> Memory:
    base = {"embedder": "hash", "reranker": "none", "lexical_backend": backend,
            "rate_max_writes": 10 ** 9, "dup_max_repeats": 10 ** 9}
    base.update(cfg)
    return Memory(str(root), encrypt=False, config=base)


def _settle(m: Memory, backend: str) -> None:
    m.flush()
    if backend == "tantivy":
        assert m.ns.index.lexical.drain(30) and m.ns.index.lexical.ready()


def _rec(content: str) -> MemoryRecord:
    return MemoryRecord.create(namespace="n", kind="raw_event", content=content, scope=Scope(user="u"))


# ------------------------------------------------------------ 1: no duplicate terms

def test_the_folded_column_repeats_no_term_of_the_content_column(tmp_path):
    m = _mem(tmp_path / "d", "fts5")
    try:
        docs = ["deploy notes: 東京タワー rollout canary", "москва", "café", "東京", "猫", "Москва"]
        m.add_events([{"content": c, "user_id": "u"} for c in docs])
        m.flush()
        with m.ns.index._read() as c:
            rows = dict(c.execute("SELECT content, folded FROM records").fetchall())
        assert rows["deploy notes: 東京タワー rollout canary"] == "東京 京タ タワ ワー"
        assert [rows[k] for k in ("москва", "café", "東京", "猫")] == [None] * 4
        assert rows["Москва"] == "москва"
    finally:
        m.close()


# ------------------------------------------------------------ 2: long queries

HAN = "".join(chr(c) for c in range(0x4e00, 0x9fa5))


def _long_cjk(n: int, seed: int = 5) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(HAN) for _ in range(n))


def test_a_long_cjk_query_has_at_most_64_folded_terms_spread_over_it():
    q = _long_cjk(50_000)
    terms = _fts_escape(q).split()
    assert len(terms) == 64
    assert terms[0] == q[:2] and terms[-1] == q[-2:], "spread from the start to the end"
    assert _fts_escape(q) == _fts_escape(q), "deterministic"
    # ASCII terms are not capped: an English query keeps every word
    words = [f"w{i}" for i in range(300)]
    assert _fts_escape(" ".join(words)).split() == words
    assert len(_fts_escape(" ".join(words) + " " + q).split()) == 300 + 64


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_50k_character_cjk_query_is_fast(tmp_path, backend):
    m = _mem(tmp_path / "d", backend)
    try:
        rng = random.Random(1)
        m.add_events([{"content": "".join(rng.choice(HAN[:400]) for _ in range(30)), "user_id": "u"}
                      for _ in range(2000)])
        _settle(m, backend)
        short = _long_cjk(20, seed=2)
        m.ns.index.search_bm25(short, F, limit=20)
        t0 = time.perf_counter()
        for _ in range(3):
            m.ns.index.search_bm25(short, F, limit=20)
        base = (time.perf_counter() - t0) / 3
        q = _long_cjk(50_000, seed=3)
        t0 = time.perf_counter()
        m.ns.index.search_bm25(q, F, limit=20)
        dt = time.perf_counter() - t0
        assert dt < max(20 * base, 0.5), f"50K-char CJK query {dt * 1000:.0f} ms vs {base * 1000:.1f} ms"
        t0 = time.perf_counter()
        m.search(q, user_id="u")
        assert time.perf_counter() - t0 < 3.0
    finally:
        m.close()


# ------------------------------------------------------------ 3: expansion

def test_the_folded_terms_of_a_record_are_capped():
    from memd.core import textnorm

    content = "ﷺ" * 100_000    # NFKC: 18 characters each
    folded = textnorm.fts_folded(content)
    cap = 4 * len(content.encode())
    assert folded and cap - 100 < len(folded.encode()) <= cap
    terms = folded.split()
    whole = textnorm.split(textnorm.fold(content))
    assert terms == whole[:len(terms)], "cut at a term boundary, from the start"
    tv = textnorm.tantivy_text(content)
    assert len(tv.encode()) <= len(content.encode()) + cap
    assert tv.split()[:len(terms)] == terms, "tantivy keeps the same terms"
    # normal text is far below the cap
    for t in ("東京タワーに行きました。" * 50, "Москва " * 100, "ｶﾀｶﾅ" * 100):
        assert textnorm.fts_folded(t).split() == textnorm.split(textnorm.fold(t))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_huge_expansion_record_is_still_found(tmp_path, backend):
    m = _mem(tmp_path / "d", backend)
    try:
        m.add_events([{"content": "ﷺ" * 20_000, "user_id": "u"}, {"content": "other text", "user_id": "u"}])
        _settle(m, backend)
        assert len(m.ns.index.search_bm25("صلى", F, limit=5)) == 1
    finally:
        m.close()


# ------------------------------------------------------------ 4: hyphens next to CJK

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_hyphenated_word_glued_to_cjk(tmp_path, backend):
    m = _mem(tmp_path / "d", backend)
    try:
        docs = ["COVID-19疫情很严重", "Wi-Fi密码是多少", "e-mail 地址", "plain covid report", "Москва-Сити 很大"]
        m.add_events([{"content": c, "user_id": "u"} for c in docs])
        _settle(m, backend)

        def q(text):
            return sorted(h.record.content for h in m.ns.index.search_bm25(text, F, limit=20))

        assert q("COVID-19") == ["COVID-19疫情很严重"]
        assert q("covid-19疫情") == ["COVID-19疫情很严重"]
        assert q("wi-fi") == ["Wi-Fi密码是多少"]
        assert q("e-mail") == ["e-mail 地址"]
        assert q("москва-сити") == ["Москва-Сити 很大"]
        assert q("covid") == ["COVID-19疫情很严重", "plain covid report"]
    finally:
        m.close()


@TANTIVY
def test_backends_agree_on_words_glued_to_cjk(tmp_path):
    from tests.test_text_folding import _lane

    docs = ["COVID-19疫情很严重", "Wi-Fi密码是多少", "e-mail 地址", "Москва-Сити is big", "東京-大阪 線",
            "naïve approach", "Café au lait", "The Straße is closed", "x-ray検査", "abc_def東京",
            "Cafe\u0301 noir (decomposed)", "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ"]
    m = _mem(tmp_path / "d", "tantivy")
    try:
        m.add_events([{"content": c, "user_id": "u"} for c in docs])
        _settle(m, "tantivy")
        for q in ["COVID-19", "covid 19", "wi-fi", "wifi", "e-mail", "москва-сити", "東京-大阪", "x-ray",
                  "ray", "abc_def", "def", "café", "cafe", "noir", "strasse", "naïve", "ᏣᎳᎩ", "ꮳꮃꭹ"]:
            expr = " OR ".join(f'"{w}"' for w in _fts_escape(q).split())
            want = sorted(h.record.content for h in m.ns.index._fts5_bm25(expr, F, 50))
            got = sorted(_lane(m, "tantivy", q, limit=50))
            assert got == want, q
        # a decomposed é (NFD) is composed: café finds both forms, cafe neither
        assert len(_lane(m, "tantivy", "café", limit=50)) == 2
        assert _lane(m, "tantivy", "cafe", limit=50) == []
        assert _lane(m, "tantivy", "ᏣᎳᎩ", limit=50) == ["ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ"]
    finally:
        m.close()


# ------------------------------------------------------------ 5: pattern-extractor keys

def test_pattern_extractor_keys_keep_letters_of_every_script(tmp_path):
    from memd.pipeline.extractor import HeuristicExtractor, slug

    assert slug("green tea") == "green_tea" and slug("Vim/Neovim!!") == "vim_neovim", "ASCII as before"
    assert slug("a__b--c") == "a_b_c"
    ext = HeuristicExtractor()
    keys = {}
    for thing in ("чай", "кофе", "寿司", "ラーメン", "green tea"):
        rec = MemoryRecord.create(namespace="n", kind="raw_event", content=f"I prefer {thing}.",
                                  scope=Scope(user="u"), source=Source.USER)
        facts = ext.extract([rec])
        assert facts, thing
        keys[thing] = facts[0].entity_keys
    assert keys["green tea"] == ["user.pref.green_tea"]
    flat = [k for ks in keys.values() for k in ks]
    assert len(set(flat)) == 5, keys
    assert keys["чай"] == ["user.pref.чай"] and keys["寿司"] == ["user.pref.寿司"]

    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
    try:
        for i, thing in enumerate(("чай", "кофе", "寿司")):
            m.add(f"I prefer {thing}.", session_id=f"s{i}", user_id="u")
            m.close_session(f"s{i}")
        m.ns.index.flush()
        facts = [r for r in m.ns.index.all_records() if r.kind == "fact"]
        assert len(facts) == 3
        assert all(f.time.superseded_by is None for f in facts), [(f.content, f.entity_keys) for f in facts]
    finally:
        m.close()


# ------------------------------------------------------------ 6, 7: the fill

def test_the_migration_folds_a_row_with_an_embedded_nul(tmp_path):
    path = str(tmp_path / "x.sqlite")
    idx = NamespaceIndex(path)
    idx.upsert(_rec("abc\x00Москва"))
    idx.upsert(_rec("plain ascii"))
    idx.flush()
    idx.close()
    _as_v2_store(path)
    idx = NamespaceIndex(path)
    try:
        assert [h.record.content for h in idx.search_bm25("москва", F, limit=5)] == ["abc\x00Москва"]
    finally:
        idx.close()


def _old_binary_insert(path: str, rid: str, content: str) -> None:
    """A row as a build without the folded column writes it into a v3 file."""
    con = sqlite3.connect(path)
    try:
        con.execute("INSERT INTO records(id, kind, content, scope_user, source, t_event, t_ingested) "
                    "VALUES (?, 'raw_event', ?, 'u', 5, 1, 1)", (rid, content))
        con.commit()
    finally:
        con.close()


def test_rows_an_older_build_wrote_are_folded_at_open(tmp_path):
    path = str(tmp_path / "x.sqlite")
    idx = NamespaceIndex(path)
    idx.upsert(_rec("東京タワーに行きました"))
    idx.flush()
    idx.close()
    _old_binary_insert(path, "old-1", "Москва столица")
    _old_binary_insert(path, "old-2", "大阪城に行った")
    _old_binary_insert(path, "old-3", "plain ascii row")
    idx = NamespaceIndex(path)
    try:
        assert [h.record.id for h in idx.search_bm25("москва", F, limit=5)] == ["old-1"]
        assert [h.record.id for h in idx.search_bm25("大阪城", F, limit=5)] == ["old-2"]
        top = idx._con.execute("SELECT MAX(rowid) FROM records").fetchone()[0]
        assert int(idx.get_meta("folded_hwm")) == top
    finally:
        idx.close()
    # rows below the mark are not read again
    con = sqlite3.connect(path)
    con.execute("UPDATE records SET folded=NULL WHERE id='old-1'")
    con.commit()
    con.close()
    idx = NamespaceIndex(path)
    try:
        assert idx.search_bm25("москва", F, limit=5) == [], "below the mark: an in-place update stays as it is"
    finally:
        idx.close()


# ------------------------------------------------------------ 8: concurrent migration

_OPEN = """
import sys
sys.path.insert(0, {src!r})
from memd.index.sqlite_index import NamespaceIndex
idx = NamespaceIndex({path!r})
print(idx.get_meta('schema_version'))
idx.close()
"""


def test_processes_that_open_one_v2_index_at_once_migrate_it_once(tmp_path):
    rng = random.Random(4)
    n = 60_000
    for it in range(2):
        path = str(tmp_path / f"x{it}.sqlite")
        idx = NamespaceIndex(path)
        cyr = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
        recs = [_rec(f"note {i} " + " ".join(rng.choice(["deploy", "staging", "canary", "rollout"]) for _ in range(8))
                     if i % 5 < 3 else "".join(rng.choice(HAN[:300]) for _ in range(12)) + f" {i}"
                     if i % 5 == 3 else " ".join("".join(rng.choice(cyr) for _ in range(6)).capitalize()
                                                 for _ in range(5)) + f" {i}")
                for i in range(n)]
        for k in range(0, n, 5000):
            idx.upsert_batch([(r, None, "") for r in recs[k:k + 5000]])
        idx.flush()
        idx.close()
        _as_v2_store(path)
        code = _OPEN.format(src=SRC, path=path)
        procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 for _ in range(3)]
        outs = [p.communicate(timeout=300) for p in procs]
        assert [p.returncode for p in procs] == [0, 0, 0], [o[1].decode()[-300:] for o in outs]
        con = sqlite3.connect(path)
        try:
            con.execute("INSERT INTO fts(fts, rank) VALUES('integrity-check', 1)")
            nr = con.execute("SELECT count(*) FROM records").fetchone()[0]
            nd = con.execute("SELECT count(*) FROM fts_docsize").fetchone()[0]
            assert nr == nd == n
            word = recs[8].content[:2]   # a CJK record: its first bigram
            assert con.execute("SELECT count(*) FROM fts WHERE fts MATCH ?", (f'"{word}"',)).fetchone()[0] > 0
        finally:
            con.close()


# ------------------------------------------------------------ 10: lone surrogates

@pytest.mark.parametrize("q", ["\ud800", "東京\udfff", "a\ud83d", "\udc00\ud800 deploy"])
def test_a_lone_surrogate_in_a_query_is_searchable(tmp_path, q):
    m = _mem(tmp_path / "d", "fts5")
    try:
        m.add("東京タワーに行きました", user_id="u")
        m.add("deploy notes", user_id="u")
        res = m.search(q, user_id="u")
        assert isinstance(res.packed_context, str)
        if "東京" in q:
            assert any("東京" in i.content for i in res.items)
        m.find_ids(q, user_id="u")
    finally:
        m.close()


def test_a_lone_surrogate_through_http(tmp_path):
    from fastapi.testclient import TestClient

    from memd.server.http import create_app

    app = create_app(data_dir=str(tmp_path / "data"), keys_path=str(tmp_path / "keys.json"))
    full, _ = app.state.keystore.create("acme", name="t")
    t = TestClient(app)
    t.headers["Authorization"] = f"Bearer {full}"
    try:
        r = t.post("/v1/ns/acme/events", json={"events": [{"content": "東京タワー", "user_id": "u1"}]})
        assert r.status_code == 202
        r = t.post("/v1/ns/acme/search", content='{"query": "\\ud800 東京", "user_id": "u1"}',
                   headers={"content-type": "application/json"})
        assert r.status_code == 200, r.text
        assert any("東京" in i["content"] for i in r.json()["items"])
    finally:
        app.state.engine.close()

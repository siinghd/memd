"""Width and case folding for the lexical lanes, the hash embedder and
entity keys.

FTS5's `ascii` tokenizer lowercases ASCII only, while the query side
lowercases everything: "Москва", "Αθήνα" or "Ärger" in a record could not
be found by FTS5 at all (tantivy lowercases both sides, so the two backends
disagreed). Full-width and half-width forms (Ｇｏｏｇｌｅ, ｶﾀｶﾅ) did not
match their usual forms on either backend. Both sides now fold text with
NFKC and casefold, the same way on both backends and in the hash embedder.

normalize_entity_key replaced every non-ASCII character with "_" and
stripped it, so two different CJK keys ("用户.城市", "用户.名字") both
became "." - and a new fact on one superseded the other.
"""
import json
import random

import numpy as np
import pytest

from memd.core.schema import MemoryRecord, Scope
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, _fts_escape
from memd.index.tantivy_lexical import tantivy_available
from memd.metrics import METRICS
from tests.test_llm_extractor import FakeProvider, _chat

TANTIVY = pytest.mark.skipif(not tantivy_available(), reason="memd[fast] (tantivy) is not installed")
BACKENDS = ["fts5", pytest.param("tantivy", marks=TANTIVY)]
F = IndexFilter(scope=Scope(user="u"))

RU = "Москва — столица России"
EL = "Η Αθήνα είναι όμορφη πόλη"
DE = "Ärger mit der Straße in Köln"
WIDE = "Ｇｏｏｇｌｅで働いています"
HALF = "ｶﾀｶﾅで書きます"
DIGITS = "２０２４年に東京へ"
EN = "Alice works at Google in Zurich"
SMART = "the user’s “smart quotes” note"
CORPUS = [RU, EL, DE, WIDE, HALF, DIGITS, EN, SMART, "москва is lowercase here"]


def _counter(name: str) -> float:
    return sum(x["value"] for x in METRICS.snapshot()["counters"].get(name, []))


def _mem(root, backend: str, **cfg) -> Memory:
    base = {"embedder": "hash", "reranker": "none", "lexical_backend": backend,
            "rate_max_writes": 10 ** 9, "dup_max_repeats": 10 ** 9}
    base.update(cfg)
    return Memory(str(root), encrypt=False, config=base)


def _settle(m: Memory, backend: str) -> None:
    m.flush()
    if backend == "tantivy":
        lex = m.ns.index.lexical
        assert lex is not None and lex.drain(30) and lex.ready()


def _lane(m: Memory, backend: str, q: str, limit: int = 20) -> list[str]:
    before = _counter("memd_lexical_searches_total")
    got = [h.record.content for h in m.ns.index.search_bm25(q, F, limit=limit)]
    if backend == "tantivy":
        assert _counter("memd_lexical_searches_total") == before + 1, f"{q!r} was served by FTS5"
    return got


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    backend = request.param
    m = _mem(tmp_path / "d", backend)
    m.add_events([{"content": c, "user_id": "u"} for c in CORPUS])
    _settle(m, backend)
    try:
        yield m, backend
    finally:
        m.close()


# ------------------------------------------------------------ case

def test_cyrillic_capitals_are_found(store):
    m, b = store
    for q in ("москва", "Москва", "МОСКВА"):
        assert set(_lane(m, b, q)) == {RU, "москва is lowercase here"}, q
    assert _lane(m, b, "россии") == [RU]


def test_greek_capitals_are_found(store):
    m, b = store
    for q in ("αθήνα", "Αθήνα", "ΑΘΉΝΑ"):
        assert _lane(m, b, q) == [EL], q


def test_german_umlaut_capitals_and_sharp_s(store):
    m, b = store
    for q in ("ärger", "Ärger", "ÄRGER"):
        assert _lane(m, b, q) == [DE], q
    for q in ("Straße", "strasse", "STRASSE"):
        assert _lane(m, b, q) == [DE], q
    assert _lane(m, b, "köln") == [DE]
    assert _lane(m, b, "arger") == [], "folding does not remove accents"


# ------------------------------------------------------------ width

def test_full_width_latin_matches_ascii(store):
    m, b = store
    assert set(_lane(m, b, "Google")) == {WIDE, EN}
    assert set(_lane(m, b, "Ｇｏｏｇｌｅ")) == {WIDE, EN}
    assert _lane(m, b, "2024") == [DIGITS]
    assert _lane(m, b, "2024年") == [DIGITS]


def test_half_width_katakana_matches_full_width(store):
    m, b = store
    assert _lane(m, b, "カタカナ") == [HALF]
    assert _lane(m, b, "ｶﾀｶﾅ") == [HALF]


def test_full_width_syntax_never_reaches_fts5(store):
    """NFKC turns ＂ into a quote and ＯＲ into OR: folding happens before
    the terms are cleaned and quoted."""
    m, b = store
    for q in ("＂Ｇｏｏｇｌｅ＂ ＯＲ ＮＥＡＲ（ｘ）", "Ｇｏｏｇｌｅ＊", "ｃｏｎｔｅｎｔ：Ｇｏｏｇｌｅ"):
        assert WIDE in _lane(m, b, q), q
        assert '"' not in _fts_escape(q)


def test_text_with_only_ascii_letters_is_not_copied(tmp_path):
    """The derived column stays NULL for a record whose non-ASCII
    characters are only punctuation (smart quotes, dashes): its terms are
    exactly what they were."""
    m = _mem(tmp_path / "d", "fts5")
    try:
        m.add_events([{"content": c, "user_id": "u"} for c in CORPUS])
        m.flush()
        with m.ns.index._read() as c:
            rows = dict(c.execute("SELECT content, folded FROM records").fetchall())
        assert rows[SMART] is None and rows[EN] is None
        assert rows["москва is lowercase here"] is None, "already folded: the content column holds it"
        assert rows[RU] is not None and "москва" in rows[RU]
        assert _fts_escape(SMART) == "user users smart quotes note", "a possessive finds the word itself"
    finally:
        m.close()


@TANTIVY
def test_tantivy_and_fts5_agree_on_folded_text(tmp_path):
    rng = random.Random(4)
    words = ["Москва", "москва", "МОСКВА", "Россия", "Αθήνα", "ΑΘΗΝΑ", "Ärger", "Straße", "STRASSE",
             "Köln", "Ｇｏｏｇｌｅ", "Google", "ｶﾀｶﾅ", "カタカナ", "２０２４", "2024", "東京", "Zürich", "ZÜRICH"]
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 6))) + f" {i}" for i in range(150)]
    queries = ["москва", "Москва", "россия", "αθήνα", "ärger", "STRASSE", "straße", "köln", "google",
               "Ｇｏｏｇｌｅ", "カタカナ", "ｶﾀｶﾅ", "2024", "zürich", "Zürich ärger", "東京"]
    m = _mem(tmp_path / "d", "tantivy")
    try:
        m.add_events([{"content": d, "user_id": "u"} for d in docs])
        _settle(m, "tantivy")
        idx = m.ns.index
        for q in queries:
            expr = " OR ".join(f'"{w}"' for w in _fts_escape(q).split())
            want = {h.record.content for h in idx._fts5_bm25(expr, F, 500)}
            got = set(_lane(m, "tantivy", q, limit=500))
            assert want, q
            assert got == want, (q, got ^ want)
    finally:
        m.close()


# ------------------------------------------------------------ hash embedder

def test_the_hash_embedder_folds_width():
    from memd.pipeline.embedder import HashEmbedder

    e = HashEmbedder()
    for a, b in (("Ｇｏｏｇｌｅ", "google"), ("ｶﾀｶﾅで書きます", "カタカナで書きます"), ("２０２４年", "2024年")):
        va, vb = e.embed_one(a), e.embed_one(b)
        assert np.linalg.norm(va) > 0.99, a
        assert float(np.dot(va, vb)) > 0.999, (a, b)


# ------------------------------------------------------------ entity keys

def test_entity_keys_keep_cjk_and_other_letters():
    from memd.pipeline.extractor import normalize_entity_key as n

    assert n("用户.城市") == "用户.城市"
    assert n("用户.城市") != n("用户.名字")
    assert n("Москва.Погода") == "москва.погода"
    assert n("ＵＳＥＲ.Ｃｉｔｙ") == "user.city"
    assert n("user.Straße") == "user.strasse"
    for k in ("。", "...", "？！", "  ", "._.", "—"):
        assert n(k) == "", k
    # ASCII keys are normalized exactly as before
    assert n("User.Employer") == "user.employer"
    assert n("repo/build cmd") == "repo_build_cmd"
    assert n("__team..deploy__") == "team..deploy"


def _facts_by_content(m: Memory) -> dict:
    m.ns.index.flush()
    return {r.content: r for r in m.ns.index.all_records() if r.kind == "fact"}


def test_distinct_cjk_entity_keys_never_supersede_each_other(monkeypatch, tmp_path):
    provider = FakeProvider()
    try:
        monkeypatch.setenv("MEMD_EXTRACTION_API_KEY", "sk-test")
        monkeypatch.setenv("MEMD_EXTRACTION_BASE_URL", provider.base_url)
        m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
        try:
            provider.reply = lambda body: _chat(json.dumps([
                {"content": "用户住在北京", "entity_keys": ["用户.城市"]},
                {"content": "用户叫小明", "entity_keys": ["用户.名字"]},
                {"content": "标点一", "entity_keys": ["。"]},
            ]))
            m.add("我住在北京，我叫小明", session_id="s1", user_id="u1")
            m.close_session("s1")
            facts = _facts_by_content(m)
            assert {"用户住在北京", "用户叫小明"} <= set(facts)
            assert facts["用户住在北京"].entity_keys == ["用户.城市"]
            assert all(f.time.superseded_by is None for f in facts.values()), \
                {c: f.time.superseded_by for c, f in facts.items()}

            provider.reply = lambda body: _chat(json.dumps([
                {"content": "用户住在上海", "entity_keys": ["用户.城市"]},
                {"content": "标点二", "entity_keys": ["？"]},
            ]))
            m.add("我搬到上海了", session_id="s2", user_id="u1")
            m.close_session("s2")
            facts = _facts_by_content(m)
            assert facts["用户住在北京"].time.superseded_by == facts["用户住在上海"].id, "the same key supersedes"
            assert facts["用户叫小明"].time.superseded_by is None, "another key does not"
            # a punctuation-only key is no key: the fact is keyless (the
            # extraction path files a keyless fact under fact.general)
            assert facts["标点一"].entity_keys == ["fact.general"]
            assert facts["标点二"].entity_keys == ["fact.general"]
        finally:
            m.close()
    finally:
        provider.close()


def test_a_punctuation_only_explicit_key_supersedes_nothing(tmp_path):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
    try:
        a = m.remember("the first note", entity_keys=["。"], user_id="u")
        b = m.remember("a different second note", entity_keys=["。"], user_id="u")
        m.flush()
        assert m.get(a) is not None and m.ns.index.get_by_id(a).time.superseded_by is None
        assert m.ns.index.get_by_id(b).time.superseded_by is None
        c = m.remember("blue", entity_keys=["user.pref.color"], user_id="u")
        d = m.remember("green", entity_keys=["user.pref.color"], user_id="u")
        m.flush()
        assert m.ns.index.get_by_id(c).time.superseded_by == d, "a real key still supersedes"
    finally:
        m.close()


def test_the_entity_lane_matches_non_ascii_key_segments(tmp_path):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
    try:
        rid = m.remember("погода в Москве хорошая", entity_keys=["москва.погода"], user_id="u")
        m.flush()
        hits = m.ns.index.search_by_entity_tokens(["Москва"], F, limit=5)
        assert [h.record.id for h in hits] == [rid]
    finally:
        m.close()

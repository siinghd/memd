"""CJK text in the lexical lanes, the hash embedder and dedup.

FTS5's `ascii` tokenizer and tantivy's `simple` tokenizer both index an
unspaced run of CJK characters as ONE token, so "東京タワーに行きました"
was found only by that exact run, never by 東京タワー; the hash embedder
gave CJK text no feature at all (a zero vector); and dedup saw no token in
it. Now a CJK run is indexed and queried as its overlapping bigrams (a
one-character run as its unigram), the approach of Lucene's CJKAnalyzer, on
both lexical backends, and English tokenizes exactly as before.
"""
import os
import random
import sqlite3

import numpy as np
import pytest

from memd.core.schema import MemoryRecord, Scope, Source
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, NamespaceIndex, _fts_escape
from memd.index.tantivy_lexical import tantivy_available
from memd.metrics import METRICS
from memd.storage.engine import StorageEngine

TANTIVY = pytest.mark.skipif(not tantivy_available(), reason="memd[fast] (tantivy) is not installed")
BACKENDS = ["fts5", pytest.param("tantivy", marks=TANTIVY)]
F = IndexFilter(scope=Scope(user="u"))

ZH = "我昨天在北京大学图书馆看书"
ZH2 = "上海的天气今天很好"
JA = "東京タワーに行きました。とても楽しかったです。"
JA2 = "東京駅で友達に会いました"
JA3 = "京大の学生です"
KO = "저는 서울에서 일하고 있어요"
KO2 = "부산 바다가 정말 아름다워요"
MIX = "我在Google工作"
MIX2 = "Alice works at Google in Zurich"
PUNCT = "東京、大阪。"
ONE = "猫、犬、鳥"
EN = ["the weekly standup notes about deploys", "the staging cluster runs the new build",
      "lunch order for the team offsite"]
CORPUS = [ZH, ZH2, JA, JA2, JA3, KO, KO2, MIX, MIX2, PUNCT, ONE] + EN


def _counter(name: str, **labels) -> float:
    return sum(x["value"] for x in METRICS.snapshot()["counters"].get(name, [])
               if all(x["labels"].get(k) == v for k, v in labels.items()))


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
    """The bm25 lane's answer, from the backend under test (tantivy: not
    its FTS5 fallback)."""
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


# ------------------------------------------------------------ the bm25 lane

def test_a_chinese_word_inside_a_sentence_is_found(store):
    m, b = store
    assert _lane(m, b, "图书馆") == [ZH]
    assert ZH in _lane(m, b, "北京")
    assert _lane(m, b, "广州") == []


def test_japanese_kana_and_kanji(store):
    m, b = store
    got = _lane(m, b, "東京タワー")
    assert got[0] == JA, got            # shares 4 bigrams; JA2 and PUNCT share one
    assert JA2 in got and PUNCT in got
    assert JA3 not in got               # 京大 is not a bigram of 東京タワー
    assert _lane(m, b, "楽しかった") == [JA]


def test_korean_hangul(store):
    m, b = store
    assert _lane(m, b, "서울") == [KO]
    assert _lane(m, b, "일하고") == [KO]
    assert _lane(m, b, "아름다워요") == [KO2]


def test_mixed_cjk_and_latin(store):
    m, b = store
    assert set(_lane(m, b, "Google")) == {MIX, MIX2}
    assert _lane(m, b, "工作") == [MIX]
    assert _lane(m, b, "我在 Google 工作")[0] == MIX
    assert _lane(m, b, "Google工作")[0] == MIX


def test_a_two_character_query(store):
    m, b = store
    assert set(_lane(m, b, "東京")) == {JA, JA2, PUNCT}
    assert _lane(m, b, "大阪") == [PUNCT]


def test_a_one_character_query(store):
    """A one-character query matches a one-character run (Lucene's
    behaviour too): 猫 in "猫、犬、鳥", not a character inside a longer run."""
    m, b = store
    assert _lane(m, b, "犬") == [ONE]
    assert _lane(m, b, "猫") == [ONE]
    assert _lane(m, b, "駅") == []      # inside 東京駅で...: not a term


def test_full_width_punctuation_separates(store):
    m, b = store
    got = _lane(m, b, "東京、大阪")
    assert got[0] == PUNCT, got
    assert JA3 not in got, "the query made the bigram 京大 across the 、"
    for q in ("（東京）！", "東京。", "「大阪」", "大阪？"):
        assert PUNCT in _lane(m, b, q), q
    assert m.ns.index.search_bm25("、。！", F, limit=5) == []


@pytest.mark.parametrize("q", ['"東京" OR NEAR(タワー', '東京" AND "x', "東京*", "タワー:content",
                               "cjk:東京", "{content cjk}: 東京", "folded:東京", "{content folded}: 東京",
                               "東京^タワー", "- 東京", "NOT 東京", "東京)(*", '"東京', "東京\"\"タワー",
                               "東京 OR", "content:東京 AND", "＂東京＂ ＯＲ ｘ", "folded：東京"])
def test_query_syntax_mixed_with_cjk_is_only_text(store, q):
    m, b = store
    got = _lane(m, b, q)     # must not raise (no FTS5 syntax reaches MATCH)
    assert JA in got, (q, got)
    res = m.search(q, user_id="u")
    assert isinstance(res.packed_context, str)


def test_search_finds_cjk_end_to_end(store):
    m, b = store
    got = [i.content for i in m.search("東京タワー", user_id="u").items]
    assert JA in got and JA3 not in got, got
    assert KO in [i.content for i in m.search("서울", user_id="u").items]


def test_english_query_terms_are_unchanged():
    """The query side of English is exactly what it was (the old function,
    copied here, is the reference), except for a token with punctuation
    inside it, which is a phrase and also the joined word."""
    from memd.index.sqlite_index import _FTS_STOPWORDS

    def old(query: str) -> str:
        words, seen = [], set()
        for tok in query.replace('"', " ").split():
            tok = "".join(ch for ch in tok.lower() if ch.isalnum() or ch in "_-")
            if tok and tok not in _FTS_STOPWORDS and tok not in seen:
                seen.add(tok)
                words.append(tok)
        return " ".join(words)

    for q in ["What did I say about the staging cluster?", 'e-mail "quoted" foobar (dont)',
              "café naïve Москва über-cool snake_case", "NEAR a b) OR NOT c*", "  ", "x" * 300,
              "deploy “smart quotes” 314 #tag @user"]:
        assert _fts_escape(q) == old(q), q
    assert _fts_escape("foo.bar don't deploy—rollback 3.14 NEAR(a") == (
        "foo-bar foobar deploy-rollback deployrollback 3-14 near-a neara")


# ------------------------------------------------------------ backends agree

ZH_WORDS = ["北京", "上海", "图书馆", "天气", "朋友", "电影", "咖啡", "火车", "医生", "公司", "工作", "周末"]
JA_WORDS = ["東京", "タワー", "友達", "映画", "コーヒー", "電車", "病院", "会社", "週末", "ラーメン", "旅行"]
KO_WORDS = ["서울", "부산", "친구", "영화", "커피", "기차", "병원", "회사", "주말", "여행"]
LATIN = ["Google", "Zurich", "deploy", "kumquat"]


def _cjk_corpus(n=240, seed=5):
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        lang = i % 3
        if lang == 0:
            words = [rng.choice(ZH_WORDS) for _ in range(rng.randint(2, 6))]
            sep = "" if rng.random() < 0.7 else "，"
        elif lang == 1:
            words = [rng.choice(JA_WORDS) + rng.choice(["に", "で", "を", "と", ""]) for _ in range(rng.randint(2, 6))]
            sep = "" if rng.random() < 0.7 else "、"
        else:
            words = [rng.choice(KO_WORDS) + rng.choice(["에", "를", "와", ""]) for _ in range(rng.randint(2, 5))]
            sep = " "
        if rng.random() < 0.3:
            words.insert(rng.randrange(len(words) + 1), rng.choice(LATIN))
        docs.append(f"{sep.join(words)}。{i}")
    # decomposed kana (NFD: a kana and a combining voiced mark), full-width forms
    docs += ["\u304b\u3099\u3063\u3053\u3046\u3067\u52c9\u5f37", "東京（とうきょう）：映画！", "ｶﾀｶﾅの映画"]
    return docs


def _cjk_queries(seed=9, n=30):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        pool = rng.choice([ZH_WORDS, JA_WORDS, KO_WORDS])
        q = "".join(rng.sample(pool, rng.randint(1, 3)))
        if rng.random() < 0.3:
            q += " " + rng.choice(LATIN)
        out.append(q)
    return out + ["京", "駅", "タ", "Google工作", "東京、映画", "\u304b\u3099\u3063\u3053\u3046", "勉強",
                  "ｶﾀｶﾅ", "とうきょう"]


@TANTIVY
def test_tantivy_and_fts5_return_the_same_cjk_results(tmp_path):
    m = _mem(tmp_path / "d", "tantivy")
    try:
        m.add_events([{"content": d, "user_id": "u"} for d in _cjk_corpus()])
        _settle(m, "tantivy")
        idx = m.ns.index
        overlaps = []
        for q in _cjk_queries():
            expr = " OR ".join(f'"{w}"' for w in _fts_escape(q).split())
            want = [h.record.content for h in idx._fts5_bm25(expr, F, 500)] if expr else []
            got = _lane(m, "tantivy", q, limit=500)
            assert set(got) == set(want), (q, set(got) ^ set(want))
            if want:
                overlaps.append(len(set(got[:10]) & set(want[:10])) / len(want[:10]))
        assert sum(overlaps) / len(overlaps) >= 0.8
        assert any(len(set(_lane(m, "tantivy", q, limit=500))) > 5 for q in _cjk_queries())
    finally:
        m.close()


@TANTIVY
def test_a_tantivy_index_built_before_cjk_segmentation_is_rebuilt(tmp_path):
    """The index of the previous version holds a CJK run as one token: it
    is rebuilt, not reused (its version is older)."""
    import json

    import memd.index.tantivy_lexical as tl

    root = tmp_path / "d"
    m = _mem(root, "tantivy")
    m.add_events([{"content": c, "user_id": "u"} for c in CORPUS])
    _settle(m, "tantivy")
    m.close()
    tdirs = [os.path.join(dp, d) for dp, ds, _ in os.walk(str(root)) for d in ds if d.endswith(".tantivy")]
    assert len(tdirs) == 1
    state_path = os.path.join(tdirs[0], tl.STATE_FILE)
    with open(state_path) as fh:
        st = json.load(fh)
    st["version"] = 2   # the version before CJK segmentation
    with open(state_path, "w") as fh:
        json.dump(st, fh)
    m = _mem(root, "tantivy")
    try:
        assert m.ns.index.lexical.rebuilds == 1
        _settle(m, "tantivy")
        assert _lane(m, "tantivy", "東京タワー")[0] == JA
    finally:
        m.close()


# ------------------------------------------------------------ physical purge

def _files_with(root, needle: bytes) -> list[str]:
    out = []
    for dirpath, _dirs, files in os.walk(str(root)):
        for fn in files:
            path = os.path.join(dirpath, fn)
            try:
                with open(path, "rb") as f:
                    if needle in f.read():
                        out.append(os.path.relpath(path, str(root)))
            except OSError:
                pass
    return sorted(out)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_hard_delete_purges_the_cjk_terms_from_the_index_file(tmp_path, backend):
    """The bigrams are a derived copy of the text: after a hard delete and
    the purge compaction they must be gone from every lane and from the
    bytes of the index files, the same as the content."""
    e = StorageEngine(str(tmp_path / "s"), lexical={"backend": "tantivy"} if backend == "tantivy" else None)
    try:
        ns = e.namespace("n")
        idx = ns.index

        def rec(content):
            return MemoryRecord.create(namespace="n", kind="raw_event", content=content,
                                       scope=Scope(user="u"))

        secret = "秘密の合言葉は鱻龘麤靐です"
        victim = rec(secret)
        ns.append([rec(c) for c in CORPUS] + [rec(f"keeper note {i}") for i in range(300)] + [victim])
        ns.compact(force=True)
        if backend == "tantivy":
            assert idx.lexical.drain(30) and idx.lexical.ready()
        # the bigrams, the content, and the derived column's text (only there
        # are two bigrams side by side, with a space)
        needles = ["鱻龘", "龘麤", "麤靐", secret, "鱻龘 龘麤"]
        assert [h.record.id for h in idx.search_bm25("龘麤", F, limit=5)] == [victim.id]
        for n in needles:
            assert _files_with(e.cache_dir, n.encode()), f"positive control: {n} is in the index"
        ns.append_op({"op": "hard_delete", "id": victim.id, "deadline": 0})
        ns.compact()
        assert int(idx.get_meta("scrubbed_seq") or 0) == ns.manifest.scrub_seq > 0
        idx = ns.index
        if backend == "tantivy":
            assert idx.lexical.drain(30) and idx.lexical.ready()
        for q in ["鱻龘", "龘麤", "麤靐", "鱻龘麤靐"]:
            assert idx.search_bm25(q, F, limit=5) == [], q
        with idx._read() as c:
            for bigram in needles[:3]:
                assert c.execute("SELECT count(*) FROM fts WHERE fts MATCH ?", (f'"{bigram}"',)).fetchone()[0] == 0
        for n in needles:
            assert _files_with(e.cache_dir, n.encode()) == [], f"{n} left in the index files"
        assert idx.search_bm25("東京タワー", F, limit=5)[0].record.content == JA
    finally:
        e.close()


# ------------------------------------------------------------ migration

_V2_FTS = """
DROP TRIGGER IF EXISTS records_ai;
DROP TRIGGER IF EXISTS records_ad;
DROP TRIGGER IF EXISTS records_au;
DROP TABLE IF EXISTS fts;
CREATE VIRTUAL TABLE fts USING fts5(
  content, content='records', content_rowid='rowid',
  tokenize='porter ascii'
);
CREATE TRIGGER records_ai AFTER INSERT ON records BEGIN
  INSERT INTO fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER records_ad AFTER DELETE ON records BEGIN
  INSERT INTO fts(fts, rowid, content) VALUES('delete', old.rowid, old.content);
END;
CREATE TRIGGER records_au AFTER UPDATE ON records BEGIN
  INSERT INTO fts(fts, rowid, content) VALUES('delete', old.rowid, old.content);
  INSERT INTO fts(rowid, content) VALUES (new.rowid, new.content);
END;
INSERT INTO fts(rowid, content) SELECT rowid, content FROM records;
"""
EN_QUERIES = ["staging cluster", "deploy notes standup", "team lunch", "build", "zanzibar"]


def _as_v2_store(path: str) -> None:
    """Rewrite an index file to the schema of the previous release (v2):
    a one-column fts and no derived (folded) column."""
    con = sqlite3.connect(path)
    try:
        con.executescript(_V2_FTS)
        cols = [r[1] for r in con.execute("PRAGMA table_info(records)")]
        for col in cols[cols.index("deleted") + 1:]:
            con.execute(f"ALTER TABLE records DROP COLUMN {col}")
        con.execute("UPDATE meta SET v='2' WHERE k='schema_version'")
        con.commit()
    finally:
        con.close()


def _raw_bm25(path: str, query: str) -> list[tuple[str, float]]:
    con = sqlite3.connect(path)
    try:
        expr = " OR ".join(f'"{w}"' for w in _fts_escape(query).split())
        return [(r[0], round(r[1], 9)) for r in con.execute(
            "SELECT r.id, bm25(fts) AS rank FROM fts JOIN records r ON r.rowid = fts.rowid "
            "WHERE fts MATCH ? ORDER BY rank, r.id", (expr,))]
    finally:
        con.close()


def _build(root, contents) -> str:
    m = _mem(root, "fts5")
    try:
        m.add_events([{"content": c, "user_id": "u"} for c in contents])
        m.flush()
        return m.ns.index.path
    finally:
        m.close()


def test_a_v2_store_migrates_and_finds_cjk(tmp_path):
    path = _build(tmp_path / "d", CORPUS + [f"note {i} about the staging cluster build" for i in range(40)])
    _as_v2_store(path)
    en_before = {q: {i for i, _ in _raw_bm25(path, q)} for q in EN_QUERIES}
    assert any(en_before.values())
    idx = NamespaceIndex(path)
    try:
        from memd.index.sqlite_index import SCHEMA_VERSION

        assert int(idx.get_meta("schema_version")) == SCHEMA_VERSION >= 3
        assert [h.record.content for h in idx.search_bm25("東京タワー", F, limit=5)][0] == JA
        assert [h.record.content for h in idx.search_bm25("工作", F, limit=5)] == [MIX]
        assert [h.record.content for h in idx.search_bm25("서울", F, limit=5)] == [KO]
        for q in EN_QUERIES:
            got = {h.record.id for h in idx.search_bm25(q, F, limit=500)}
            assert got == en_before[q], q
        # the derived column is filled only where there is CJK
        with idx._read() as c:
            n_cjk = c.execute("SELECT count(*) FROM records WHERE folded IS NOT NULL").fetchone()[0]
            n_en = c.execute("SELECT count(*) FROM records WHERE content IN (?, ?, ?) AND folded IS NULL",
                             tuple(EN)).fetchone()[0]
        assert n_en == len(EN)
        assert 0 < n_cjk < len(CORPUS)
    finally:
        idx.close()
    # a reopen does not migrate again, and new writes keep the column
    idx = NamespaceIndex(path)
    try:
        idx.upsert(MemoryRecord.create(namespace="n", kind="raw_event", content="大阪城に行った",
                                       scope=Scope(user="u")))
        idx.flush()
        assert [h.record.content for h in idx.search_bm25("大阪城", F, limit=5)][0] == "大阪城に行った"
    finally:
        idx.close()


def test_a_v2_english_store_ranks_exactly_as_before(tmp_path):
    """An English-only store pays nothing: after the migration every score
    is the one the v2 schema gave."""
    rng = random.Random(3)
    words = "staging cluster deploy notes standup team lunch build zanzibar rollout canary".split()
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 12))) + f" {i}" for i in range(200)]
    path = _build(tmp_path / "d", docs)
    _as_v2_store(path)
    before = {q: _raw_bm25(path, q) for q in EN_QUERIES}
    size_before = os.path.getsize(path)
    idx = NamespaceIndex(path)
    try:
        with idx._read() as c:
            assert c.execute("SELECT count(*) FROM records WHERE folded IS NOT NULL").fetchone()[0] == 0
    finally:
        idx.close()
    for q in EN_QUERIES:
        assert _raw_bm25(path, q) == before[q], q
    assert os.path.getsize(path) <= size_before * 1.05


# ------------------------------------------------------------ hash embedder

def _cos(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) or 1.0))


def test_the_hash_embedder_gives_cjk_text_a_vector():
    from memd.pipeline.embedder import HashEmbedder

    e = HashEmbedder()
    assert e.name == "hash-ngram-384-v3"
    for t in (ZH, JA, KO):
        assert np.linalg.norm(e.embed_one(t)) > 0.99, t
    related = [("東京タワーに行きました", "昨日東京タワーに行った"),
               ("我在北京大学图书馆看书", "北京大学的图书馆很大"),
               ("서울에서 일하고 있어요", "서울에서 일해요")]
    unrelated = [("東京タワーに行きました", "我在北京大学图书馆看书"),
                 ("東京タワーに行きました", "부산 바다가 정말 아름다워요"),
                 ("我在北京大学图书馆看书", "上海的天气今天很好")]
    for a, b in related:
        assert _cos(e.embed_one(a), e.embed_one(b)) >= e.strong_match_cosine, (a, b)
    for a, b in unrelated:
        assert _cos(e.embed_one(a), e.embed_one(b)) < 0.2, (a, b)


def test_the_hash_embedder_features_of_english_are_unchanged():
    import re

    from memd.pipeline.embedder import _STOPWORDS, HashEmbedder

    def old(text):
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    e = HashEmbedder()
    for t in EN + [MIX2, "snake_case kebab-case 3.14 don't"]:
        assert e._feats(t) == old(t), t
    # text that is not all ASCII gives words of every script
    assert e._feats("Café naïve")[:2] == ["café", "naïve"]


# ------------------------------------------------------------ dedup

def test_near_duplicate_reads_cjk():
    from memd.pipeline.consolidation import near_duplicate

    assert near_duplicate("用户住在北京", "用户住在北京。")
    assert not near_duplicate("我在Google工作", "我在Google实习"), "only the Latin word was compared"
    assert not near_duplicate("用户住在北京", "用户住在上海")
    assert near_duplicate("the user lives in Zurich", "the user lives in Zurich.")


def test_distinct_cjk_writes_are_not_one_repeated_bucket():
    """The repeated-content check keyed CJK text by its Latin tokens only:
    every CJK write of a low-trust source fell in the same (empty) bucket,
    and the sixth distinct one was quarantined as a repeat."""
    from memd.pipeline.consolidation import QuarantinePolicy

    q = QuarantinePolicy(dup_max_repeats=5)
    texts = ["北京的天气很好", "上海有很多人", "東京タワーに行きました", "大阪城は大きい",
             "서울에서 일하고 있어요", "부산 바다가 아름다워요", "我喜欢喝咖啡", "電車で会社に行く"]
    recs = [MemoryRecord.create(namespace="n", kind="raw_event", content=t, source=Source.WEB,
                                actor_id="crawler") for t in texts]
    verdicts = q.check(recs)
    assert not any(v.quarantined for v in verdicts.values()), \
        [t for t, r in zip(texts, recs) if verdicts[r.id].quarantined]
    same = [MemoryRecord.create(namespace="n", kind="raw_event", content="北京的天气很好", source=Source.WEB,
                                actor_id="crawler") for _ in range(6)]
    assert any(v.quarantined for v in q.check(same).values()), "a real repeat is still caught"


def test_a_long_cjk_turn_is_excerpted_around_the_query():
    from memd.query.packing import _excerpt

    text = "あ" * 5000 + "東京タワーに行きました" + "い" * 5000
    out = _excerpt(text, 4000, focus="東京タワー")
    assert "東京タワー" in out

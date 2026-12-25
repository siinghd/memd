"""Combining marks and inner punctuation in the text pipeline.

  - A vowel sign or a virama is part of its word. The word class was `\\w`,
    which excludes combining marks, so "दिल्ली" was the terms द and ल: a
    one-word forget() deleted every record that shared a consonant, two
    different words were near-duplicates, and two entity keys were one.
  - fold() was quadratic on a long run of combining marks (NFKC reorders
    the run), and one write held the GIL for seconds.
  - A query token with inner punctuation (an email, a path, a version) was
    joined into one term ("janedoeexamplecom") that no index holds.
"""
import json
import os
import random
import sqlite3
import sys
import time
import unicodedata

import pytest

from memd.core import textnorm
from memd.core.schema import Scope
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, _fts_escape
from memd.index.tantivy_lexical import tantivy_available
from memd.pipeline.consolidation import near_duplicate
from memd.pipeline.extractor import normalize_entity_key, slug

TANTIVY = pytest.mark.skipif(not tantivy_available(), reason="memd[fast] (tantivy) is not installed")
BACKENDS = ["fts5", pytest.param("tantivy", marks=TANTIVY)]
F = IndexFilter(scope=Scope(user="u"))

HI_DELHI = "मेरा भाई दिल्ली में रहता है"
HI_BANK = "बैंक का पासवर्ड बदल दिया"
HI_DOCTOR = "डॉक्टर ने कल नई दवा लिखी"
HI_TEA = "मुझे चाय पसंद है"
SI = "ශ්‍රී ලංකාව ලස්සනයි"          # with a zero width joiner in the first word
AR = "مُحَمَّد يعمل في البنك"
TH = "ผมชอบกินเสื้อ"
HE = "שָׁלוֹם לכולם"
MARKED = [HI_DELHI, HI_BANK, HI_DOCTOR, HI_TEA, SI, AR, TH, HE]


def _mem(root, backend: str = "fts5", **cfg) -> Memory:
    base = {"embedder": "hash", "reranker": "none", "lexical_backend": backend,
            "rate_max_writes": 10 ** 9, "dup_max_repeats": 10 ** 9}
    base.update(cfg)
    return Memory(str(root), encrypt=False, config=base)


def _settle(m: Memory, backend: str) -> None:
    m.flush()
    if backend == "tantivy":
        lex = m.ns.index.lexical
        assert lex is not None and lex.drain(30) and lex.ready()


def _found(m: Memory, q: str) -> list[str]:
    return sorted(h.record.content for h in m.ns.index.search_bm25(q, F, limit=100))


def _fts5(m: Memory, q: str) -> list[str]:
    terms = _fts_escape(q).split()
    if not terms:
        return []
    return sorted(h.record.content
                  for h in m.ns.index._fts5_bm25(" OR ".join(f'"{t}"' for t in terms), F, 100))


def _store(tmp_path, backend: str, docs: list[str]) -> Memory:
    m = _mem(tmp_path / "d", backend)
    m.add_events([{"content": c, "user_id": "u"} for c in docs])
    _settle(m, backend)
    return m


# ------------------------------------------------------------ marks: search and delete

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_word_with_vowel_signs_is_one_term(tmp_path, backend):
    m = _store(tmp_path, backend, MARKED + ["plain english note"])
    try:
        for q, want in (("दिल्ली", [HI_DELHI]), ("पासवर्ड", [HI_BANK]), ("डॉक्टर", [HI_DOCTOR]),
                        ("ශ්‍රී", [SI]), ("ශ්රී", [SI]), ("مُحَمَّد", [AR]), ("שָׁלוֹם", [HE]), (TH, [TH]),
                        ("द", []), ("ल", []), ("म", [])):
            assert _found(m, q) == want, q
            assert _fts5(m, q) == want, q
        ids = m.find_ids("दिल्ली", user_id="u")
        assert [m.get(i)['content'] for i in ids] == [HI_DELHI]
        assert len(m.forget("दिल्ली", user_id="u")) == 1
        m.flush()
        left = {r.content for r in m.ns.index.all_records() if not r.deleted}
        assert left == set(MARKED + ["plain english note"]) - {HI_DELHI}
    finally:
        m.close()


def test_the_words_of_marked_text():
    assert textnorm.words(textnorm.fold(HI_DELHI)) == HI_DELHI.split()
    assert textnorm.words("a\u0301") == ["a\u0301"]
    # a mark with no letter, an emoji's variation selector and a voiced
    # sound mark next to kana are not words
    assert textnorm.words("\u0301 \ufe0f") == []
    assert textnorm.split("\u0301 - x") == ["x"]
    assert textnorm.split(textnorm.fold("あ\u3099い")) == ["あ", "い"]


# ------------------------------------------------------------ marks: dedup, keys

@pytest.mark.parametrize("a,b", [
    ("मेरी बहन का नाम मीना है", "मेरी बहन का नाम मोनी है"),
    ("ผมชอบกินเสือ", "ผมชอบกินเสื้อ"),
    ("मुझे दिन पसंद है", "मुझे दान पसंद है"),
])
def test_an_update_that_changes_only_marks_supersedes(tmp_path, a, b):
    assert not near_duplicate(a, b)
    assert near_duplicate(a, a)
    m = _mem(tmp_path / "d")
    try:
        old = m.remember(a, entity_keys=["user.x"], user_id="u")
        new = m.remember(b, entity_keys=["user.x"], user_id="u")
        m.flush()
        assert m.ns.index.get_by_id(old).time.superseded_by == new
        assert m.ns.index.get_by_id(new).time.superseded_by is None
    finally:
        m.close()


PAIRS = [("दिन", "दान"), ("দাদা", "দিদি"), ("เสือ", "เสื้อ")]


@pytest.mark.parametrize("a,b", PAIRS)
def test_entity_keys_keep_vowel_signs(tmp_path, a, b):
    assert normalize_entity_key(f"user.{a}") == f"user.{a}" != normalize_entity_key(f"user.{b}")
    assert slug(a) == a != slug(b)
    m = _mem(tmp_path / "d")
    try:
        for i, w in enumerate((a, b)):
            m.add(f"I prefer {w}.", session_id=f"s{i}", user_id="u")
            m.close_session(f"s{i}")
        m.ns.index.flush()
        facts = [r for r in m.ns.index.all_records() if r.kind == "fact"]
        assert len(facts) == 2 and all(f.time.superseded_by is None for f in facts), facts
        # the entity lane folds a query token to the same segment
        key = f"x.{a}{a}"
        rid = m.remember("something else", entity_keys=[key], user_id="u")
        m.flush()
        assert [h.record.id for h in m.ns.index.search_by_entity_tokens([a + a], F, limit=5)] == [rid]
    finally:
        m.close()


def test_a_key_is_not_cut_between_a_letter_and_its_marks():
    assert slug("ab" + "दि", 3) == "ab"
    assert slug("ab" + "दि", 4) == "abदि"
    assert normalize_entity_key("k" * 119 + "दि") == "k" * 119
    assert slug("x" * 50) == "x" * 40 and normalize_entity_key("k" * 130) == "k" * 120


# ------------------------------------------------------------ fold(): linear and stable

ATTACKS = {
    "two classes": "a" + "\u0301\u0323" * 100_000,
    "no base letter": "\u0301\u0323" * 100_000,
    # combining class 0, but they decompose to marks
    "tibetan vowels": "\u0f40" + "\u0f73\u0f71\u0f74" * 60_000,
    "halfwidth voiced marks": "か" + "\uff9e\u0323" * 100_000,
    "two-mark characters": "a" + "\u0344\u0323" * 100_000,
    "joiners between": "a" + "\u0301\u200d\u0323\u034f" * 50_000,
}


@pytest.mark.parametrize("name", ATTACKS)
def test_fold_is_linear_on_combining_marks(name):
    x = ATTACKS[name]
    t0 = time.process_time()
    y = textnorm.fold(x)
    assert time.process_time() - t0 < 1.0
    assert textnorm.fold(y) == y


def test_fold_is_stable_and_normal_text_is_not_cut():
    rng = random.Random(7)
    marks = "\u0301\u0323\u0344\u0345\u0f73\u0f81\uff9e\u094d\u0fb2\u05b0\u200d"
    starters = "aéệ\u0958か\u1fb3İ字"
    for _ in range(3000):
        x = "".join(rng.choice(starters if rng.random() < 0.06 else marks) for _ in range(rng.randint(1, 90)))
        y = textnorm.fold(x)
        assert textnorm.fold(y) == y, ascii(x)
    for t in MARKED + ["Việt Nam", "שָׁלוֹם", "Z\u0335\u0321\u0322\u0327\u0328\u0301\u0300\u0302" * 5]:
        want = unicodedata.normalize("NFKC", unicodedata.normalize(
            "NFKC", t.replace("\u200d", "")).casefold())
        assert textnorm.fold(t) == want


def test_every_character_that_folds_to_marks_only_is_counted():
    """The cap sees a run through one regex: a character that decomposes to
    marks only and is not in it would pass uncounted."""
    for c in map(chr, range(0x80, sys.maxunicode + 1)):
        d = unicodedata.normalize("NFKD", c)
        if all(unicodedata.combining(x) for x in d):
            assert textnorm._MARK_RUN.fullmatch(c * 40), ascii(c)
            assert len(d) <= 3, ascii(c)


def test_a_write_with_a_huge_mark_run_does_not_stall(tmp_path):
    m = _mem(tmp_path / "d")
    try:
        content = "a" + "\u0301\u0323" * 60_000
        t0 = time.process_time()
        rid = m.add(content, user_id="u")
        m.flush()
        assert time.process_time() - t0 < 3.0
        rid = rid if isinstance(rid, str) else rid[0]
        assert m.get(rid)['content'] == content, "the stored text does not change"
    finally:
        m.close()


# ------------------------------------------------------------ inner punctuation

PUNCT = [
    ("Contact the vendor at billing@acme-corp.com for invoices.", "billing@acme-corp.com"),
    ("The retry logic lives in src/auth/token.py near the top.", "src/auth/token.py"),
    ("The retry logic lives in src/auth/token.py near the top.", "where is token.py"),
    ("We pinned Node.js to version 20.11.1 in the image.", "Node.js"),
    ("We pinned Node.js to version 20.11.1 in the image.", "20.11.1"),
    ("The staging box is 10.42.7.19 behind the VPN.", "10.42.7.19"),
    ("Ticket: https://jira.example.com/browse/OPS-4412 is the outage.",
     "https://jira.example.com/browse/OPS-4412"),
    ("The planner calls numpy.linalg.norm twice.", "numpy.linalg.norm"),
    ("I can't eat peanuts.", "can't"),
    ("I can't eat peanuts.", "can’t"),
    ("The CI/CD pipeline is flaky", "CI/CD"),
    ("Config key max_retry_count is 5", "max_retry_count"),
    ("budget: $50,000 for Q3", "$50,000"),
    ("Alice's sister visits", "Alice's"),
    ("Alice's sister visits", "Alice’s"),
    ("Alice likes tea", "Alice's"),
    ("write to jane@café.com today", "jane@café.com"),
    # words that FTS5 finds only in the folded column, beside ones it holds
    # in the content column
    ("write to Иван.Петров@пример.рф today", "иван.петров@пример.рф"),
    ("write to Иван.Петров@пример.рф today", "Иван.Петров@пример.рф"),
    ("see https://example.com/Straße/index.html", "example.com/strasse/index.html"),
    ("COVID.19疫情很严重", "covid.19"),
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_token_with_inner_punctuation_is_found(tmp_path, backend):
    m = _store(tmp_path, backend, sorted({t for t, _ in PUNCT}) + ["Unrelated lunch note about soup."])
    try:
        for text, q in PUNCT:
            got = _found(m, q)
            assert text in got, q
            assert got == _fts5(m, q), q
            assert "Unrelated lunch note about soup." not in got
            assert text in [i.content for i in m.search(q, user_id="u", packing="flat").items], q
    finally:
        m.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_forget_by_email_deletes_that_address_only(tmp_path, backend):
    long = ("Onboarding summary. " + "The customer asked for a follow up on the migration plan. " * 5
            + "Reach her at jane.doe@example.com for the contract.")
    others = ["Reach him at john.roe@example.com for the contract.",
              "Yesterday jane saw a doe near the river, a good example of the wildlife that lives there",
              "The registrar said that example com is a domain which nobody may buy or sell", "Иван любит чай, а Петров пьёт кофе",
              # short ones, which the hash embedder's vectors put near the query
              "john.roe@example.com", "email john.roe@example.com", "doe.jane@example.com"]
    m = _store(tmp_path, backend, [long] + others)
    try:
        assert [m.get(i)['content'] for i in m.find_ids("jane.doe@example.com", user_id="u")] == [long]
        assert m.find_ids("Иван.Петров", user_id="u") == [], "the words are not adjacent"
        assert len(m.forget("jane.doe@example.com", user_id="u")) == 1
        m.flush()
        assert {r.content for r in m.ns.index.all_records() if not r.deleted} == set(others)
    finally:
        m.close()


# written without the punctuation: (record, query)
JOINED = [
    ("She has a PhD in biology", "Ph.D."),
    ("She has a PhD in biology", "who has a Ph.D.?"),
    ("She has a PhD in biology", "a Ph.D.'s salary"),
    ("He moved to the USA in 2019", "U.S.A."),
    ("The invoice total was 50000 dollars", "$50,000"),
    ("The refund was 1234.56 dollars", "$1,234.56"),
    ("JP Morgan holds the account", "J.P. Chase"),
    ("The AI team ships weekly", "the A.I. group"),
    ("We use NodeJS on the server", "Node.JS"),
    ("I dont like olives", "don't"),
    ("I dont like olives", "don’t"),
    ("The 1990s were good", "1990's"),
    ("standup is at 930", "9:30"),
    ("Она живёт в США", "С.Ш.А."),
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_punctuated_token_finds_the_joined_spelling(tmp_path, backend):
    m = _store(tmp_path, backend, sorted({t for t, _ in JOINED}) + ["unrelated soup lunch"])
    try:
        for text, q in JOINED:
            assert _found(m, q) == _fts5(m, q) == [text], q
            assert text in [i.content for i in m.search(q, user_id="u", packing="flat").items], q
    finally:
        m.close()


SIMILAR = ["server 10.42.7.20", "box 10.7.42.19", "https://example.com/a/b", "src/auth/session.py",
           "john.roe@example.com", "room 123", "release 20111", "I was ill", "all is well"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_short_similar_record_is_no_match_for_a_delete(tmp_path, backend):
    hits = ["The staging box is 10.42.7.19", "edit src/auth/token.py"]
    m = _store(tmp_path, backend, SIMILAR + hits)
    try:
        for q, want in (("10.42.7.19", hits[:1]), ("src/auth/token.py", hits[1:]),
                        ("https://example.com/x/y", []), ("alice.smith@example.com", []),
                        # another number, another word
                        ("1.2.3", []), ("20.11.1", []), ("I'll", []), ("we'll", [])):
            assert [m.get(i)["content"] for i in m.find_ids(q, user_id="u")] == want, q
    finally:
        m.close()


def test_a_hash_collision_is_no_match_for_a_delete(tmp_path):
    """An unspaced Thai sentence is one hash feature: a word that hashes to
    the same dimension has cosine 1.0 with it."""
    docs = ["".join((a, b, c, d)) for a in "แม่ พ่อ พี่ น้อง ครู หมอ เพื่อน ลุง".split()
            for b in "ซื้อ ขาย เห็น ทำ ล้าง เก็บ".split()
            for c in "ข้าว ปลา เสื้อ รถ หนังสือ ดอกไม้ โต๊ะ แก้ว".split() for d in ("ที่บ้าน", "ในเมือง")]
    m = _store(tmp_path, "fts5", docs + ["कल बारिश होगी", "डॉक्टर ने दवा लिखी", "रोज योग करो"])
    try:
        for q in ("สุนัข ฝนตก เชียงใหม่ รหัสผ่าน ธนาคาร ฟุตบอล กาแฟ วันเกิด เครื่องบิน ภูเขา दिल्ली".split()):
            assert m.find_ids(q, user_id="u") == [], q
        assert [m.get(i)["content"] for i in m.find_ids(docs[7], user_id="u")] == [docs[7]]
    finally:
        m.close()


def test_a_query_of_stopwords_still_finds_its_own_text(tmp_path):
    """No bm25 term is left of it, so the vector is the only evidence."""
    m = _store(tmp_path, "fts5", ["Do it now!", "Now and then we sing", "unrelated soup lunch"])
    try:
        assert _found(m, "do it now") == []
        assert [m.get(i)["content"] for i in m.find_ids("do it now", user_id="u")] == ["Do it now!"]
    finally:
        m.close()


def test_the_terms_of_punctuated_tokens():
    e = _fts_escape
    # the phrase, and the parts written as one word
    assert e("(jane.doe@example.com),") == "jane-doe-example-com janedoeexamplecom"
    assert e("Ann's dogs' bowl") == "ann anns dogs bowl"
    assert e("snake_case e-mail --force #tag @user") == "snake_case e-mail --force tag user"
    # a contraction or a list of stopwords is no evidence beside real terms
    assert e("things I don't like and/or want") == "things like want"
    assert e("that's he's it's ready") == "ready"
    assert e("don't do this") == ""
    assert e("don't") == "don-t dont"
    assert e("we'll") == "we-ll", "well is another word"
    # punctuation between two digits is part of the number, except in 50,000 and 9:30
    assert e("20.11.1 10.42.7.19 12/25") == "20-11-1 10-42-7-19 12-25"
    assert e("$50,000 1,234.56 9:30 1,23") == "50-000 50000 1-234-56 1234-56 9-30 930 1-23"
    assert e("Москва/Сити") == "москва-сити москвасити"
    # full-width sentence punctuation separates; a full-width email is one phrase
    assert e("ｃｏｎｔｅｎｔ：Ｇｏｏｇｌｅ") == "content google"
    assert e("ｊａｎｅ＠ｅｘａｍｐｌｅ．ｃｏｍ") == "jane-example-com janeexamplecom"
    # a long token has no joined spelling
    assert e("a.b." * 40).count(" ") == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_huge_punctuated_token_is_fast(tmp_path, backend):
    """10,000 characters is the largest query that REST accepts."""
    m = _store(tmp_path, backend, [" ".join("ab"[(i + j) % 2] for j in range(400)) for i in range(300)])
    try:
        for q in ("a." * 5000, "a.b." * 2500, "я." * 5000):
            t0 = time.process_time()
            m.ns.index.search_bm25(q, F, limit=20)
            assert time.process_time() - t0 < 2.0, q[:8]
    finally:
        m.close()


# ------------------------------------------------------------ the index of an unreleased v3 build

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_v3_store_migrates(tmp_path, backend):
    root = tmp_path / "d"
    docs = [HI_DELHI, HI_BANK, "write to Иван.Петров@пример.рф", "plain ascii"]
    m = _store(tmp_path, backend, docs)
    path = m.ns.index.path
    m.close()
    con = sqlite3.connect(path)
    try:  # what v3 held: words cut at each mark, no word of a joined token
        con.execute("UPDATE records SET folded='द ल' WHERE content=?", (HI_DELHI,))
        con.execute("UPDATE records SET folded='иван петров' WHERE content=?", (docs[2],))
        con.execute("UPDATE meta SET v='3' WHERE k='schema_version'")
        con.commit()
    finally:
        con.close()
    for dp, _, fs in os.walk(str(root)):
        for f in fs:
            if f == "memd-lexical.json":
                p = os.path.join(dp, f)
                st = json.load(open(p))
                assert st["version"] > 3
    m = _mem(root, backend)
    try:
        _settle(m, backend)
        assert _found(m, "ल") == []
        assert _found(m, "दिल्ली") == [HI_DELHI]
        assert _found(m, "иван.петров@пример.рф") == [docs[2]]
        with m.ns.index._read() as c:
            assert c.execute("SELECT folded FROM records WHERE content=?", (HI_DELHI,)).fetchone()[0] is None
    finally:
        m.close()

"""Keyless facts, words of every script, and explicit entity keys.

  - The extraction path files a fact with no entity key under the generic
    key fact.general, and consolidation treated it as a real cluster: each
    new keyless fact superseded the newest older one in the user's scope,
    however unrelated ("the user drinks tea" hid "the user owns a red
    bicycle").
  - The hash embedder and the dedup checks read only [a-z0-9]+ words:
    Cyrillic, Greek, Arabic, Hebrew or Devanagari text got a zero vector,
    no near-duplicate was ever found in it, and every low-trust write in
    such a script fell in one (empty) repeated-content bucket.
  - remember() only lowercased its entity keys, while extracted keys are
    folded (NFKC, casefold): the same key in two forms made two clusters.
"""
import json
import re

import numpy as np
import pytest

from memd.core.schema import MemoryRecord, Scope, Source
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter
from tests.test_llm_extractor import FakeProvider, _chat

F = IndexFilter(scope=Scope(user="u1"))
SCRIPTS = {
    "cyrillic": "Пользователь живёт в Москве и работает инженером",
    "greek": "Ο χρήστης μένει στην Αθήνα",
    "arabic": "يعيش المستخدم في القاهرة",
    "hebrew": "המשתמש גר בירושלים",
    "devanagari": "उपयोगकर्ता दिल्ली में रहता है",
}


def _facts(m: Memory) -> dict:
    m.ns.index.flush()
    return {r.content: r for r in m.ns.index.all_records() if r.kind == "fact"}


@pytest.fixture()
def llm(monkeypatch, tmp_path):
    provider = FakeProvider()
    monkeypatch.setenv("MEMD_EXTRACTION_API_KEY", "sk-test")
    monkeypatch.setenv("MEMD_EXTRACTION_BASE_URL", provider.base_url)
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
    try:
        yield m, provider
    finally:
        m.close()
        provider.close()


def _session(m: Memory, provider: FakeProvider, sid: str, facts: list[dict]) -> None:
    provider.reply = lambda body: _chat(json.dumps(facts))
    m.add(f"turn of {sid}", session_id=sid, user_id="u1")
    m.close_session(sid)


# ------------------------------------------------------------ keyless facts

def test_unrelated_keyless_facts_never_supersede_each_other(llm):
    m, provider = llm
    _session(m, provider, "s1", [{"content": "the user drinks green tea", "entity_keys": []}])
    _session(m, provider, "s2", [{"content": "the user owns a red bicycle", "entity_keys": []}])
    _session(m, provider, "s3", [{"content": "the user plays the cello", "entity_keys": ["fact.general"]}])
    facts = _facts(m)
    names = ["the user drinks green tea", "the user owns a red bicycle", "the user plays the cello"]
    assert all(facts[n].entity_keys == ["fact.general"] for n in names)
    assert {n: facts[n].time.superseded_by for n in names} == {n: None for n in names}
    # they stay searchable and deletable as normal
    got = {i.content for i in m.search("tea bicycle cello", user_id="u1").items}
    assert set(names) <= got
    assert m.delete(facts["the user owns a red bicycle"].id)
    assert "the user owns a red bicycle" not in {i.content for i in m.search("bicycle", user_id="u1").items}


def test_a_repeated_keyless_fact_is_still_a_duplicate(llm):
    m, provider = llm
    _session(m, provider, "s1", [{"content": "the user drinks green tea", "entity_keys": []}])
    _session(m, provider, "s2", [{"content": "the user drinks green tea", "entity_keys": []}])
    assert sum(1 for f in _facts(m).values() if f.content == "the user drinks green tea") == 1


def test_keyed_facts_still_supersede(llm):
    m, provider = llm
    _session(m, provider, "s1", [{"content": "the user lives in Paris", "entity_keys": ["user.city"]},
                                 {"content": "the user drinks green tea", "entity_keys": []}])
    _session(m, provider, "s2", [{"content": "the user lives in Rome", "entity_keys": ["user.city"]}])
    facts = _facts(m)
    assert facts["the user lives in Paris"].time.superseded_by == facts["the user lives in Rome"].id
    assert facts["the user drinks green tea"].time.superseded_by is None


def test_consolidation_gives_the_generic_key_no_cluster():
    from memd.pipeline.consolidation import consolidate_facts
    from memd.pipeline.extractor import ExtractedFact

    def rec(content, keys):
        return MemoryRecord.create(namespace="n", kind="fact", content=content, entity_keys=keys,
                                   scope=Scope(user="u1"))

    old = rec("the user owns a red bicycle", ["fact.general"])
    res = consolidate_facts([old], [ExtractedFact(content="the user drinks tea", entity_keys=[])],
                            lambda f: rec(f.content, ["fact.general"]))
    assert res.superseded_pairs == [] and len(res.kept) == 1
    old = rec("the user lives in Paris", ["user.city", "fact.general"])
    res = consolidate_facts([old], [ExtractedFact(content="the user lives in Rome", entity_keys=["user.city"])],
                            lambda f: rec(f.content, ["user.city"]))
    assert res.superseded_pairs == [(old.id, res.kept[0].id)]


# ------------------------------------------------------------ every script

def _old_v2_embed(texts, dim=384):
    """The v2 HashEmbedder, copied: the reference for all-ASCII text."""
    import hashlib
    import math

    from memd.pipeline.embedder import _STOPWORDS

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        words = [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOPWORDS]
        feats = list(words) + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode(), usedforsecurity=False).digest()[:8], "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            out[i, h % dim] += sign * (1.0 + math.log(1 + len(f) / 6))
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def test_ascii_hash_vectors_are_byte_identical_to_v2():
    from memd.pipeline.embedder import HashEmbedder

    texts = ["the weekly standup notes about deploys", "Alice works at Google in Zurich",
             "snake_case and kebab-case, CamelCase; 3.14 #tag @user (x) [y] {z} don't", "",
             "a", "THE END", "x" * 500, "tab\tnew\nline \x7f del", "1234 5678 90"]
    new = HashEmbedder().embed(texts)
    assert new.tobytes() == _old_v2_embed(texts).tobytes()


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_every_script_gets_a_hash_vector(script):
    from memd.pipeline.embedder import HashEmbedder

    v = HashEmbedder().embed_one(SCRIPTS[script])
    assert np.linalg.norm(v) > 0.99, script


def test_related_cyrillic_text_is_closer_than_unrelated():
    from memd.pipeline.embedder import HashEmbedder

    e = HashEmbedder()
    a = e.embed_one("Пользователь живёт в Москве")
    b = e.embed_one("пользователь ЖИВЁТ в москве уже давно")
    c = e.embed_one("Сегодня идёт сильный дождь")
    assert float(np.dot(a, b)) >= e.strong_match_cosine
    assert float(np.dot(a, c)) < 0.2


def test_near_duplicates_in_every_script():
    from memd.pipeline.consolidation import near_duplicate

    for script, text in SCRIPTS.items():
        assert near_duplicate(text, text + "."), script
    assert near_duplicate("Пользователь живёт в Москве", "пользователь живёт в москве")
    assert not near_duplicate("Пользователь живёт в Москве", "Пользователь живёт в Берлине")
    assert near_duplicate("the user lives in Zurich", "the user lives in Zurich.")


def test_distinct_low_trust_cyrillic_writes_are_distinct_buckets():
    from memd.pipeline.consolidation import QuarantinePolicy

    q = QuarantinePolicy(dup_max_repeats=5)
    texts = ["Москва большой город", "Погода сегодня хорошая", "Я люблю читать книги",
             "Встреча завтра утром", "Поезд опаздывает", "Купить молоко и хлеб",
             "Новый проект начался", "Кошка спит на диване"]
    recs = [MemoryRecord.create(namespace="n", kind="raw_event", content=t, source=Source.WEB,
                                actor_id="crawler") for t in texts]
    verdicts = q.check(recs)
    assert not any(v.quarantined for v in verdicts.values()), \
        [t for t, r in zip(texts, recs) if verdicts[r.id].quarantined]
    same = [MemoryRecord.create(namespace="n", kind="raw_event", content="Москва большой город",
                                source=Source.WEB, actor_id="crawler") for _ in range(6)]
    assert any(v.quarantined for v in q.check(same).values()), "a real repeat is still caught"


# ------------------------------------------------------------ explicit keys

def test_explicit_keys_get_the_same_fold_as_extracted_keys(tmp_path):
    m = Memory(str(tmp_path / "d"), config={"embedder": "hash", "reranker": "none"})
    try:
        a = m.remember("blue", entity_keys=["USER.Color"], user_id="u1")
        b = m.remember("green", entity_keys=["Ｕｓｅｒ.ｃｏｌｏｒ"], user_id="u1")
        c = m.remember("x", entity_keys=["Straße.Name", "Москва.Погода"], user_id="u1")
        d = m.remember("y", entity_keys=["User.Pref Color/x", " team.deploy_cmd "], user_id="u1")
        m.flush()
        idx = m.ns.index
        assert idx.get_by_id(b).entity_keys == ["user.color"]
        assert idx.get_by_id(a).time.superseded_by == b, "the same key in another width"
        assert idx.get_by_id(c).entity_keys == ["strasse.name", "москва.погода"]
        # all-ASCII keys exactly as before: stripped and lowercased, nothing else
        assert idx.get_by_id(d).entity_keys == ["user.pref color/x", "team.deploy_cmd"]
        hits = idx.search_by_entity_tokens(["Москва"], F, limit=5)
        assert [h.record.id for h in hits] == [c]
    finally:
        m.close()

"""Which fact on an entity key is current: a changed value replaces the old
one however long the statement is, t_event (not write order) decides, and
web or imported content never replaces what the user or the agent said.
"""
from __future__ import annotations

import pytest

from memd import Memory
from memd.pipeline.extractor import ExtractedFact, HeuristicExtractor

T0 = 1_780_000_000_000
DAY = 86_400_000
BUILD = "The build command is cd services/api && npm ci && npm run build -- --env staging --region {}"
BUDGET = "The Q3 marketing budget approved by the finance committee on Monday is {} dollars total"


@pytest.fixture()
def mem(tmp_path):
    m = Memory(str(tmp_path / "m"), config={"embedder": "hash"})
    yield m
    m.close()


def say(mem, sid: str, *turns: str, t: int = T0, close: bool = True, **kw):
    for i, text in enumerate(turns):
        mem.add(text, user_id="u", session_id=sid, t_event=t + i, **kw)
    return mem.close_session(sid, user_id="u") if close else None


def facts(mem, q: str = "u lives in Berlin Paris Lisbon Moscow build command budget") -> list[str]:
    return sorted(i.content for i in mem.search(q, user_id="u", kinds=["fact"], packing="flat").items)


def chain(mem, rid: str) -> set[str]:
    return {h["content"] for h in mem.get(rid, history=True)["history"]}


# -- a changed value ----------------------------------------------------------


def test_one_changed_word_in_a_long_statement_supersedes(mem):
    say(mem, "s1", BUILD.format("us-east-1"))
    r = say(mem, "s2", BUILD.format("us-east-2"), t=T0 + DAY)
    assert (r["superseded"], r["dupes_dropped"]) == (1, 0)
    assert len(facts(mem)) == 1 and "us-east-2" in facts(mem)[0]


def test_one_changed_word_supersedes_within_a_session(mem):
    r = say(mem, "s1", BUILD.format("us-east-1"), BUILD.format("us-east-2"))
    assert r["superseded"] == 1
    assert len(facts(mem)) == 1 and "us-east-2" in facts(mem)[0]


def test_three_values_in_one_session_make_one_chain(mem):
    say(mem, "s1", "I moved to Berlin.", "I moved to Paris.", "I moved to Berlin.", "I moved to Lisbon.")
    assert facts(mem) == ["u lives in Lisbon"]
    cur = mem.search("lives in Lisbon", user_id="u", kinds=["fact"]).items[0]
    assert len(mem.get(cur.id, history=True)["history"]) == 4


def test_a_value_of_the_same_session_hides_its_stale_turn(mem):
    say(mem, "s1", "I moved to Berlin.", "I moved to Paris.")
    ctx = mem.search("which city: Berlin or Paris? moved", user_id="u", packing="flat").packed_context
    assert "Paris" in ctx and "Berlin" not in ctx


def test_remember_with_one_changed_word_supersedes(mem):
    mem.remember(BUDGET.format(50000), entity_keys=["budget.q3"], user_id="u")
    mem.remember(BUDGET.format(70000), entity_keys=["budget.q3"], user_id="u")
    assert facts(mem) == [BUDGET.format(70000)]


def test_a_symbol_is_a_value(mem):
    mem.remember("The service is in C++", entity_keys=["lang"], user_id="u")
    mem.remember("The service is in C#", entity_keys=["lang"], user_id="u")
    assert facts(mem, "service") == ["The service is in C#"]


def test_remember_twice_leaves_one_current_fact(mem):
    a = mem.remember(BUDGET.format(50000), entity_keys=["budget.q3"], user_id="u")
    b = mem.remember(BUDGET.format(50000) + ".", entity_keys=["budget.q3"], user_id="u")
    assert [i.id for i in mem.search("budget", user_id="u", kinds=["fact"]).items] == [b]
    assert mem.get(a)["time"]["superseded_by"] == b


def test_a_repeat_in_a_later_session_is_dropped(mem):
    say(mem, "s1", "I live in Berlin.")
    r = say(mem, "s2", "i live in Berlin!", t=T0 + DAY)
    assert (r["facts_written"], r["superseded"], r["dupes_dropped"]) == (0, 0, 1)


def test_an_update_supersedes_every_old_value_on_the_key(mem):
    # a namespace written before the fix can hold two current values
    from memd.pipeline import consolidation as c

    old = [mem.remember(f"budget {n}", entity_keys=[f"k{n}"], user_id="u") for n in (1, 2)]
    mem.remember("budget 3", entity_keys=["k1", "k2"], user_id="u")
    assert facts(mem, "budget") == ["budget 3"]
    assert all(mem.get(i)["time"]["superseded_by"] for i in old)
    assert c.near_duplicate(BUDGET.format(1), BUDGET.format(2)), "keyless facts keep the 85% rule"


def test_facts_of_one_turn_do_not_replace_each_other(mem):
    class Two(HeuristicExtractor):
        def extract(self, records):
            return [ExtractedFact(c, [k, "user.job"], [records[0].id])
                    for c, k in (("u is an engineer", "a"), ("u works at Globex", "b"))]

    mem.extractor = Two()
    r = say(mem, "s1", "I am an engineer at Globex.")
    assert (r["facts_written"], r["superseded"]) == (2, 0)


def test_closing_a_session_again_changes_nothing(mem):
    # one t_event for both turns: write order decides
    for text in ("I moved to Berlin.", "I moved to Paris."):
        mem.add(text, user_id="u", session_id="s1", t_event=T0)
    assert mem.close_session("s1", user_id="u")["facts_written"] == 2
    say(mem, "s2", "I moved to Lisbon.", t=T0 + DAY)
    for _ in range(2):
        r = mem.close_session("s1", user_id="u")
        assert (r["facts_written"], r["superseded"]) == (0, 0)
    assert facts(mem) == ["u lives in Lisbon"]


# -- t_event decides ----------------------------------------------------------


def test_an_older_session_closed_later_does_not_win(tmp_path):
    path = str(tmp_path / "m")
    m = Memory(path, config={"embedder": "hash"})
    say(m, "new", "I moved to Berlin.")
    r = say(m, "old", "I moved to Paris.", t=T0 - 800 * DAY)
    assert (r["facts_written"], r["superseded"]) == (1, 1)
    for _ in range(2):
        assert facts(m) == ["u lives in Berlin"]
        ctx = m.search("which city: Berlin or Paris? moved", user_id="u").packed_context
        assert "I moved to Berlin." in ctx
        cur = m.search("lives in Berlin", user_id="u", kinds=["fact"]).items[0]
        assert chain(m, cur.id) == {"u lives in Berlin", "u lives in Paris"}
        m.close()
        m = Memory(path, config={"embedder": "hash"})
    m.close()


def test_remember_with_an_older_t_event_does_not_win(mem):
    a = mem.remember("Lives in Berlin now", entity_keys=["user.city"], user_id="u", t_event=T0)
    b = mem.remember("Resides over in Paris", entity_keys=["user.city"], user_id="u", t_event=T0 - DAY)
    assert facts(mem) == ["Lives in Berlin now"]
    got = mem.get(b, history=True)
    assert got["time"]["superseded_by"] == a and len(got["history"]) == 2
    assert not got["meta"].get("demotes")


def test_equal_times_the_last_write_wins(mem):
    for city in ("Berlin", "Paris"):
        mem.remember(f"Lives in {city}", entity_keys=["user.city"], user_id="u", t_event=T0)
    assert facts(mem) == ["Lives in Paris"]


# -- trust --------------------------------------------------------------------


@pytest.mark.parametrize("source", ["web", "import"])
def test_untrusted_content_does_not_replace_the_users_statement(mem, source):
    say(mem, "s1", "I live in Lisbon")
    r = say(mem, "s2", "I live in Moscow", t=T0 + DAY, source=source)
    assert r["superseded"] == 0
    for packing in ("sessions", "flat"):
        assert "Lisbon" in mem.search("where does the user live", user_id="u", packing=packing).packed_context
    # the user's next statement replaces both
    r = say(mem, "s3", "I moved to Berlin", t=T0 + 2 * DAY)
    assert r["superseded"] == 2 and facts(mem) == ["u lives in Berlin"]


def test_a_web_page_in_the_session_does_not_replace_the_users_statement(mem):
    mem.add("I live in Lisbon", user_id="u", session_id="s1", t_event=T0)
    mem.add("I live in Moscow", user_id="u", session_id="s1", t_event=T0 + 1, source="web")
    assert mem.close_session("s1", user_id="u")["superseded"] == 0
    assert "Lisbon" in mem.search("where does the user live", user_id="u").packed_context


def test_untrusted_remember_does_not_replace_an_agent_fact(mem):
    a = mem.remember("pay account is 111", entity_keys=["pay.acct"], user_id="u")
    b = mem.remember("pay account is 666", entity_keys=["pay.acct"], user_id="u", source="web")
    assert not mem.get(a)["time"]["superseded_by"]
    # a web repeat of the trusted fact does not replace it either
    c = mem.remember("pay account is 111", entity_keys=["pay.acct"], user_id="u", source="web")
    assert not mem.get(a)["time"]["superseded_by"]
    assert mem.get(b)["time"]["superseded_by"] == c and mem.get(c)["time"]["superseded_by"] == a


def test_same_tier_and_tool_updates_supersede(mem):
    for first, second in (("web", "web"), ("user", "tool"), ("web", "user")):
        k = f"{first}.{second}"
        a = mem.remember(f"{k} is 1", entity_keys=[k], user_id="u", source=first)
        b = mem.remember(f"{k} is 2", entity_keys=[k], user_id="u", source=second)
        assert mem.get(a)["time"]["superseded_by"] == b, k


def test_the_user_confirms_an_untrusted_fact(mem):
    say(mem, "s1", "I live in Lisbon", source="web")
    r = say(mem, "s2", "I live in Lisbon", t=T0 + DAY)
    assert r["facts_written"] == 1
    items = mem.search("lives in Lisbon", user_id="u", kinds=["fact"]).items
    assert [i.source for i in items] == ["user"]


def test_a_trusted_repeat_of_an_untrusted_keyless_fact_is_kept(mem):
    class Keyless(HeuristicExtractor):
        def extract(self, records):
            return [ExtractedFact(r.content, [], [r.id]) for r in records]

    mem.extractor = Keyless()
    say(mem, "s1", "the office has a blue door", source="web")
    assert say(mem, "s2", "the office has a blue door", t=T0 + DAY)["facts_written"] == 1
    assert say(mem, "s3", "the office has a blue door", t=T0 + 2 * DAY)["facts_written"] == 0

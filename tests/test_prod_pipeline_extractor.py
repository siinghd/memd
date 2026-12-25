"""The default pattern extractor writes nothing rather than a wrong fact.

It used to drop the word that carries the meaning ("Never deploy on Fridays"
-> "policy: deploy on Fridays"), read any word after "call me" as a name, and
key different statements alike, so one hid the other.
"""
from __future__ import annotations

import time

import pytest

from memd import Memory
from memd.core.schema import MemoryRecord, Scope, Source
from memd.pipeline.extractor import HeuristicExtractor

T0 = 1_780_000_000_000
DAY = 86_400_000


@pytest.fixture()
def mem(tmp_path):
    m = Memory(str(tmp_path / "m"), config={"embedder": "hash"})
    yield m
    m.close()


def extract(*texts: str, user: str = "u1"):
    recs = [MemoryRecord.create(namespace="n", kind="raw_event", content=t, scope=Scope(user=user),
                                source=Source.USER, t_event=T0 + i) for i, t in enumerate(texts)]
    return HeuristicExtractor().extract(recs)


def contents(*texts: str) -> list[str]:
    return [f.content for f in extract(*texts)]


def keyed(key: str, *texts: str) -> list[str]:
    return [f.content for f in extract(*texts) if key in f.entity_keys]


def sessions(mem, *turns: str) -> list[dict]:
    out = []
    for i, t in enumerate(turns):
        mem.add(t, user_id="u1", session_id=f"s{i}", t_event=T0 + i * DAY)
        out.append(mem.close_session(f"s{i}", user_id="u1"))
    return out


# -- polarity ----------------------------------------------------------------


@pytest.mark.parametrize("text, fact", [
    ("Never deploy on Fridays.", "policy: never deploy on Fridays"),
    ("NEVER deploy on Fridays.", "policy: never deploy on Fridays"),
    ("Always run the linter before a commit.", "policy: always run the linter before a commit"),
    ("Never run migrations on prod by hand.", "policy: never run migrations on prod by hand"),
    ("Please never push to main", "policy: never push to main"),
    ("Let's always squash commits.", "policy: always squash commits"),
    ("We should never deploy on Fridays.", "policy: never deploy on Fridays"),
    ("Make sure to always run the tests.", "policy: always run the tests"),
    ("We agreed: never deploy on Fridays.", "policy: never deploy on Fridays"),
    ("**Never deploy on Fridays**, please", "policy: never deploy on Fridays**"),
])
def test_a_policy_keeps_its_polarity(text, fact):
    assert contents(text) == [fact]


@pytest.mark.parametrize("text", [
    "Do not always deploy on Fridays.",
    "We don't always deploy on Fridays.",
    "It is not always run on Fridays.",
    "I have never been to Paris.",
    "I've never used Helix.",
    "The build is never green.",
    "It always crashes on start.",
    "Never mind.",
    "Tests never pass on CI.",
    "Users always complain about latency.",
    "I always forget my keys.",
    "You can always call me Anna.",
    "The build should never fail.",
    "We never used Jenkins for CI.",
    "I don't think we should always deploy on Fridays.",
])
def test_a_remark_with_always_or_never_is_not_a_policy(text):
    assert not [c for c in contents(text) if c.startswith("policy")]


@pytest.mark.parametrize("text", [
    "I do not work for Initech.",
    "I don't work for Initech.",
    "I dont work for Initech.",
    "I never work for Initech.",
    "I no longer work at Initech, remember.",
    "Before that I used to work at Initech.",
    "I stopped working for Initech.",
    "I quit working at Initech.",
    "I worked at Initech.",
    "I was working at Initech.",
    "I would love to work at Initech.",
    "I might work for Initech.",
    "I work for a bank.",
    "My employer is not Initech.",
    "My employer is no longer Initech.",
    "I was recently working at Initech.",
    "I am not working at Initech.",
    "I will be working at Initech.",
    "I do not think I work at Initech.",
    "I never said that I work at Initech.",
    "If I work at Initech I will move.",
    "On Fridays I work at home.",
    "I work at night.",
    "I work at 9am.",
    "I work for free.",
    "I work for myself.",
])
def test_no_employer_from_a_negated_past_or_wished_job(text):
    assert keyed("user.employer", text) == []


@pytest.mark.parametrize("text", [
    "I work at Globex.",
    "I currently work for Globex.",
    "I just started working at Globex.",
    "I switched jobs, now I work at Globex.",
    "I have been working at Globex since May.",
    "I don't work at Initech, I work at Globex.",
    "My employer is Globex.",
    "My employer is now Globex.",
    "I am working at Globex.",
    "I am currently working for Globex.",
    "I'm working at Globex.",
    "I've been working at Globex since May.",
])
def test_a_current_job_is_still_extracted(text):
    assert keyed("user.employer", text) == ["u1 works at Globex"]


@pytest.mark.parametrize("key, text", [
    ("user.editor", "My editor is not vim."),
    ("user.timezone", "My timezone is not UTC."),
    ("team.deploy_cmd", "The deploy command is no longer make ship."),
    ("repo.build_cmd", "The build command is not make."),
    ("team.deploy_cmd", "We deploy with Docker no more."),
    ("user.editor", "My editor is now."),
])
def test_a_negated_value_is_not_a_value(key, text):
    assert keyed(key, text) == []


@pytest.mark.parametrize("text, fact", [
    ("My editor is now Emacs.", "u1's editor is Emacs"),
    ("My timezone is now Europe/Berlin", "u1's timezone is Europe/Berlin"),
    ("My email is now a@b.co", "u1's email is a@b.co"),
    ("The test command is now pytest -q", "the test command is pytest -q"),
    ("I now live in Oslo.", "u1 lives in Oslo"),
    ("I live in Oslo now.", "u1 lives in Oslo"),
    ("The build command is just build", "the build command is just build"),
])
def test_an_adverb_is_not_part_of_the_value(text, fact):
    assert contents(text) == [fact]


# -- names -------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Thanks! Call me tomorrow about the invoice.",
    "Call me Tomorrow.",
    "Call me Monday.",
    "call me ASAP",
    "Call me later",
    "Don't call me Bob.",
    "I am called upon to decide.",
    "My name is on the list.",
    "My name is not important.",
])
def test_no_name_from_other_words(text):
    assert keyed("user.name", text) == []


@pytest.mark.parametrize("text, name", [
    ("My name is Anna.", "Anna"),
    ("my name is Ada Lovelace", "Ada Lovelace"),
    ("My name is Anna and I like tea", "Anna"),
    ("My name is Anna I like tea", "Anna"),
    ("My name is Anna\nThanks for the help", "Anna"),
    ("call me Ishmael", "Ishmael"),
    ("I'm called Bo.", "Bo"),
    ("Don't call me Robert, call me Bob.", "Bob"),
])
def test_names_are_extracted(text, name):
    assert keyed("user.name", text) == [f"{name} is called {name}"]


def test_call_me_tomorrow_does_not_replace_the_name(mem):
    _, second = sessions(mem, "My name is Anna.", "Thanks! Call me tomorrow about the invoice.")
    assert second["superseded"] == 0
    for packing in ("sessions", "flat"):
        assert "Anna" in mem.search("what is my name", user_id="u1", packing=packing).packed_context


# -- keys --------------------------------------------------------------------


def test_two_rules_with_one_verb_are_both_current(mem):
    _, second = sessions(mem, "Always run the linter before a commit.", "Never run migrations on prod by hand.")
    assert second["superseded"] == 0
    for packing in ("sessions", "flat"):
        ctx = mem.search("always run linter before commit", user_id="u1", packing=packing).packed_context
        assert "linter" in ctx


def test_a_reversed_rule_replaces_the_rule(mem):
    rule = "squash the commits of a feature branch before you merge it into the main branch"
    _, second = sessions(mem, f"Always {rule}.", f"Never {rule}.")
    assert second["superseded"] == 1
    facts = [i.content for i in mem.search("squash commits", user_id="u1", kinds=["fact"]).items]
    assert facts == [f"policy: never {rule}"]


def test_long_statements_with_one_start_have_their_own_keys():
    head = "run the complete integration test suite of the service"
    a, b = extract(f"Always {head} before a merge.", f"Always {head} after a deploy.")
    assert a.entity_keys != b.entity_keys
    a, b = extract(f"I prefer {head} at night.", f"I prefer {head} at noon.")
    assert a.entity_keys != b.entity_keys


def test_the_test_command_is_not_the_build_command():
    got = {f.entity_keys[0]: f.content for f in extract("The build command is make.", "The test command is pytest.")}
    assert got == {"repo.build_cmd": "the build command is make", "repo.test_cmd": "the test command is pytest"}


def test_tools_for_different_purposes_have_their_own_keys():
    a, b = extract("We use Swift for the mobile app.", "We use React for the web app.")
    assert a.entity_keys != b.entity_keys
    assert a.content == "u1 uses Swift for the mobile app"


@pytest.mark.parametrize("update", [
    "We use GitHub Actions for CI now.", "We now use GitHub Actions for CI.", "We use GitHub Actions now for CI.",
    "We use GitHub Actions for CI these days.", "We use GitHub Actions for CI instead of Jenkins.",
    "From today we use GitHub Actions for CI from now on.",
])
def test_an_updated_tool_replaces_the_old_one(mem, update):
    _, second = sessions(mem, "We use Jenkins for CI.", update)
    assert second["superseded"] == 1
    facts = [i.content for i in mem.search("CI", user_id="u1", kinds=["fact"]).items]
    assert facts == ["u1 uses GitHub Actions for CI"]


@pytest.mark.parametrize("text", ["We use it for CI.", "We use this to track bugs.", "We use Jenkins for now.",
                                  "If we use Jenkins for CI, it breaks."])
def test_no_tool_without_a_name_and_a_purpose(text):
    assert contents(text) == []


def test_a_dot_inside_a_value_does_not_cut_it():
    assert contents("The build command is python3.12 build.py.") == ["the build command is python3.12 build.py"]
    assert contents("We deploy with ./ship.sh, always from main.")[0] == "the team deploys with ./ship.sh"


def test_a_value_that_comes_back_in_one_batch_is_kept():
    assert contents("I moved to Berlin.", "I moved to Paris.", "I moved to Berlin.") == [
        "u1 lives in Berlin", "u1 lives in Paris", "u1 lives in Berlin"]
    assert contents("I moved to Berlin.", "I live in Berlin.") == ["u1 lives in Berlin"]


@pytest.mark.parametrize("unit", ["we use ", "we use for ", "for to ", "always a ", "call me Not ", "I live in a ",
                                  "I prefer ", "i now ", "I work at x? "])
def test_a_long_turn_is_read_in_linear_time(unit):
    text = "we use " + unit * (200_000 // len(unit)) + "\nend"
    t0 = time.process_time()
    extract(text)
    assert time.process_time() - t0 < 5


@pytest.mark.parametrize("start", ["we use", "we use a", "we use a for", "I prefer", "I live in", "always", "I", "I work",
                                   "the build command is", "my name is", "call me"])
@pytest.mark.parametrize("gap", [" ", "\t", "\xa0", "\n", " \n", "\r"])
def test_a_long_gap_is_read_in_linear_time(start, gap):
    t0 = time.process_time()
    extract(start + gap * 100_000 + "x.")
    assert time.process_time() - t0 < 5


@pytest.mark.parametrize("text", ["Do I work at Initech?", "Should we always deploy on Fridays?",
                                  "Can I use python3.12? Is the build command is make?"])
def test_a_question_states_nothing(text):
    assert contents(text) == []


def test_a_question_after_a_statement_does_not_hide_it():
    assert contents("My name is Anna, can you help me?") == ["Anna is called Anna"]
    assert contents("I work at Globex. Can you help me?") == ["u1 works at Globex"]


def test_a_gap_in_a_statement_is_no_value():
    assert contents("we use   for tests") == []

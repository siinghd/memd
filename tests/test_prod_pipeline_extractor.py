"""The default pattern extractor writes nothing rather than a wrong fact.

It used to drop the word that carries the meaning ("Never deploy on Fridays"
-> "policy: deploy on Fridays"), read any word after "call me" as a name, and
key different statements alike, so one hid the other.
"""
from __future__ import annotations

import re
import time

import pytest

from memd import Memory
from memd.core.schema import MemoryRecord, Scope, Source
from memd.pipeline.extractor import HeuristicExtractor, _flat, _folded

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


@pytest.mark.parametrize("text, fact", [
    ("I need you to never use emojis.", "never use emojis"),
    ("I'd like you to always use TypeScript.", "always use TypeScript"),
    ("I would really like you to always use TypeScript.", "always use TypeScript"),
    ("But never touch the billing module.", "never touch the billing module"),
    ("And always write a changelog entry.", "always write a changelog entry"),
    ("Fine. But always ask me first.", "always ask me first"),
    ("Rules:\n- and never commit secrets", "never commit secrets"),
    ("Just always use pnpm.", "always use pnpm"),
    ("Ok always use pnpm", "always use pnpm"),
    ("Okay, just always use pnpm", "always use pnpm"),
    ("Yes always use pnpm", "always use pnpm"),
    ("Do always run the tests.", "always run the tests"),
    ("Try to always write tests.", "always write tests"),
    ("Please try to always write tests.", "always write tests"),
    ("You should also never use tabs.", "never use tabs"),
    ("Also never use tabs.", "never use tabs"),
    ("It is important to never log tokens.", "never log tokens"),
    ("It's very important to never log tokens.", "never log tokens"),
    ("The team should always rebase.", "always rebase"),
    ("If the tests do not pass then always ask me", "always ask me"),
    ("The cache is not reliable so never trust it.", "never trust it"),
    ("Agents must always confirm deletes.", "always confirm deletes"),
    ("All of our developers must never push to main.", "never push to main"),
    # a negated clause ends at a dash, bracket, slash or "please"
    ("Don't use npm - always use pnpm.", "always use pnpm"),
    ("- Don't use var - always use const", "always use const"),
    ("Do not push to main \u2014 always open a PR.", "always open a PR"),
    ("Don't be shy \u2013 always ask.", "always ask"),
    ("Don't use npm (always use pnpm).", "always use pnpm)"),
    ("Do not commit secrets - never log tokens either.", "never log tokens either"),
    ("Not negotiable - never force push.", "never force push"),
    ("You must not deploy on Friday - always wait for Monday.", "always wait for Monday"),
    ("Don't use npm - you should always use pnpm.", "always use pnpm"),
    ("Don't mock the DB / always use the test container.", "always use the test container"),
    ("1) Don't use var 2) always use const", "always use const"),
    ("Don't guess and please always ask me first.", "always ask me first"),
    ("Don't guess and make sure to always ask me first.", "always ask me first"),
    ("Don't use npm and you must always use pnpm.", "always use pnpm"),
    ("Don't use npm\nalways use pnpm", "always use pnpm"),
    # "also", "then" and "just" after the words that start a rule
    ("Let's also always run the linter.", "always run the linter"),
    ("Let's also never deploy on Fridays.", "never deploy on Fridays"),
    ("I want you to also always run the tests.", "always run the tests"),
    ("I need you to also always run the tests.", "always run the tests"),
    ("I'd like you to just always run the tests.", "always run the tests"),
    ("Make sure to also never log tokens.", "never log tokens"),
    ("It is important to also never log tokens.", "never log tokens"),
    ("Could you please also always run the tests.", "always run the tests"),
    ("Remember to also always update the changelog.", "always update the changelog"),
    ("Everyone should also always rebase.", "always rebase"),
    # a condition, then a rule
    ("Once the tests pass then always tag the release.", "always tag the release"),
    ("After a merge then always delete the branch.", "always delete the branch"),
    ("Before a release then always run the tests.", "always run the tests"),
    ("Whenever a test fails then always open an issue.", "always open an issue"),
    ("If red then always ask me.", "always ask me"),
    ("If the integration tests in the staging environment take more than ten minutes then always ask me.",
     "always ask me"),
])
def test_an_instruction_after_common_words_is_a_policy(text, fact):
    assert contents(text) == [f"policy: {fact}"]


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
    "I don't need you to always ask me first.",
    "I don't want you to always ask me first.",
    "I wouldn't like you to always ask me first.",
    "It is not important to always rebase.",
    "Do not try to always rebase.",
    "The team should not always rebase.",
    "I try to always write tests.",
    "I also never eat lunch.",
    "I just never get it.",
    "Tests also never pass on CI.",
    "The build then always fails.",
    "I like Vim, but never use it at work.",
    "He writes code and never tests it.",
    "The tests should always pass.",
    "But never mind.",
    "And never again.",
    "And never did.",
    "Tried it twice. But never works.",
    "It builds fine locally. But always fails on CI.",
    "Nice place. And always a friendly welcome.",
    "Good idea. But never in my life have I seen this.",
    "It compiles. Just never works.",
    "But also never works.",
    "But always happy to help.",
    "When I push the build then always fails.",
    "After a merge the build then always fails.",
    "After lunch I then always take a nap.",
    "The build broke once and then always fails.",
    "We do not (yet) always deploy on Fridays.",
    "Do not **always deploy on Fridays**.",
    "I don't \"always deploy on Fridays\".",
    "The build is not-always green.",
    "I don't think we can wait and we should always deploy.",
    "I don't think dev/ops engineers should always deploy.",
    "I don't think (to be honest) we should always deploy on Fridays.",
    "I don't want you to also always ask me first.",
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


@pytest.mark.parametrize("update", [
    "Never deploy with make anymore.", "Never deploy with make any more.", "Never deploy with make now.",
    "From now on, never deploy with make.", "Never deploy with make from now on.",
    "Never deploy with make since March.", "Never deploy with make since last week.",
    "Never deploy with make since 2024.",
])
def test_a_time_word_at_the_end_is_not_part_of_the_rule(mem, update):
    _, second = sessions(mem, "Always deploy with make.", update)
    assert (second["facts_written"], second["superseded"]) == (1, 1)


@pytest.mark.parametrize("old, update, fact", [
    ("Always commit to main.", "Do not commit to main any longer - never commit to main.",
     "policy: never commit to main"),
    ("Always deploy on Fridays.", "Let's also never deploy on Fridays.", "policy: never deploy on Fridays"),
])
def test_a_correction_in_a_longer_sentence_replaces_the_rule(mem, old, update, fact):
    _, second = sessions(mem, old, update)
    assert second["superseded"] == 1
    assert [i.content for i in mem.search("policy", user_id="u1", kinds=["fact"]).items] == [fact]


def test_other_words_at_the_end_of_a_rule_are_part_of_it():
    # without them, one of the two rules would replace the other
    for a, b in [("Always use const instead of var.", "Always use const instead of let."),
                 ("Always count the errors since the last deploy.", "Always count the errors."),
                 ("Never deploy today.", "Never deploy.")]:
        x, y = extract(a, b)
        assert x.entity_keys != y.entity_keys
    # the text keeps all the words
    assert contents("Never deploy with make anymore.") == ["policy: never deploy with make anymore"]


@pytest.mark.parametrize("old, update, fact", [
    ("We use Postgres for the analytics store.", "We use ClickHouse for the analytics store since March.",
     "u1 uses ClickHouse for the analytics store"),
    ("We use Slack for alerts and PagerDuty for on-call.", "We use Opsgenie for alerts.", "u1 uses Opsgenie for alerts"),
    ("We use Slack for alerts, and PagerDuty for on-call.", "We use Opsgenie for alerts.",
     "u1 uses Opsgenie for alerts"),
    ("We use Terraform to manage infra and Ansible to configure hosts.", "We use Pulumi to manage infra.",
     "u1 uses Pulumi for manage infra"),
    ("We use slack for alerts and we use pagerduty for on-call.", "We use Opsgenie for alerts.",
     "u1 uses Opsgenie for alerts"),
])
def test_the_purpose_of_a_tool_ends_before_a_date_or_another_tool(mem, old, update, fact):
    _, second = sessions(mem, old, update)
    assert second["superseded"] == 1
    assert [i.content for i in mem.search("uses for", user_id="u1", kinds=["fact"]).items] == [fact]


@pytest.mark.parametrize("text, fact", [
    ("We use Make to build and run tests for the app.", "u1 uses Make for build and run tests for the app"),
    ("We use Kafka for logs and metrics for the platform.", "u1 uses Kafka for logs and metrics for the platform"),
    ("We use Terraform for AWS and GCP to manage infra.", "u1 uses Terraform for AWS and GCP to manage infra"),
    ("We use React Native for iOS and Android to share code.",
     "u1 uses React Native for iOS and Android to share code"),
    ("We use Zoom for calls with Alice and Bob for sales.", "u1 uses Zoom for calls with Alice and Bob for sales"),
])
def test_a_purpose_with_and_is_not_cut(text, fact):
    (got,) = extract(text)
    assert got.content == fact
    purpose = re.split(" for ", fact, maxsplit=1)[1]
    assert got.entity_keys[0].startswith("tool." + re.sub(r"\W+", "_", purpose.lower())[:40])


def test_a_second_tool_is_left_out_of_the_key_only():
    (got,) = extract("We use Slack for alerts and PagerDuty for on-call.")
    assert got.entity_keys == ["tool.alerts"]
    assert got.content == "u1 uses Slack for alerts and PagerDuty for on-call"


def test_a_tool_for_one_of_two_nouns_does_not_replace_the_tool_for_both(mem):
    _, second = sessions(mem, "We use Terraform for AWS and GCP to manage infra.", "We use CloudFormation for AWS.")
    assert second["superseded"] == 0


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
                                  "I prefer ", "i now ", "I work at x? ", "and just always ", "always x since ",
                                  "we use a for b and C ", "if a then always ", "don't (a) - always "])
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


def test_the_quick_check_skips_no_statement():
    """A pattern is tried only if the turn has one of its words."""
    turns = ["my name is Ada", "Call me Bo", "I am called Bo", "I now work at X1", "MY EMPLOYER IS Acme", "I live in Oslo",
             "I relocated to Oslo", "I moved\nto Oslo", "we ship via make", "we release using make", "we deploy with make",
             "the deployment command is x", "the run command is x", "my editor is now vim", "we moved our editor to vim",
             "i still use vim as my editor", "We\nuse X1 for Y", "we  now\tuse X1 to Y", "we currently use X1 for Y",
             "we still use X1 for Y", "I prefer x", "we\nlike x", "I hate x", "we dislike x", "i avoid x",
             "I don\u2019t like x", "we do not like\nx", "ALWAYS lint", "never push", "my e-mail is now a@b.c",
             "my tz is UTC", "my timezone is UTC", "I use a mac laptop", "i use linux machine", "i use x computer",
             "we u\u017fe X1 for Y", "I li\u212ae x"]
    for text in turns:
        flat = _flat(text)
        low = _folded(flat)
        for (pat, _), words in zip(HeuristicExtractor._PATTERNS, HeuristicExtractor._WORDS_OF, strict=True):
            if pat.search(flat):
                assert any(w in low for w in words), (text, pat.pattern)
    assert all(contents(t) for t in turns)


def test_a_turn_without_a_statement_is_read_fast():
    """close_session read each chat turn with 19 patterns, and each space with
    a function call."""
    calls = []

    class Spy:
        def __init__(self, pat):
            self._pat, self.groups, self.pattern = pat, pat.groups, pat.pattern

        def finditer(self, text):
            calls.append(self.pattern)
            return self._pat.finditer(text)

    class Counted(HeuristicExtractor):
        _PATTERNS = [(Spy(p), k) for p, k in HeuristicExtractor._PATTERNS]

    rec = MemoryRecord.create(namespace="n", kind="raw_event", scope=Scope(user="u1"), source=Source.USER,
                              content="the deploy went fine and I think we should look at cache latency because "
                                      "queue workers are slow on Monday so please check it")
    assert Counted().extract([rec]) == []
    assert len(calls) <= 1


@pytest.mark.parametrize("text", ["Do I work at Initech?", "Should we always deploy on Fridays?",
                                  "Can I use python3.12? Is the build command is make?"])
def test_a_question_states_nothing(text):
    assert contents(text) == []


def test_a_question_after_a_statement_does_not_hide_it():
    assert contents("My name is Anna, can you help me?") == ["Anna is called Anna"]
    assert contents("I work at Globex. Can you help me?") == ["u1 works at Globex"]


def test_a_gap_in_a_statement_is_no_value():
    assert contents("we use   for tests") == []

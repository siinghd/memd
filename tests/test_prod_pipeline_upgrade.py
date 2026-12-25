"""Facts that the pattern extractor of 0.5.2 filed under other keys are
updated by the new one: a rule had the key of its first verb and lost its
"always" or "never", a tool had the first word of its purpose, and the test
and run commands were build commands. Only the same rule or purpose is
replaced: the old keys also held unrelated statements.
"""
from __future__ import annotations

import pytest

from memd import Memory
from memd.core.schema import ExtractorInfo, Kind, MemoryRecord, Scope, Source

T0 = 1_780_000_000_000
DAY = 86_400_000


@pytest.fixture()
def mem(tmp_path):
    m = Memory(str(tmp_path / "m"), config={"embedder": "hash"})
    yield m
    m.close()


def old_fact(mem, sid: str, turn: str, content: str, key: str, *, t: int = T0, model: str = "heuristic",
             user: str = "u", keep_turn: bool = True) -> str:
    """The turn and the fact as 0.5.2 stored them."""
    [rid] = mem.add(turn, user_id=user, session_id=sid, t_event=t)
    rec = MemoryRecord.create(
        namespace=mem._ns_for(None).namespace, kind=Kind.FACT, content=content, scope=Scope(user=user, session=sid),
        entity_keys=[key], lineage=[rid], source=Source.USER, session_id=sid, t_event=t,
        extractor=ExtractorInfo(model=model, prompt_version="v1"))
    mem._ns_for(None).append([rec])
    if not keep_turn:
        mem.delete(rid, hard=True)
    return rec.id


def say(mem, sid: str, *turns: str, t: int = T0 + DAY, **kw) -> dict:
    for i, text in enumerate(turns):
        mem.add(text, user_id="u", session_id=sid, t_event=t + i, **kw)
    return mem.close_session(sid, user_id="u")


def current(mem) -> list[str]:
    return sorted(h.content for h in mem.search(
        "u uses prefers avoids policy command test build deploy manage infra docs run fridays tabs",
        user_id="u", kinds=["fact"], packing="flat").items if h.valid)


SAME = [
    # (the old turn, its fact and key in 0.5.2, the update, its fact)
    ("Never deploy on Fridays.", "policy: deploy on Fridays", "policy.deploy",
     "Never deploy on Fridays.", "policy: never deploy on Fridays"),
    ("Always run migrations by hand.", "policy: run migrations by hand", "policy.run",
     "Never run migrations by hand.", "policy: never run migrations by hand"),
    ("Never use python3.12 here.", "policy: use python3", "policy.use",
     "Always use python3.12 here.", "policy: always use python3.12 here"),
    ("Always prüfe den Build.", "policy: prüfe den Build", "policy.pr_fe",
     "Never prüfe den Build.", "policy: never prüfe den Build"),
    ("We use Terraform to manage infra.", "u uses Terraform for manage", "tool.manage",
     "We use Pulumi to manage infra.", "u uses Pulumi for manage infra"),
    ("We use Postgres for the analytics store.", "u uses Postgres for the", "tool.the",
     "We use ClickHouse for the analytics store since March.", "u uses ClickHouse for the analytics store"),
    ("The test command is npm test.", "the build command is npm test", "repo.build_cmd",
     "The test command is pnpm test.", "the test command is pnpm test"),
    ("The run command is now ./run.sh", "the build command is now", "repo.build_cmd",
     "The run command is make run.", "the run command is make run"),
    ("I prefer tabs over spaces in all of the Python code.",
     "u prefers tabs over spaces in all of the Python code", "user.pref.tabs_over_spaces_in_all",
     "I prefer tabs over spaces in all of the Python code!",
     "u prefers tabs over spaces in all of the Python code!"),
    ("I prefer чай.", "u prefers чай", "user.pref.", "I prefer чай!", "u prefers чай!"),
]


@pytest.mark.parametrize("turn, content, key, update, fact", SAME)
def test_an_update_replaces_the_old_form_of_the_fact(mem, turn, content, key, update, fact):
    old = old_fact(mem, "s1", turn, content, key)
    r = say(mem, "s2", update)
    left = current(mem)
    if r["dupes_dropped"]:
        assert left == [content]  # the same words: the old record stays
        return
    assert left == [fact] and r["superseded"] == 1
    assert mem.get(old)["time"]["superseded_by"]


@pytest.mark.parametrize("turn, content, key, update, fact", SAME)
def test_closing_the_old_session_again_replaces_the_old_form(mem, turn, content, key, update, fact):
    old_fact(mem, "s1", turn, content, key)
    for _ in range(2):
        mem.close_session("s1", user_id="u")
        assert len(current(mem)) == 1
    assert current(mem)[0] != content or key.startswith("user.pref.")


@pytest.mark.parametrize("turn, content, key, other", [
    ("Never deploy on Fridays.", "policy: deploy on Fridays", "policy.deploy", "Always deploy with make."),
    # the new key of the rule is the old key of another one
    ("Always test the API by hand.", "policy: test the API by hand", "policy.test", "Always test."),
    ("We use Notion to manage docs.", "u uses Notion for manage", "tool.manage", "We use Pulumi to manage infra."),
    ("We use Swift for the mobile app.", "u uses Swift for the", "tool.the", "We use React for the web app."),
    ("We use Notion to manage docs.", "u uses Notion for manage", "tool.manage", "We use Pulumi to manage."),
    ("I prefer чай.", "u prefers чай", "user.pref.", "I prefer 寿司."),
    ("The build command is make.", "the build command is make", "repo.build_cmd", "The test command is pytest."),
    ("The run command is ./run", "the build command is ./run", "repo.build_cmd", "The test command is pytest."),
    ("I prefer tabs over spaces in all of the Python code.",
     "u prefers tabs over spaces in all of the Python code", "user.pref.tabs_over_spaces_in_all",
     "I prefer tabs over spaces in all of the Go code."),
])
def test_an_unrelated_fact_on_the_old_key_stays(mem, turn, content, key, other):
    old = old_fact(mem, "s1", turn, content, key)
    r = say(mem, "s2", other)
    assert (r["facts_written"], r["superseded"]) == (1, 0)
    assert mem.get(old)["time"]["superseded_by"] is None


def test_a_wrong_build_command_is_still_replaced_by_the_build_command(mem):
    old_fact(mem, "s1", "The test command is npm test.", "the build command is npm test", "repo.build_cmd")
    say(mem, "s2", "The build command is make.")
    assert current(mem) == ["the build command is make"]


def test_without_the_old_turn_the_text_of_a_rule_tells(mem):
    old_fact(mem, "s1", "Never deploy on Fridays.", "policy: deploy on Fridays", "policy.deploy", keep_turn=False)
    old_fact(mem, "s1", "We use Notion to manage docs.", "u uses Notion for manage", "tool.manage", keep_turn=False)
    say(mem, "s2", "Never deploy on Fridays.", "We use Pulumi to manage infra.")
    assert current(mem) == ["policy: never deploy on Fridays", "u uses Notion for manage",
                            "u uses Pulumi for manage infra"]


def test_only_a_fact_of_the_pattern_extractor_is_read_as_an_old_form(mem):
    old_fact(mem, "s1", "Never deploy on Fridays.", "policy: deploy on Fridays", "policy.deploy", model="gpt")
    assert say(mem, "s2", "Never deploy on Fridays.")["superseded"] == 0


def test_the_other_rules_of_supersedence_hold_for_an_old_form(mem):
    old = old_fact(mem, "s1", "Never deploy on Fridays.", "policy: deploy on Fridays", "policy.deploy", t=T0 + 5 * DAY)
    other = old_fact(mem, "s1", "Never push to main.", "policy: push to main", "policy.push", user="u2")
    # older than the stored fact: the stored one stays current
    say(mem, "s2", "Always deploy on Fridays.")
    assert current(mem) == ["policy: deploy on Fridays"]
    # a web page does not replace what the user said
    say(mem, "s3", "Always deploy on Fridays.", t=T0 + 6 * DAY, source="web")
    assert mem.get(old)["time"]["superseded_by"] is None
    # another user's rule
    say(mem, "s4", "Never push to main.", t=T0 + 7 * DAY)
    assert mem.get(other)["time"]["superseded_by"] is None


def test_the_turns_of_other_facts_are_not_read(mem, monkeypatch):
    # a scope can hold 1,000 facts without a key: one query each is too much
    say(mem, "s1", "I live in Oslo.", "Always run the linter.")
    index = mem._ns_for(None).index
    monkeypatch.setattr(type(index), "get_many", lambda *_a: pytest.fail("read the turns"))
    r = say(mem, "s2", "I live in Bergen.", "Never run the linter.", t=T0 + 2 * DAY)
    assert r["superseded"] == 2

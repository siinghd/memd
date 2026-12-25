"""The query planner sets lane weights; it never hides a kind of record."""
from __future__ import annotations

import pytest

from memd import Memory
from memd.query.planner import plan_query


@pytest.fixture()
def mem(tmp_path):
    m = Memory(str(tmp_path / "m"), config={"embedder": "hash"})
    yield m
    m.close()


@pytest.mark.parametrize("q", ["deploy release checklist", "what is it", "when was it", "release checklist"])
def test_no_query_class_filters_kinds(q):
    assert plan_query(q).kinds is None


@pytest.mark.parametrize("q", ["release checklist", "deploy release checklist",
                               "how do I deploy the release checklist"])
def test_a_pin_is_found_by_a_procedural_query(mem, q):
    rid = mem.remember("Release checklist: deploy with make ship", kind="pin", user_id="u")
    assert [i.id for i in mem.search(q, user_id="u").items] == [rid]


def test_forget_with_a_procedural_word_deletes_a_pin(mem):
    mem.remember("Prod deploy password hint is bluebird", kind="pin", user_id="u")
    mem.forget("deploy password hint", user_id="u")
    assert mem.search("password hint", user_id="u").items == []


def test_the_planner_never_narrows_a_delete(mem, monkeypatch):
    from memd.engine import memory

    def narrow(q, **kw):
        plan = plan_query(q, **kw)
        plan.kinds = ("raw_event",)
        return plan

    monkeypatch.setattr(memory, "plan_query", narrow)
    rid = mem.remember("Prod deploy password hint is bluebird", user_id="u")
    assert mem.find_ids("deploy password hint", user_id="u") == [rid]

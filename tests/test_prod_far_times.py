"""A time that memd stores (signed 64 bits) can be outside the years 1-9999
that a calendar date can show. One such record made every search that packed
or reranked it raise ValueError."""
import pytest

from memd import Memory
from memd.core.schema import MemoryRecord, Provenance, Scope, Source, TimeAxis
from memd.query.rerank import candidate_from_record

FAR = [253_402_300_800_000, 9 * 10**18, -(10**17)]   # year 10000, 2**63-ish, before year 1


@pytest.mark.parametrize("t_event", FAR)
@pytest.mark.parametrize("packing", ["flat", "sessions"])
def test_a_record_with_a_far_time_is_packed(tmp_path, t_event, packing):
    with_far = Memory(str(tmp_path / "d"))
    try:
        with_far.add("the canary deploy notes", user_id="u", t_event=t_event)
        res = with_far.search("canary deploy", user_id="u", packing=packing)
        assert "canary deploy notes" in res.packed_context
    finally:
        with_far.close()


@pytest.mark.parametrize("t_event", FAR)
def test_a_record_with_a_far_time_is_a_rerank_candidate(t_event):
    rec = MemoryRecord(id="r1", namespace="default", kind="raw_event", content="the canary deploy notes",
                       scope=Scope(user="u"), provenance=Provenance(source=Source.USER),
                       time=TimeAxis(t_event=t_event, t_ingested=0))
    assert candidate_from_record(rec)["text"] == "the canary deploy notes"

"""The time lane in a shared namespace.

It read only the newest rows of the whole namespace and applied the scope
filter afterwards: a quiet user in a busy namespace had no newest record, so
"what's the latest?" returned nothing.
"""
import time

from memd.core.schema import MemoryRecord, Scope
from memd.engine.memory import Memory
from memd.index.sqlite_index import IndexFilter, NamespaceIndex


def _rec(content, user, t, kind="raw_event"):
    r = MemoryRecord.create(namespace="n", kind=kind, content=content, scope=Scope(user=user))
    r.time.t_event = t
    return r


def test_the_time_lane_finds_a_quiet_user_in_a_busy_namespace(tmp_path):
    idx = NamespaceIndex(str(tmp_path / "x.sqlite"))
    try:
        now = int(time.time() * 1000)
        quiet = [_rec(f"quiet {i}", "a", now - 10 ** 7 - i) for i in range(3)]
        fact = _rec("quiet fact", "a", now - 2 * 10 ** 7, kind="fact")
        shared = _rec("for everyone", None, now - 3 * 10 ** 7)
        busy = [_rec(f"busy {i}", "b", now - i) for i in range(1000)]
        idx.upsert_batch([(r, None, "") for r in quiet + [fact, shared] + busy])
        idx.flush()

        def lane(limit=10, **kw):
            return [h.record.content for h in idx.search_time_lane(IndexFilter(**kw), limit=limit)]

        a = Scope(user="a")
        assert lane(scope=a) == ["quiet 0", "quiet 1", "quiet 2", "quiet fact", "for everyone"]
        assert lane(scope=a, limit=2) == ["quiet 0", "quiet 1"]
        assert lane(scope=a, kinds=("fact",)) == ["quiet fact"]
        assert lane(scope=a, exclude_ids=frozenset({quiet[0].id}), limit=2) == ["quiet 1", "quiet 2"]
        assert lane(scope=Scope(user="nobody")) == ["for everyone"]
        assert lane(scope=Scope(user="b"), limit=3) == ["busy 0", "busy 1", "busy 2"]
    finally:
        idx.close()


def test_whats_the_latest_in_a_shared_namespace(tmp_path):
    m = Memory(str(tmp_path / "d"), encrypt=False, config={"embedder": "hash", "reranker": "none"})
    try:
        now = int(time.time() * 1000)
        m.add_events([{"content": "the plumber comes on Friday", "user_id": "quiet", "t_event": now - 3_600_000}])
        m.add_events([{"content": f"busy note {i}", "user_id": "busy", "t_event": now - i} for i in range(1000)])
        m.flush()
        assert [i.content for i in m.search("what's the latest?", user_id="quiet").items] == \
            ["the plumber comes on Friday"]
    finally:
        m.close()

"""Hosted client: same API as embedded Memory, over REST."""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

from memd.core.limits import REST_MAX_QUERY_CHARS

if TYPE_CHECKING:
    from memd.core.schema import Source

_log = logging.getLogger(__name__)


class HostedError(RuntimeError):
    def __init__(self, status: int, message: str, code: str | None = None):
        super().__init__(f"[{status}] {message}")
        self.status = status
        self.code = code  # machine-readable ("not_found", "rate_limited", ...)


# how many unreadable WAL frames the server left out of an export
EXPORT_SKIPPED_HEADER = "X-Memd-Export-Skipped-Frames"
# read replicas: what a read accepts, and who served it
CONSISTENCY_HEADER = "X-Memd-Read-Consistency"
MAX_STALENESS_HEADER = "X-Memd-Max-Staleness-Ms"
SERVED_BY_HEADER = "X-Memd-Served-By"
REPLICA_SEQ_HEADER = "X-Memd-Replica-Seq"
REPLICA_AGE_HEADER = "X-Memd-Replica-Age-Ms"

# the fields of one event (the server's EventIn)
_EVENT_KEYS = frozenset({"content", "role", "session_id", "user_id", "agent_id", "org_id", "source",
                         "actor_id", "t_event", "kind", "meta"})


def _seg(value: Any) -> str:
    """`value` as ONE segment of a URL path. Unescaped, an id reached other
    routes: delete("../../victim") was DELETE /v1/ns/victim, the crypto-shred
    of a namespace. Escaping is not enough for dot segments - quote("..") is
    still "..", and a proxy may decode "..%2F.." and resolve it - so an id
    that holds one is refused."""
    s = str(value)
    if not s or any(part in (".", "..") for part in re.split(r"[/\\]", s)):
        raise ValueError(f"{s!r} cannot be a namespace, record id or session id: it is empty or "
                         "has a '.' or '..' path segment")
    return quote(s, safe="")


def _detail_text(detail: Any) -> str:
    """The error text. A 422's issues carry the rejected `input` - the user's
    own text, which must not get into the caller's logs - so only where and
    what is wrong is kept."""
    if not isinstance(detail, list):
        return str(detail)
    out = []
    for issue in detail:
        if not isinstance(issue, dict):
            continue
        where = ".".join(str(p) for p in issue.get("loc") or () if p != "body")
        what = str(issue.get("msg") or "invalid")
        out.append(f"{where}: {what}" if where else what)
    return "; ".join(out) or "validation error"


class HostedMemory:
    # the last export_jsonl()'s count of WAL frames left out (0: complete)
    last_export_skipped_frames = 0
    # who served the last search/get: {"served_by": "leader"|"replica",
    # "applied_seq", "age_ms"} (the replica's seq and age; None for the leader)
    last_read: dict | None = None
    consistency: str | None = None
    max_staleness_ms: int | None = None

    def __init__(self, api_key: str, base_url: str = "http://localhost:8700", namespace: str = "default",
                 transport: httpx.BaseTransport | None = None, *, consistency: str | None = None,
                 max_staleness_ms: int | None = None):
        """`consistency="eventual"` lets searches and gets be served by a read
        replica no staler than `max_staleness_ms` (the
        server's default bound when None); the default, "strong", reads the
        namespace's writer. Both can be given per call too."""
        if consistency not in (None, "strong", "eventual"):
            raise ValueError("consistency must be 'strong' or 'eventual'")
        self.consistency = consistency
        self.max_staleness_ms = max_staleness_ms
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.namespace = namespace
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
            transport=transport,  # injectable for tests (ASGITransport)
        )

    # -- writes -------------------------------------------------------
    # Every method names its keywords: a **kw that kept only the names it
    # knew turned a mistyped scope filter (user= for user_id=) into a read,
    # or a forget, over every user.
    def add(self, content: str, *, session_id: str | None = None, user_id: str | None = None,
            agent_id: str | None = None, org_id: str | None = None, role: str | None = None,
            kind: str | None = None, source: Source | str | None = None, actor_id: str | None = None,
            t_event: int | None = None, meta: dict[str, Any] | None = None,
            namespace: str | None = None) -> list[str]:
        return self.add_events([{
            "content": content, "role": role, "session_id": session_id, "user_id": user_id,
            "agent_id": agent_id, "org_id": org_id, "source": source, "actor_id": actor_id,
            "t_event": t_event, "kind": kind, "meta": meta}], namespace=namespace)

    def add_events(self, events: list[dict], *, namespace: str | None = None) -> list[str]:
        body = []
        for i, e in enumerate(events):
            unknown = sorted(set(e) - _EVENT_KEYS, key=str)
            if unknown:
                raise TypeError(f"events[{i}] has an unexpected key {unknown[0]!r}; "
                                f"expected a subset of {sorted(_EVENT_KEYS)}")
            body.append(self._set({**e, "content": e["content"], "source": self._src(e.get("source"))}))
        r = self._client.post(self._path(namespace, "events"), json={"events": body})
        self._raise(r)
        return r.json()["ids"]

    def remember(self, content: str, *, kind: str | None = None, entity_keys: list[str] | None = None,
                 session_id: str | None = None, user_id: str | None = None, agent_id: str | None = None,
                 org_id: str | None = None, source: Source | str | None = None,
                 actor_id: str | None = None, t_event: int | None = None, valid_from: int | None = None,
                 namespace: str | None = None) -> str:
        body = self._set({
            "content": content, "entity_keys": entity_keys or [], "kind": kind, "session_id": session_id,
            "user_id": user_id, "agent_id": agent_id, "org_id": org_id, "source": self._src(source),
            "actor_id": actor_id, "t_event": t_event, "valid_from": valid_from})
        r = self._client.post(self._path(namespace, "memories"), json=body)
        self._raise(r)
        return r.json()["id"]

    def observe(self, messages: list[dict], response: str, *, user_id: str | None = None,
                session_id: str | None = None, agent_id: str | None = None, org_id: str | None = None,
                namespace: str | None = None) -> list[str]:
        scope = {"session_id": session_id, "user_id": user_id, "agent_id": agent_id, "org_id": org_id}
        events = [{"content": str(m["content"]), "role": m.get("role", "user"), **scope}
                  for m in messages if isinstance(m, dict) and m.get("content")]
        events.append({"content": response, "role": "assistant", **scope})
        return self.add_events(events, namespace=namespace)

    # -- reads --------------------------------------------------------
    def search(self, query: str, *, user_id: str | None = None, session_id: str | None = None,
               agent_id: str | None = None, org_id: str | None = None, budget_tokens: int | None = None,
               as_of: int | None = None, kinds: list[str] | None = None,
               include_quarantined: bool | None = None, namespace: str | None = None,
               consistency: str | None = None, max_staleness_ms: int | None = None,
               packing: str | None = None) -> Any:
        from memd.engine.memory import SearchResult, SearchHit

        body = self._set({
            "query": query, "user_id": user_id, "session_id": session_id, "agent_id": agent_id,
            "org_id": org_id, "budget_tokens": budget_tokens, "as_of": as_of, "kinds": kinds,
            "include_quarantined": include_quarantined, "packing": packing})
        r = self._client.post(self._path(namespace, "search"), json=body,
                              **self._read_headers(consistency, max_staleness_ms))
        self._raise(r)
        info = self._note_read(r)
        d = r.json()
        return SearchResult(
            packed_context=d["packed_context"],
            items=[SearchHit(**i) for i in d["items"]],
            tokens_used=d["tokens_used"],
            budget=d["budget"],
            truncated=d["truncated"],
            query_class=d["query_class"],
            latency_ms=d["latency_ms"],
            served_by=info["served_by"],
            replica_seq=info["applied_seq"],
            replica_age_ms=info["age_ms"],
        )

    def pack(self, messages: list[dict], *, user_id: str | None = None, session_id: str | None = None,
             agent_id: str | None = None, org_id: str | None = None, budget_tokens: int | None = None,
             as_of: int | None = None, kinds: list[str] | None = None,
             include_quarantined: bool | None = None, namespace: str | None = None,
             consistency: str | None = None, max_staleness_ms: int | None = None,
             packing: str | None = None) -> list[dict]:
        """The messages, with the packed memory context for the last user
        message as one system message. Only the first REST_MAX_QUERY_CHARS
        characters of that message are the search query; the messages
        themselves are never cut."""
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if not last_user:
            return messages
        res = self.search(str(last_user)[:REST_MAX_QUERY_CHARS], user_id=user_id, session_id=session_id,
                          agent_id=agent_id, org_id=org_id, budget_tokens=budget_tokens, as_of=as_of,
                          kinds=kinds, include_quarantined=include_quarantined, namespace=namespace,
                          consistency=consistency, max_staleness_ms=max_staleness_ms, packing=packing)
        if not res.items:
            return messages
        out = list(messages)
        insert_at = 0
        for i, m in enumerate(out):
            if m.get("role") == "system":
                insert_at = i + 1
            else:
                break
        out.insert(insert_at, {"role": "system", "content": res.packed_context})
        return out

    def get(self, record_id: str, *, history: bool = False, include_deleted: bool = False,
            namespace: str | None = None, consistency: str | None = None,
            max_staleness_ms: int | None = None) -> dict | None:
        params = {"history": str(history).lower()}
        if include_deleted:  # admin keys only (403 otherwise)
            params["include_deleted"] = "true"
        r = self._client.get(self._path(namespace, "memories", record_id), params=params,
                             **self._read_headers(consistency, max_staleness_ms))
        if r.status_code == 404:
            self._note_read(r)
            return None
        self._raise(r)
        self._note_read(r)
        return r.json()

    # -- lifecycle ----------------------------------------------------
    def delete(self, record_id: str, *, hard: bool = False, namespace: str | None = None) -> bool:
        r = self._client.delete(self._path(namespace, "memories", record_id),
                                params={"hard": str(hard).lower()})
        if r.status_code == 404:
            return False
        self._raise(r)
        return True

    def close_session(self, session_id: str, *, user_id: str | None = None,
                      namespace: str | None = None) -> dict:
        """`user_id` is accepted for the embedded signature, but the REST
        route has no field for it: the server closes the whole session. A
        key pinned to a user closes only that user's part."""
        r = self._client.post(self._path(namespace, "sessions", session_id, "close"))
        self._raise(r)
        return r.json()

    def stats(self, *, namespace: str | None = None) -> dict:
        r = self._client.get(self._path(namespace, "stats"))
        self._raise(r)
        return r.json()

    def export_jsonl(self, *, namespace: str | None = None) -> bytes:
        """The namespace's NDJSON export. An unreadable WAL frame on the
        server is left out of it, not refused: last_export_skipped_frames
        says how many (the X-Memd-Export-Skipped-Frames header; 0 when the
        export is complete), and a warning is logged when it is not 0."""
        r = self._client.post(self._path(namespace, "export"))
        self._raise(r)
        try:
            n = int(r.headers.get(EXPORT_SKIPPED_HEADER) or 0)
        except ValueError:
            n = 0
        self.last_export_skipped_frames = n
        if n:
            _log.warning("memd export of namespace %r is incomplete: the server left out %d "
                         "unreadable WAL frame(s) (its audit entry and log say where)",
                         namespace or self.namespace, n)
        return r.content

    def status(self, *, namespace: str | None = None) -> dict:
        """The server's status: every namespace the key may see. `namespace`
        does not narrow it (accepted because every method takes it)."""
        r = self._client.get("/v1/status")
        self._raise(r)
        return r.json()

    def compact(self, force: bool = False, *, namespace: str | None = None) -> dict:
        r = self._client.post(self._path(namespace, "compact"), params={"force": str(force).lower()})
        self._raise(r)
        return r.json()

    def destroy_namespace(self, namespace: str | None = None) -> bool:
        # only None means the client's own namespace: an empty name (an unset
        # variable, say) must not shred it
        ns = self.namespace if namespace is None else namespace
        r = self._client.delete(f"/v1/ns/{_seg(ns)}")
        if r.status_code == 404:
            return False
        self._raise(r)
        return True

    # -- destructive query flows (parity with embedded / MCP memory_forget)
    def find_ids(self, query: str, *, user_id: str | None = None, session_id: str | None = None,
                 agent_id: str | None = None, org_id: str | None = None, as_of: int | None = None,
                 kinds: list[str] | None = None, namespace: str | None = None) -> list[str]:
        body = self._set({
            "query": query, "user_id": user_id, "session_id": session_id, "agent_id": agent_id,
            "org_id": org_id, "as_of": as_of, "kinds": kinds})
        r = self._client.post(self._path(namespace, "find_ids"), json=body)
        self._raise(r)
        return r.json()["ids"]

    def forget(self, query: str, *, confirm: bool = False, user_id: str | None = None,
               session_id: str | None = None, agent_id: str | None = None, org_id: str | None = None,
               as_of: int | None = None, kinds: list[str] | None = None, fingerprint: str | None = None,
               namespace: str | None = None) -> Any:
        """Without confirm: returns the preview dict (what WOULD be deleted).
        With confirm=True: executes and returns the deleted id list."""
        body = self._set({
            "query": query, "confirm": confirm, "user_id": user_id, "session_id": session_id,
            "agent_id": agent_id, "org_id": org_id, "as_of": as_of, "kinds": kinds,
            "fingerprint": fingerprint})
        r = self._client.post(self._path(namespace, "forget"), json=body)
        self._raise(r)
        d = r.json()
        return d["deleted"] if confirm else d

    # -- helpers ------------------------------------------------------
    @staticmethod
    def _set(fields: dict[str, Any]) -> dict[str, Any]:
        """The fields that are set: None means "the server's default"."""
        return {k: v for k, v in fields.items() if v is not None}

    def _path(self, namespace: str | None, *segments: str) -> str:
        return "/v1/ns/" + "/".join(_seg(s) for s in (namespace or self.namespace, *segments))

    @staticmethod
    def _src(v):
        """Trust tiers arrive as Source enums from embedded-parity callers;
        the REST contract speaks their lowercase names."""
        from memd.core.schema import Source

        return v.name.lower() if isinstance(v, Source) else v

    def _read_headers(self, consistency: str | None, max_staleness_ms: int | None) -> dict:
        """{"headers": ...} for a read's request, or {} when it asks nothing
        (a strong read with no bound sends no header)."""
        consistency = consistency or self.consistency
        if consistency not in (None, "strong", "eventual"):
            raise ValueError("consistency must be 'strong' or 'eventual'")
        out = {}
        if consistency:
            out[CONSISTENCY_HEADER] = consistency
        ms = self.max_staleness_ms if max_staleness_ms is None else max_staleness_ms
        if ms is not None:
            out[MAX_STALENESS_HEADER] = str(int(ms))
        return {"headers": out} if out else {}

    def _note_read(self, r: httpx.Response) -> dict:
        def num(h):
            v = r.headers.get(h)
            try:
                return int(v) if v is not None else None
            except ValueError:
                return None

        served = r.headers.get(SERVED_BY_HEADER) or "leader"
        info = {"served_by": served,
                "applied_seq": num(REPLICA_SEQ_HEADER) if served == "replica" else None,
                "age_ms": num(REPLICA_AGE_HEADER) if served == "replica" else None}
        self.last_read = info
        return info

    @staticmethod
    def _raise(r: httpx.Response) -> None:
        if 200 <= r.status_code < 300:
            return
        code = None
        if 300 <= r.status_code < 400:
            # not followed: a redirected delete was reported as done
            raise HostedError(r.status_code, "unexpected redirect; nothing was done "
                              "(is base_url the server's own URL, with the right scheme?)")
        try:
            body = r.json()
            detail, code = body.get("detail", r.text), body.get("code")
        except Exception:
            detail = r.text
        raise HostedError(r.status_code, _detail_text(detail), code)

    def close(self) -> None:
        self._client.close()

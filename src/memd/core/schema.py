"""memd.core.schema - the memory record model.

A memory is an immutable, provenance-carrying, bitemporal record.
Two lanes share one schema: raw events (verbatim capture) and derived
records (facts, links, procedures, summaries, pins).
"""
from __future__ import annotations

import json
import math
import operator
import os
import secrets
import time as _time
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# ULID: 48-bit ms timestamp + 80 random bits, Crockford base32, sortable.

_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_B32_PAIRS = [a + b for a in _B32 for b in _B32]


def ulid_new(ts_ms: int | None = None) -> str:
    if ts_ms is None:
        ts_ms = int(_time.time() * 1000)
    val = (ts_ms & 0xFFFFFFFFFFFF) << 80
    val |= int.from_bytes(secrets.token_bytes(10), "big")
    return "".join([_B32_PAIRS[(val >> shift) & 0x3FF] for shift in range(120, -10, -10)])


def ulid_ts_ms(u: str) -> int:
    v = 0
    for c in u[:10]:
        v = (v << 5) | _B32.index(c)
    return v


def now_ms() -> int:
    return int(_time.time() * 1000)


# ---------------------------------------------------------------------------
# What a record may hold. The log is JSON and takes any value; the index is
# SQLite, whose integers have 64 bits and which binds no list or dict. A value
# that only the log could take was durable and then failed every replay, so
# each write path checks with these before it logs anything.

INT64_MIN, INT64_MAX = -2 ** 63, 2 ** 63 - 1


def bindable(value: Any) -> bool:
    """Whether the index can store `value` in a text column: a string, a
    number of at most 64 bits, or nothing. For what a log holds already; a
    caller's id has the narrower require_bindable()."""
    if isinstance(value, int):
        return INT64_MIN <= value <= INT64_MAX
    return value is None or isinstance(value, (str, float))


def require_bindable(value: Any, field: str) -> None:
    """Raise ValueError unless `value` may be an id (user_id, session_id,
    actor_id, ...). Integers pass: applications use integer user ids. A
    boolean or a float does not: False and 0.0 read as "no id", which made a
    record that every user's search found."""
    if isinstance(value, (bool, float)) or not bindable(value):
        what = "an integer of more than 64 bits" if type(value) is int else type(value).__name__
        raise ValueError(f"field {field!r} must be a string (or an integer of at most 64 bits), not {what}")


def id_text(value: Any) -> Any:
    """An integer id as text; anything else unchanged. Applications use
    integer user ids. The index holds ids as text, so a record written for
    user 7 was found with "7" but not with 7."""
    if isinstance(value, int) and not isinstance(value, bool) and bindable(value):
        return str(value)
    return value


def is_time(value: Any) -> bool:
    """A time as the index holds it: integer ms in signed 64 bits."""
    return isinstance(value, int) and INT64_MIN <= value <= INT64_MAX


def parse_time(value: Any, field: str) -> int | None:
    """A caller's time (Unix ms) as an integer, None for None. A float or
    the text of an integer is converted; anything else - an ISO date, NaN, a
    value past signed 64 bits - is a ValueError that names the field."""
    if value is None:
        return None
    try:
        out = int(value) if isinstance(value, (str, float)) else operator.index(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"field {field!r} must be a time in integer milliseconds since the Unix "
                         f"epoch, not {str(value)[:40]!r}") from None
    if not is_time(out):
        raise ValueError(f"field {field!r} is out of range: a time is integer milliseconds in "
                         "signed 64 bits")
    return out


def _logged_time(value: Any) -> Any:
    """A time read back from a log or an export. One that no longer converts
    is kept as it is: raising here made the whole frame unreadable, and the
    namespace could not open. The index leaves such a record out."""
    if isinstance(value, str) or (isinstance(value, float) and math.isfinite(value)):
        try:
            return int(value)
        except ValueError:
            return value
    return value


# ---------------------------------------------------------------------------
# Trust tiers: user > agent > tool > web > import.


class Source(IntEnum):
    USER = 5
    AGENT = 4
    TOOL = 3
    WEB = 2
    IMPORT = 1

    @classmethod
    def parse(cls, v: Any) -> "Source":
        if isinstance(v, cls):
            return v
        s = str(v).strip().upper()
        try:
            return cls[s]
        except KeyError:
            raise ValueError(f"unknown source {v!r}; expected one of {[m.name for m in cls]}")


class Kind:
    RAW_EVENT = "raw_event"
    FACT = "fact"
    LINK = "link"
    PROCEDURE = "procedure"
    SUMMARY = "summary"
    PIN = "pin"
    ALL = (RAW_EVENT, FACT, LINK, PROCEDURE, SUMMARY, PIN)


class LinkType:
    SAME_ENTITY = "same_entity"
    CAUSED_BY = "caused_by"
    REFERS_TO = "refers_to"
    FOLLOWS = "follows"


# ---------------------------------------------------------------------------
# Scope: hierarchical tenancy inside a namespace. A query at scope S sees
# records whose scope is S or an ancestor of S (session -> user -> agent -> org).


@dataclass(frozen=True)
class Scope:
    org: str | None = None
    agent: str | None = None
    user: str | None = None
    session: str | None = None

    def __post_init__(self) -> None:
        for v in (self.org, self.agent, self.user, self.session):
            if v is not None and type(v) is not str:
                break
        else:
            return   # (every write makes a scope: nearly always here)
        for f in ("org", "agent", "user", "session"):
            object.__setattr__(self, f, id_text(getattr(self, f)))   # (frozen)

    def normalized(self) -> "Scope":
        return self

    def contains(self, other: "Scope") -> bool:
        """True if `other` (a record's scope) is visible from `self` (the query
        scope). A record binds only the components it sets; the query must
        match those or leave them unconstrained. So a session query sees its
        session + ancestors; a user query sees all that user's sessions.

        `session` is the exception, and it is a security-relevant one. The
        symmetric "either side unset means match" rule treated an UNSET user
        on the record as "belongs to everyone", so a record captured with only
        a session id - `add(content, session_id=...)` with no user_id, the most
        natural way an agent logs a turn before it knows who it is talking to -
        was returned to EVERY other user's scoped query in the namespace.
        Reproduced: a record written under session s_bob came back from
        `search(..., user_id="alice")`.

        Session is the narrowest level in the hierarchy, so binding it can only
        ever restrict. A record bound to a session is therefore visible to that
        session, or - when the record also names its owning user - to that
        user. It is never visible to a different user, and never to a query
        that names no one.
        """
        for f in ("org", "agent", "user"):
            mine = getattr(self, f)
            theirs = getattr(other, f)
            if mine is not None and theirs is not None and mine != theirs:
                return False
        # session narrows, as it always did: a query naming a session does
        # not see a different session's records
        if (self.session is not None and other.session is not None
                and self.session != other.session):
            return False
        # ...and a session-bound record that names NO owning user is private
        # to that session. This is the half that was missing: such a record
        # was treated as belonging to everyone.
        if other.session is not None and other.user is None:
            if (self.session != other.session
                    and (self.user is not None or self.session is not None)):
                # An entirely unconstrained query (embedded single-user mode,
                # admin sweeps) still sees everything - it asserts no
                # restriction rather than claiming an identity.
                return False
        return True

    def is_within(self, ancestor: "Scope") -> bool:
        return ancestor.contains(self)

    def to_dict(self) -> dict[str, str]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Scope":
        d = d or {}
        return cls(org=d.get("org"), agent=d.get("agent"), user=d.get("user"), session=d.get("session"))


# ---------------------------------------------------------------------------
# Provenance & time.


@dataclass
class ExtractorInfo:
    model: str
    prompt_version: str

    def to_dict(self) -> dict:
        return {"model": self.model, "prompt_version": self.prompt_version}

    @classmethod
    def from_dict(cls, d: dict | None) -> "ExtractorInfo | None":
        if not d:
            return None
        return cls(model=d.get("model", ""), prompt_version=d.get("prompt_version", ""))


@dataclass
class Provenance:
    source: Source
    actor_id: str | None = None
    session_id: str | None = None
    lineage: list[str] = field(default_factory=list)  # record ids this was derived from
    extractor: ExtractorInfo | None = None

    def __post_init__(self) -> None:
        for v in (self.actor_id, self.session_id):
            if v is not None and type(v) is not str:
                self.actor_id, self.session_id = id_text(self.actor_id), id_text(self.session_id)
                return

    def to_dict(self) -> dict:
        return {
            "source": self.source.name.lower(),
            "actor_id": self.actor_id,
            "session_id": self.session_id,
            "lineage": list(self.lineage),
            "extractor": self.extractor.to_dict() if self.extractor else None,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "Provenance":
        d = d or {}
        ex = ExtractorInfo.from_dict(d.get("extractor"))
        lineage = d.get("lineage") or []
        src = d.get("source", "import")
        return cls(
            source=src if isinstance(src, Source) else Source.parse(src),
            actor_id=d.get("actor_id"),
            session_id=d.get("session_id"),
            lineage=[str(x) for x in lineage],
            extractor=ex,
        )


@dataclass
class TimeAxis:
    t_event: int  # when it happened / is true about the world
    t_ingested: int  # when we learned it
    valid_from: int | None = None  # fact validity window start
    invalidated_at: int | None = None  # fact validity window end (supersedence)
    superseded_by: str | None = None  # id of replacing record

    def to_dict(self) -> dict:
        return {
            "t_event": self.t_event,
            "t_ingested": self.t_ingested,
            "valid_from": self.valid_from,
            "invalidated_at": self.invalidated_at,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "TimeAxis":
        d = d or {}
        now = now_ms()
        return cls(
            t_event=_logged_time(d.get("t_event", now)),
            t_ingested=int(d.get("t_ingested", now)),
            valid_from=_logged_time(d.get("valid_from")),
            invalidated_at=_logged_time(d.get("invalidated_at")),
            superseded_by=d.get("superseded_by"),
        )


# ---------------------------------------------------------------------------
# The record itself.


@dataclass
class MemoryRecord:
    id: str
    namespace: str
    kind: str
    content: str
    scope: Scope
    provenance: Provenance
    time: TimeAxis
    entity_keys: list[str] = field(default_factory=list)
    embedding_version: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    deleted: bool = False  # tombstone flag (read path filters synchronously)

    @staticmethod
    def create(
        namespace: str,
        kind: str,
        content: str,
        scope: Scope | None = None,
        source: Source | str = Source.USER,
        actor_id: str | None = None,
        session_id: str | None = None,
        lineage: Sequence[str] = (),
        extractor: ExtractorInfo | None = None,
        entity_keys: Sequence[str] = (),
        t_event: int | None = None,
        valid_from: int | None = None,
        embedding_version: str | None = None,
        meta: dict[str, Any] | None = None,
        record_id: str | None = None,
    ) -> "MemoryRecord":
        now = now_ms()
        t_event = parse_time(t_event, "t_event")
        prov = Provenance(
            source=source if isinstance(source, Source) else Source.parse(source),
            actor_id=actor_id,
            session_id=session_id,
            lineage=list(lineage),
            extractor=extractor,
        )
        ta = TimeAxis(t_event=t_event if t_event is not None else now, t_ingested=now,
                      valid_from=parse_time(valid_from, "valid_from"))
        return MemoryRecord(
            id=record_id or ulid_new(now),
            namespace=namespace,
            kind=kind,
            content=content,
            scope=scope or Scope(),
            provenance=prov,
            time=ta,
            entity_keys=list(entity_keys),
            embedding_version=embedding_version,
            meta=meta or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "namespace": self.namespace,
            "kind": self.kind,
            "content": self.content,
            "scope": self.scope.to_dict(),
            "provenance": self.provenance.to_dict(),
            "time": self.time.to_dict(),
            "entity_keys": list(self.entity_keys),
            "embedding_version": self.embedding_version,
            "meta": self.meta,
            "deleted": self.deleted,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemoryRecord":
        rid, meta = d["id"], d.get("meta") or {}
        if not isinstance(rid, str):
            rid = json.dumps(rid)   # every fold keys on the id: it must hash
        if not isinstance(meta, dict):
            # add(meta=[...]) reached the log once; the readers expect a dict
            meta = {"not_an_object": meta}
        return cls(
            id=rid,
            namespace=d["namespace"],
            kind=d["kind"],
            content=d["content"],
            scope=Scope.from_dict(d.get("scope")),
            provenance=Provenance.from_dict(d.get("provenance")),
            time=TimeAxis.from_dict(d.get("time")),
            entity_keys=list(d.get("entity_keys") or []),
            embedding_version=d.get("embedding_version"),
            meta=dict(meta),
            deleted=bool(d.get("deleted", False)),
        )

    def with_tombstone(self, at_ms: int | None = None) -> "MemoryRecord":
        return replace(self, deleted=True, time=replace(self.time, invalidated_at=at_ms or now_ms()))

    @property
    def trust(self) -> int:
        return int(self.provenance.source)


# json.dumps(..., separators=...) builds this encoder again for every record
_COMPACT = json.JSONEncoder(separators=(",", ":"))


def records_to_jsonl(records: Iterable[MemoryRecord]) -> bytes:
    return ("\n".join([_COMPACT.encode(r.to_dict()) for r in records]) + "\n").encode()


def records_from_jsonl(data: bytes) -> list[MemoryRecord]:
    out = []
    for line in data.decode().splitlines():
        line = line.strip()
        if line:
            out.append(MemoryRecord.from_dict(json.loads(line)))
    return out

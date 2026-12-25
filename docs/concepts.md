# Concepts

## Records

Everything memd stores is a **record** (`memd.MemoryRecord`): its content, a
kind, a scope, its provenance (source tier, actor, session, lineage) and two
time axes. The log is append-only: a delete or a supersedence is a separate
operation recorded after the record, never an edit of it.

| field | meaning |
|---|---|
| `t_event` | when it happened (defaults to the write time) |
| `t_ingested` | when memd learned it |
| `valid_from` | from when a fact holds (unset: always) |
| `invalidated_at`, `superseded_by` | set when a newer fact replaces it |

## Namespaces

A **namespace** is the unit of isolation. Each one has its own log, segments
and manifest, its own index and its own audit ledger. It also has its own
data key, so you can crypto-shred it on its own. Each API key belongs to one
namespace.

```python
mem = Memory("./data", namespace="acme")      # the facade's default namespace
mem.add("...", namespace="globex")            # every method takes namespace=
```

Names match `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`; memd reserves
`_`-prefixed names. A namespace has **one writer at a time**: a file lock on a local
root, a lease object on an `s3://` root. Another process that uses the namespace
forwards its writes to that writer ([several processes on one data
root](operations.md#several-processes-on-one-data-root)). That is also the rule
to scale: spread namespaces across processes, never processes across one
namespace. See [multi-node](operations.md#multi-node): read replicas that
follow the writer of a namespace can also serve its reads.

## Scopes

Inside a namespace a record carries a **scope**: any of `org`, `agent`,
`user`, `session`. A query names the scope it speaks for
(`search(..., user_id="u1")`) and sees records whose scope matches what both
sides set:

- a user query sees all of that user's sessions plus records that name no
  user;
- a session query sees its session and its ancestors, never another session;
- a record bound to a session **and no user** is private to that session:
  another user's query never returns it;
- a query that names no one (embedded single-user use, admin sweeps) sees
  everything.

You can pin a REST key to one user (`memd key create --pin-user u1`). Then
the key's requests apply only to that user. memd refuses a request that names
another user (403), unless the key also has the override capability. Over
REST, an empty user id is an error (422). It does not mean "all users". It
also refuses an export (403), because an export contains the records of all
users.

## Kinds and lanes of writing

| kind | written by | |
|---|---|---|
| `raw_event` | `add`, `add_events`, `observe` | the **raw lane**: what the speakers said, verbatim. The durable record. |
| `fact` | `remember`, `close_session` | the **fact lane**: explicit saves, and facts extracted from a session's raw turns |
| `procedure`, `summary`, `pin`, `link` | any write, with `kind=` | the other kinds; search can filter on them (`kinds=[...]`) |

memd acknowledges a write after it appends the write durably to the
namespace's log:
no LLM or embedding call is on the write path. Embedding happens in the
background; a record is searchable by bm25 as soon as the call returns.

**Sessions.** `close_session(session_id)` is the session boundary. The raw
turns go through the extractor (pattern-based by default, an LLM with
`MEMD_EXTRACTION_API_KEY`). memd then consolidates the facts against what it
already knows, and the log rotates into a segment. You can run extraction
again because memd keeps the raw lane.

The pattern extractor prefers no fact to a wrong fact. It keeps "always" and
"never" in a rule. It ignores a question, and a job that you negate, wish for
or had in the past. "always" and "never" make a rule only at the start of a
sentence or clause (also after "and", "but", "just" or "ok"), or after words
such as "please", "we", "I need you to", "try to" and "the team should".
Thus, "tests never pass on CI" and "I always forget my keys" give no fact.
A negated clause before a dash or a bracket does not hide the rule: "Don't use
npm - always use pnpm" gives "always use pnpm".
"never X" replaces "always X", also with "anymore" or "since March" at the
end. It reads a name only if the name starts with a capital
letter: "my name is anna" gives no fact. The raw turn is always searchable.

The LLM extractor sees each turn's speaker and time, so it attributes
each fact to the speaker who said it. memd never retries a call that fails
(provider error, timeout, an empty, cut-off, oversized or malformed reply).
That chunk's turns go through the pattern extractor instead, and
`close_session` returns `extraction_errors` and `raw_failed`. The options:

{% include-markdown "../README-engine.md" start="### Extraction options (`Memory(config={...})` or the env var)" end="- **What the model sees.**" %}

memd 0.5.2 and older versions stored rules without "always" and "never", and
used other entity keys for rules, tools, long preferences and the test and run
commands. When the user states such a fact again, or changes it, the new fact
supersedes the old one. memd reads the old turn to make sure that it is the
same rule or purpose. An old rule that nobody states again does not change:
"policy: deploy on Fridays" can come from "Never deploy on Fridays".

**Supersedence.** memd consolidates a fact written on an entity key
(`remember(..., entity_keys=["user.editor"])`) against the current facts on
that key for the same org, agent and user. A different statement supersedes
the old one, also when only one word, or the case of one word, is different.
The case of the first word does not count. These rules apply:

- `t_event` decides which statement is newer, not the order of the writes. If
  you import an old conversation after a newer one, the newer value stays
  current, and memd keeps the old value in the history. If the times are
  equal, the last write wins. A `t_event` in the future counts as the time of
  the write, so you can correct a planned date before that date.
- You can write an old fact with more than one entity key after newer facts.
  The newer facts supersede it only if they hold all its keys. If not, the old
  fact also stays current, because it can be the only fact on one of its keys.
- Content from the `web` and `import` tiers does not supersede a fact from the
  `user` or `agent` tier. The two facts stay current, and the packed context
  fences the untrusted one. The next update from a trusted source supersedes
  the two.
- All facts of a session get the lowest tier of the session. If a
  session contains a web page, a fact from a user turn still supersedes an
  older fact. memd fences the new fact as `web`. This applies to the pattern
  extractor only. A fact from an agent turn or from the LLM extractor does not
  supersede a user or agent fact of another session.
- `close_session` drops a fact that repeats the current statement. If a more
  trusted source repeats it, memd keeps the new fact. `remember` always
  writes a record, and one of the two records then supersedes the other.
- If `close_session` fails before it supersedes the old facts, close the
  session again to complete it.
- Two facts that come from the same turn do not supersede each other.

memd invalidates the old version, but does not delete it.
`get(id, history=True)` walks the chain, and
`search(as_of=ms)` asks what was valid at a past time. A fact with
`valid_from` holds from then on; one without holds from the start. Searches
without `as_of` see only current facts. A fact without an entity key
supersedes nothing, and no other fact supersedes it. `close_session` drops
such a fact if 85% of its words are the same as those of a current one.

## Provenance and trust

Every record has a **source tier**: `user` (5) > `agent` (4) > `tool` (3) >
`web` (2) > `import` (1). Packed context tags each item with its source. It
fences content from lower tiers as data, and never puts it in instruction
position. memd caps an explicit `remember` inside a session at the lowest
tier that session has seen (taint). This way, a session that read a web page
cannot launder it into a `user`-tier fact. The taint belongs to one session
in one namespace. It stays after a restart and after a hard delete of the
page, and `close_session` ends it. memd keeps the taint in the local index.
Sometimes memd must build the index again from the log: after the loss of the
cache, or on a new node without a snapshot. Then it reads the taint only from
the `raw_event` records that remain. It does not count content that you added
with a different `kind`, or that a purge removed.
memd **quarantines** bursts of
writes and repeated near-identical content. It stores them, but keeps them
out of search until the quarantine expires (unless the search asks for
`include_quarantined`). memd counts these writes for each namespace, so the
writes of one tenant do not change the counts of a different tenant.

## Retrieval: planner, lanes, fusion, packing

`search()` runs a rules-based planner (no reflection loop), then a fan-out
over **lanes**, fused by reciprocal rank fusion:

| lane | what it ranks | notes |
|---|---|---|
| **bm25** | lexical match, SQLite FTS5 | `memd-engine[fast]` adds a tantivy accelerator; FTS5 stays the source of truth |
| **entity** | records whose entity keys match terms of the query | |
| **time** | the newest records | only for queries with recency intent ("latest", "yesterday") |
| **vector** | embedding similarity | an exact scan by default; with `memd-engine[ann]`, a usearch HNSW sidecar from `ann_min_vectors` (20,000) vectors on. Not fused with the hash embedder (`fuse_vector`) |

The bm25 lane also finds **CJK text** (Chinese, Japanese, Korean). It
splits a run of CJK characters into terms of two characters (bigrams), and
it splits the query the same way. Thus "東京タワー" finds
"東京タワーに行きました". A query of one CJK character finds only a run of
one character. The lane also folds the width and the case of text that is
not ASCII: "москва" finds "Москва", and "Google" finds "Ｇｏｏｇｌｅ".
A vowel sign or a tone mark is part of its word ("दिल्ली" is one term).

A query word with **punctuation** in it is a phrase. An email address, a
file path, a version or a URL finds the records that have its parts in the
same sequence. It does not find a record that has only some of the parts.
It also finds the parts written as one word: "Ph.D." finds "PhD".

The same rule applies to `find_ids` and `forget()`. With the hash embedder,
a vector alone is not enough for a delete. The record must also have the
words of the query in the same sequence. With a real embedder, a record with
a very similar meaning can match without these words. An entity key can also
match. Thus examine the result of `find_ids` before you delete.

An optional **reranker** reorders the top 30 of the bm25 lane (plus the
vector lane with a real embedder). The reranker is Jev with a TypeSafe key,
or a local cross-encoder. A failed or slow judgement keeps the fused order.
memd then filters the result for validity (current, or `as_of`) and dedupes
it by lineage. Then it **packs** the result into `budget_tokens` (default 12,000):
`SearchResult.packed_context`, ready to put in a prompt. The default layout
uses session excerpts with dates. Each hit comes with the turns around it, a fact
shows under the turn that it came from, and the oldest session comes first.
`packing="flat"` gives one provenance-tagged element for each hit, in a
prefix-stable order. See [Packing and the budget](#packing-and-the-budget).

Every derived structure (the SQLite index, the tantivy index, the usearch
sidecar, the vectors) is rebuildable from the log by contract. The log and
segments in the object store are the source of truth.

The options, with their defaults:

{% include-markdown "../README-engine.md" start="### Retrieval options (`Memory(config={...})` or the env var)" end="- **Reranker.**" %}

## Packing and the budget

{% include-markdown "../README-engine.md" start="### Packing and the budget" end="## Ops" %}

## Storage and compaction

For each namespace, the object store holds a framed **WAL** and ops log,
immutable **segments**, and a **manifest** that names them. The object store
is a local directory or an S3-compatible bucket. The log rotates into a segment at a session
close or when it grows past its size or frame limit. **Compaction** folds
the segments, the log and the ops into one segment: it applies tombstones
and supersedence and physically purges hard-deleted records. It runs on a
maintenance thread, off the write path, and on demand with
`compact(force=True)`.

## Deleting: soft, hard, forget, shred

| call | effect |
|---|---|
| `delete(id)` | tombstone: gone from reads and search at once |
| `delete(id, hard=True)` | also scheduled for **physical purge** from every file, within a deadline (`hard_delete_deadline_ms`, default 72 h), enforced by compaction |
| `forget(query, ...)` | delete by query. `find_ids` resolves *every* match (no packing budget), and `forget(..., expected=forget_fingerprint(ids))` deletes only if the match set is still the one previewed |
| `destroy_namespace()` | crypto-shred: memd destroys the namespace's data key and removes its objects |

The namespace's hash-chained **audit log** records deletes and forgets, and
a delete always works, whatever a hosted plan's state.

## Key custody

By default, memd encrypts data at rest with per-namespace data keys (envelope
encryption). A **key provider** holds the root key that wraps them:
`local` (a file under the local directory, the default), `aws-kms` or
`vault-transit`. Custody **fails closed**: if memd cannot find the data key of a
namespace, or the key is wrong, it raises `KeyCustodyError` and changes nothing. memd
never reads such a namespace as empty and never compacts it away. How to move to a different
provider, how to rotate keys, and what crypto-shred means with a shared KMS key:
[Operations](operations.md#key-custody), [Security](security.md).

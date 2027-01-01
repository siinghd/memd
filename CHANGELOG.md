# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This changelog is the technical record of the project. Each fix tells what was
wrong and how it showed. It also gives the numbers before and after, when they exist.

## [Unreleased]

## [0.6.0] - 2027-01-01

The TypeScript SDK is 0.3.0.

This release corrects data loss, security and correctness defects. The data
loss and the open failures also occur in 0.5.2, so we recommend that you
upgrade.

**Before you upgrade, read these points:**

- Make sure that your backups contain records. `memd export` ignored
  `MEMD_DATA` and could write an empty file with exit code 0.
- If you changed `MEMD_ADMIN_KEY` in the past, the old key continued to
  work. It stops at the first start of this version. In a cluster, set the
  same key on all nodes.
- If you revoked a key in a cluster with `MEMD_STATE_DIR`, revoke it again.
- A key pinned to one user cannot export a namespace.
- A second `Memory` on the same path in one process forwards to the first
  one. A `Memory` from before a fork raises an error in the child.
- A write raises `OSError` if its fsync fails. A call after `close()` raises
  `NamespaceClosedError`.
- The first open changes the index to schema version 4.
- Over REST, an empty `user_id`, `session_id`, `agent_id` or `org_id` is a
  422, also on writes. Leave the field out if there is no value.
- 0.5.2 stored rules without "always" and "never". Thus "policy: deploy on
  Fridays" can come from "Never deploy on Fridays". The upgrade does not
  change stored facts. When the user states the rule again, or you close its
  session again, the correct rule replaces the old one. If not, look for
  facts that start with "policy: " without "always" or "never", and delete
  the wrong ones.
- The entries below mark each other change in behaviour.

### Security
- **The cluster router could destroy a namespace when a client deleted a
  record id.** `DELETE /v1/ns/acme/memories/..` at a node that did not hold
  the namespace became `DELETE /v1/ns/acme`, the crypto-shred, because the
  HTTP client of the router resolved the `..`. It needed a key with the
  override capability or the operator key. 0.5.2 has the same defect. Now
  each server refuses (404) a path with a `.` or `..` segment, also in the
  encoded form. The router does not send a request if its HTTP client
  changed the path.
- **A node refuses a routing header that does not verify (behaviour
  change).** A node ignored an `X-Memd-Route` header with a bad signature
  and served the request as a direct one. Now it answers 403 with the code
  `bad_route_header`. All nodes must have the same `MEMD_CLUSTER_SECRET`. To
  change the secret, stop all nodes first.
- **An empty scope id over REST is an error (behaviour change).** With a key
  that is not pinned, `user_id: ""` meant "all users". Thus a search read
  the memories of all users, and a confirmed `forget` deleted them. Now an
  empty `user_id`, `session_id`, `agent_id` or `org_id` causes a 422 on
  every route, also on writes. Leave the field out, or send `null`, to set
  no scope. The embedded `Memory` does not change.
- **A key pinned to an empty user is refused (behaviour change).** `memd key
  create --pin-user ""` made a key that was not pinned. Now the command
  fails, and a key of that type from an earlier version gets 403. `memd key
  migrate --hosted` skips such a key and prints its id. Create a new key.
- **A replaced `MEMD_ADMIN_KEY` stops working (behaviour change).** Each
  server start wrote the operator key to `keys.toml.json` under a new id,
  and the next start loaded all of them. Thus an old key kept full access to
  every namespace after the operator changed or removed it, and `memd key
  revoke` removed only one of its records. memd now keeps this key in memory
  only. A server start removes the records of earlier versions, and no load
  honours them. Keys from `memd key create` do not change, also a `*` key
  with the name `admin`. The operator key is no longer in `memd key list`,
  and its id in the audit log is `admin`. In a cluster, set the same key on
  every node: during a node-by-node change, nodes refuse (401) the key of
  the others. Hosted mode did not have this defect.
- **A key pinned to one user cannot export the namespace (behaviour
  change).** `POST /v1/ns/{ns}/export` ignored the pin and returned the
  records of all users. It now answers 403, unless the key also has the
  override capability.
- **The 8 MiB body limit also applies to chunked requests.** The server
  looked only at `Content-Length`, and it read the body before it checked
  the key. One request of 300 MiB without a key increased the memory of the
  process from 85 to 693 MiB. The server now counts the bytes that it reads
  and answers 413 at the limit (peak in the same probe: 96 MiB).
- **A large body without a key stops the server for less time.** The checks
  of a JSON body ran on the event loop before the key check. One request
  with 8 MiB of small values stopped all routes, `/health` included, for 2.7
  to 4.5 seconds. memd now checks a body in one pass and parses a body
  larger than 64 KiB on a thread (1.0 to 1.3 seconds in the same probe on a
  loaded machine).
- **Failed authentications no longer lock out valid keys that share the
  address (behaviour change).** After 30 failures from one address, each
  request from it got 429, also with a valid key. Behind a proxy that is not
  on loopback, one anonymous client could block all tenants. memd now checks
  the key first. Missing and bad keys still get 429, and so does the
  operator key, because a person chose it and it can be guessable. A valid
  request does not end the block.
- memd logs one warning when `X-Forwarded-For` comes from a peer that is not
  trusted. The docs now tell how to set `FORWARDED_ALLOW_IPS` for a proxy
  that is not on loopback.

### Added
- **`memd rebuild-index`.** It builds the search index of a namespace again
  from the log and the segments, and then embeds the records again. Before,
  only `rebuild_index()` in Python did this. Stop the process that holds the
  namespace first.
- **`memd --version`.**
- **The bm25 lane finds CJK text.** FTS5 (`porter ascii`) and tantivy
  indexed an unspaced run of Chinese, Japanese or Korean characters as one
  token. Thus only that exact run found it: "東京タワー" did not find
  "東京タワーに行きました", and "Google" did not find "我在Google工作". Now
  both backends index a CJK run as its terms of two characters (bigrams), as
  Lucene's CJKAnalyzer does. A run of one character is one term. The query
  gets the same terms, and CJK punctuation separates them. Text that is all
  ASCII gets the same terms as before. In a store of such text, the bm25
  scores do not change, and the eval gate gives the same results.
  - Both backends and the hash embedder fold the width of text first
    (NFKC): "Google" finds "Ｇｏｏｇｌｅ", and "カタカナ" finds "ｶﾀｶﾅ". NFKC
    also composes decomposed text: "café" finds "cafe" with U+0301.
  - Both backends give the same result set for a query, except in two
    cases. These are all the differences that we know:
    - A word can hold a character that is not ASCII and not a letter, a
      digit or a mark (’, € or a byte order mark). tantivy splits the word
      at that character, but FTS5 does not. Thus only tantivy finds
      "Alice’s" for the query "alice".
    - A phrase query can cross a plain word and a folded word. Then only
      tantivy finds it, because FTS5 holds the two parts in different
      columns. Thus only tantivy finds "COVID 19疫情" for "covid-19".

    Past the size limit (see below), tantivy keeps only the terms that FTS5
    holds, so this limit makes no difference. The bm25 scores of the two
    backends are not the same.
  - FTS5 reads the bigrams and the folded words (see Fixed) from a new
    column of the record row, `records.folded`. The column is NULL when the
    text has no word to fold. The column also holds the ASCII parts that
    "-" or "_" joins to such a word. Thus FTS5 finds "COVID-19疫情" for the
    query "COVID-19". These ASCII parts are in both columns, so they count
    two times in bm25 ("covid" in "COVID-19疫情"). A hard delete removes the
    column with the row, and the purge scrub removes its terms from the
    file.
  - The folded terms of a record are at most 4 times its size (NFKC can
    expand one character to 18). On a synthetic corpus of 10,000 short CJK
    records, the index file grew from 12.8 MB to 18.6 MB. The column added
    3.1 MB and the fts index 2.8 MB. On 10,000 synthetic Russian and German
    records, it grew from 12.5 MB to 13.9 MB. A store of all-ASCII text gets
    no larger.
  - bm25 in FTS5 counts the length of a record over the two columns. Thus,
    in a store with folded text, the average length is larger and all
    scores change a little. A record with CJK text is also longer than
    before: a CJK run counts as its bigrams, as in tantivy. In a test
    corpus, the record "deploy notes: 東京タワー rollout canary" fell from
    rank 1 to rank 4 for the query "canary rollout".
  - A query keeps at most 64 of the terms that it gets from folded words.
    memd selects them evenly over the query. Before, a CJK query of 50,000
    characters had 50,000 terms and took 26 s. Now it takes 58 ms on 10,000
    records. A query keeps all of its ASCII terms, as before.
  - The index schema is now version 4. The first open of an older store
    fills the column and rebuilds the fts table, in one write transaction.
    This took 0.5 s for 10,000 CJK records, 2.5 s for 50,000 CJK records and
    0.3 s for 50,000 English records. If two or more processes open the
    same older file at the same time, one migrates it and the others wait.
    memd rebuilds a tantivy index of an older version in the background.
  - An older version of memd can open a version-4 index, and it writes NULL
    into the column. At the next open, memd fills the column for the rows
    that the older version added. If the older version changed a record
    that was already there, the folded terms of that record can be out of
    date. To correct this, run `memd rebuild-index`.
  - The hash embedder is now `hash-ngram-384-v3`. It reads the words of
    all scripts and the CJK bigrams. Before, it read only the ASCII words
    (`[a-z0-9]+`). Thus text in Cyrillic, Greek, Arabic, Hebrew, Devanagari
    or CJK got a zero vector. For text that is all ASCII, the vectors are
    the same as before, byte for byte. memd embeds the stored hash vectors
    again when it opens a store, because the name changed.
  - The near-duplicate check and the repeated-content quarantine also read
    the words of all scripts and the bigrams. The excerpt window reads the
    bigrams. Before, two CJK facts that had one Latin word in common were
    near-duplicates. Also, all writes in a script that is not Latin, from a
    source with low trust, went into the same bucket. Thus memd quarantined
    the sixth one.
  - Limit: a query of one CJK character finds only a run of one character
    ("猫" finds "猫、犬", but not "猫が好き").

### Fixed

#### Storage and durability

- **A failed manifest write could delete all segments of a namespace.** If
  the manifest write failed during a compaction (for example, a full disk)
  and the namespace then closed, memd deleted the segments that the manifest
  on disk still used. Now memd deletes nothing until a manifest commit
  succeeds.
- **A purge that failed once could leave the deleted text on disk.** If the
  manifest write or a delete failed during the compaction that purges a hard
  delete, the next compaction did not know the old segment. The text stayed
  on disk until a restart, but the purge was reported as done. Now the purge
  stays due until a later compaction deletes the old segments.
- **Writes after a partial log write could be lost.** After a short write (a
  full disk), memd appended the next frames after the broken frame. The next
  open removed them, or refused to open the namespace. Now memd cuts the
  partial frame off the log. If it cannot, it accepts no more writes until
  it can.
- **A write was acknowledged although its fsync failed.** This includes an
  fsync that fails while a rotate or a compaction closes the log. *Behaviour
  change:* the call now raises `OSError`. The result of that write is
  unknown: reads can serve it, but a crash can lose it. memd moves the log
  into a new segment before it accepts the next write. New metric:
  `memd_wal_sync_failures_total`.
- **A full disk during an open kept the namespace locked.** The process
  reported the namespace as busy until it was restarted. Now memd releases
  the lock.
- **A failed manifest write at a close kept the lock and the open files.**
  Other processes could not open the namespace. *Behaviour change:*
  `close()` now releases everything and then raises the error. No
  acknowledged write is lost, because the next open reads the log.
- **A missing segment was skipped with no signal.** The next compaction
  dropped its reference, and memd then deleted the file after you restored
  it. Now memd logs a warning, counts it
  (`memd_storage_parse_errors_total{detail="missing"}`) and keeps the
  reference. A restored segment is served after the next open or compaction.
  *Behaviour change:* the reference, and the deletes that apply to the
  segment, stay until you restore the segment or call the new method
  `drop_missing_segments()` on the namespace store.
- **An export without a damaged or missing segment looked complete.**
  *Behaviour change:* `skipped_frames`, `last_export_skipped_frames`, the
  audit entry and the `X-Memd-Export-Skipped-Frames` header now also count
  these segments. The entry of a segment has its path as `log`, `0` as `at`,
  and `damaged` or `missing` as `fault`.
- **Memd ignored the objects that S3 refused to delete.** A purge or a
  crypto-shred reported success while the data, or the wrapped key, stayed
  readable. Now memd tries transient errors again and raises an error for
  the others. *Behaviour change:* with a role that does not have the
  `s3:DeleteObject` permission, compactions and purges now fail with an
  error.
- **A power cut could make a namespace unreadable or lose acknowledged
  writes.** After a power cut, a log file can have its full length with zeros
  in some disk sectors. memd then dropped the whole log or refused to open
  the namespace. Now memd removes only the writes that no fsync covered, and
  logs a warning with their size. If an fsync covered the zeros, they are
  damage, and memd still refuses the open. New metric:
  `memd_wal_torn_writes_total`. `SECURITY.md` tells what a power cut can do.
- **A power cut could remove a new log or the keys of a new data root.** memd
  did not fsync the directory of a new log, namespace or data root, or of
  `keys/`. Now it does this before it acknowledges the first write.
- **A power cut could undo an acknowledged delete.** This was possible during
  a compaction, and after `destroy_namespace`. Now both are durable. A power
  cut also no longer leaves an unacknowledged `delete_many` half applied,
  with one exception that `SECURITY.md` describes.
- **A damaged local index stopped the open.** Now memd deletes the index and
  builds it again from the log and the segments. It also removes index
  records that the log does not hold. New metric:
  `memd_index_cache_corrupt_total`.
- **After a power cut, search could miss records permanently.** The state
  file of the tantivy index could be newer than the index. Now memd finds
  this and builds the tantivy index again.
- **A power cut could break the audit chain permanently.** Now memd removes a
  torn last entry before it writes the next one. A rotation no longer
  overwrites a sealed segment, and memd ignores a pruned segment that comes
  back. In a local store, each new audit entry has a new field, `synced`: the
  size of the ledger that was already safe on the disk. Older versions can
  read these entries.
- **An audit flush that failed broke the hash chain permanently.** A full disk
  can cause this. Now memd keeps the entries while the ledger is open, and
  writes them with a later flush. While the store stays broken, at most 4096
  entries wait for each ledger (or `audit_flush_every`, if that is more).
  Then memd drops the newest entries. `memd_audit_entries_dropped_total`
  counts each entry that memd drops, also when a namespace closes first.
- **`verify()` was true for an audit ledger that somebody emptied** before its
  first rotation. Now it is false.
- **Lost audit state hid audit entries.** Without its state file, 0.5.2
  numbered its audit segments from 0 again and did not read older entries.
  Now memd reads all the segments and writes a warning, and `verify()`
  returns false.
- **A rotation of the audit ledger that stopped or failed lost entries.** After
  a crash or a store error during a rotation, memd did not find the newest
  sealed segment, and the next rotation wrote over it. `verify()` could still
  be true. A prune that did not finish could also delete a segment from the
  middle of the ledger. Now memd finds each segment in the store (also on
  S3), completes the rotation, and prunes the segments in order.
- **`verify()` did not report entries that somebody removed from the end of
  the audit ledger.** Now it is false if the ledger is shorter than its state
  file says. If the state file is also gone or changed, memd cannot see the
  loss.
- **Audit entries were missing after you turned on encryption** for a
  namespace with a plaintext ledger. Now `read()` returns all entries.
  `verify()` stays false for such a ledger, because a plaintext entry in an
  encrypted namespace has no key behind it.
- **One damaged length in a log removed all the writes behind it.** Each
  entry of the WAL and of the log of deletes starts with its length. If a
  damaged length led past the end of the WAL, memd took all that followed for
  a torn write and cut it off, without an error. In a test, one damaged length
  removed 6 of 8 records. A rotate or a compaction deleted these entries, an
  export did not include them, and an open with the wrong key could empty the
  WAL. A damaged length in the log of deletes undid that delete, with only a
  warning. Now memd looks for the next entry that it can read. The open, the
  rotate and the compaction refuse, change nothing, and name exactly the bytes
  that are damaged. An export leaves out only these bytes and reports them. A
  read replica also refuses. memd still cuts off a write that a power cut or a
  killed process tore, and a read replica reads up to such a write.
- **An overwritten first sector of the last write was taken for a torn write.**
  After a killed session, memd then cut the write off, or all the deletes in a
  short log of deletes, without an error. In a log of deletes from 0.5.2 or
  earlier, an overwritten sector undid the deletes in it. A torn write keeps
  its first bytes. Now memd looks at them, and refuses to open such a log.
- **One flipped bit in a plaintext log of deletes could undo a delete**, or
  stop the open with only `KeyError: 'id'`. Now memd refuses a delete without
  the fields that it needs, and names the bytes.
- **A damaged log that starts with the character `{` was not reported.** The
  oldest versions wrote a log as one block that starts with this character.
  The rest of a damaged delete can start with it too. memd then took the full
  log of deletes for that format, and undid the deletes, or the open failed.
  The migration of a damaged log in the old format could also delete it, or
  undo its delete. Now memd refuses to open such a log and changes nothing.
- **A log that lost its end was not reported.** If a log was shorter than at
  the last clean close (for example, a partial copy), memd cut the rest off
  as a torn write. Search and export then disagreed. Now memd refuses the
  open if a part of a frame is left at the end. If whole frames are gone,
  memd logs a warning and rebuilds the local index from the log.
- **An index rebuild that stopped left an empty index.** Search then found
  nothing until the next rebuild. Now the next open completes the rebuild.
- **An empty `forward.secret` prevented each later open.** A crash or a power
  cut could leave such a file. memd also used a file of zero bytes as the
  secret. Now memd creates the file whole, and replaces a file that has no
  secret in it. A new empty file `forward.secret.lock` stays in the data
  directory.
- **Two `Memory` objects on one path in one process lost acknowledged
  writes.** *Behaviour change:* the second object now forwards its calls to
  the first one, as a second process does. With `forwarding="off"`, it
  raises `NamespaceBusyError`. Code that opened one `StorageEngine`
  namespace two times in one process must close the first one.
- **An open `Memory` continued to write after its data directory was
  deleted.** It acknowledged writes to a deleted log file, or wrote into a
  new directory at the same path. *Behaviour change:* a write through it can
  now raise `LeaseLostError` one time, and memd does not apply that write.
  The next call opens the namespace again. A new `Memory` on the new
  directory works immediately.
- **A forked child process became a second writer.** Records were lost, and
  `flush()` and `close()` could hang. *Behaviour change:* a `Memory` that
  was opened before the fork now raises `ForkedProcessError` in the child.
  Open a new `Memory` in the child.

#### Engine

- **`actor_id=0` is stored as the actor "0".** `add`, `add_events` and
  `remember` accepted the integer 0 but stored the default actor (for
  example `user:5` or `explicit`). The audit entries of `add` and `remember`
  had the same defect. An empty `actor_id` still gives the default actor.
- **Two `Memory` objects of one process that open the same S3 namespace at
  the same time cannot both become its writer.** The lease names the
  process, so the second one could read the lease of the first one as its
  own. Now the second one is refused, as for any other holder.
- **`close_session` and `session_raw_count` with `user_id=0` use only the
  rows of user 0 and the rows without a user.** Before, they used the rows
  of all users in the session, so facts of other users were extracted.
  **Behaviour change:** `user_id=""` in these two calls now selects only the
  rows without a user, as in `search`. Before, it selected all users.
- **A boolean or a float as an id raises `ValueError` in every call.**
  `False` and `0.0` were stored as a record without an owner, which the
  searches of all users found. In `search`, `find_ids` and `forget`,
  `user_id=True` matched the records of user "1".
- **A Ctrl-C while `close()` releases the namespace lock no longer keeps the
  lock.** Call `close()` again to complete it.
- **A 0.5.2 index with a time that is not a time no longer makes searches
  fail.** 0.5.2 put, for example, `t_event="2024-01-01"` in the index. After
  an upgrade, each search that found this row raised an error until you ran
  `memd rebuild-index`. Now the first open removes such rows from the index,
  logs an error that names the records, and counts them in
  `memd_replay_records_skipped_total{reason="time_out_of_range"}`. The log
  and the export keep the records. memd also checks the rows that an older
  version adds after a downgrade.
- **A read from a replica opens it again if it was closed in the meantime.**
  memd closes a replica that is idle, or when the table of replicas is full.
  If this occurred between the lookup and the read, `search`, `get` and
  `find_ids` raised `RuntimeError`. Now the read opens the replica again, at
  most three times.
- **One bad time or id could block a namespace permanently.** memd wrote a
  record with, for example, `t_event = 2**63`, an ISO date as a time, a list
  as an id, or a `meta` that is not an object to the log before the index
  refused it. Each later open read the record again and failed. Now `add`,
  `add_events`, `remember`, `delete` and the storage append refuse such
  values with a `ValueError` that names the field, before the log. A
  namespace that already holds such a record opens again: memd skips the
  record, logs a warning and counts it in
  `memd_replay_records_skipped_total` (label `reason`: `lone_surrogate`,
  `time_out_of_range` or `unindexable_value`). A logged `meta` that is not
  an object is indexed under the key `not_an_object`. **Behaviour change:**
  times must be integers (ms, 64 bits). memd converts floats and integer
  text, and refuses ISO dates and NaN. A record id must be a string, so
  `delete(None)` raises `ValueError`.
- **A `meta` with a bad `quarantine_expires` stopped compaction and export
  permanently.** memd accepted, for example, `meta={"quarantine_expires":
  "x"}`. After that, each compaction and export of the namespace raised
  `TypeError`, and hard-deleted text stayed on disk. Now memd ignores such a
  value in the log, thus compaction, export and purge work again.
  **Behaviour change:** a write with a `quarantine_expires` that is not an
  integer time raises `ValueError`.
- **A bad `as_of` raised `OverflowError` or `TypeError`.** Now `search`,
  `find_ids` and `forget` raise a `ValueError` that names the field.
- **Parallel `remember()` calls with the same entity key left more than one
  current fact.** Each call read the old facts before the others wrote. Now
  one call at a time in each namespace reads, writes and supersedes. The
  facts of `close_session` use the same lock. **Behaviour change:** parallel
  `remember()` calls with entity keys in one namespace no longer share an
  fsync, thus they are slower. Writes without entity keys do not change.
- **A cached search could be out of date.** It could show a superseded fact,
  miss a record whose vector arrived later, or hide a fact after its
  `valid_from` time came. Now each of these events makes the cached result
  invalid. **Behaviour change:** a search immediately after a write can miss
  the cache one more time, when the vector arrives.
- **A call after `Memory.close()` opened the namespace again** and kept its
  lock until the process ended, so other processes could not write.
  **Behaviour change:** such a call raises `NamespaceClosedError`. `close()`
  waits for the calls that are in progress (at most `embed_close_drain_s`,
  30 s).
- **An error in `Memory.close()` kept the namespace lock.** One step that
  failed (for example, because the disk was full) stopped all later steps.
  Now `close()` does the other steps, releases the namespace and then raises
  the first error. If Ctrl-C interrupts `close()`, call it again: it does
  the steps that remain. A second `close()` from a different thread waits
  for the first. After a complete close, `close()` does nothing.
- **A `Memory()` constructor that raised kept the namespace lock and its
  threads.** Now memd checks the configuration before it opens the
  namespace, and releases everything after an error.
- **Idle forwarding connections could keep a new process out.** They filled
  the limit of 256 connections although no call ran. Now a caller closes an
  idle connection after 60 s and the holder after 90 s (before: 600 s). At
  the limit, the connection that was idle longest gives its place to a new
  caller (`memd_forward_idle_evictions_total`).
- **Security: session taint is now per namespace and survives a restart.**
  The key was only the session id. Thus a tenant with the same session name
  could lower or remove the taint of a different tenant, and a restart
  removed all taint. Then a session that had read a web page could write
  `user`-tier facts. Now memd keeps the taint in the local index, for all
  record kinds, also after a hard delete of the page. `close_session` still
  ends the taint. Limit: if memd builds the index again from the log (a lost
  cache, or a new node without a snapshot), it reads the taint only from the
  `raw_event` records that remain. In that case, the old taint of a closed
  session applies again.
- **Security: quarantine counts are now per namespace.** The writes of one
  tenant could put the records of a different tenant in quarantine and hide
  them from search. Now they cannot, and a flood in one namespace cannot
  remove the counts of another.
- **Integer ids work in every call, and user 0 is a user.** memd stored an
  integer `user_id` as text. Thus `search(user_id=7)` found nothing, and
  only `search(user_id="7")` found the records. A record of user 0 (or agent
  0, org 0) was stored with no owner, so the searches of all other users
  found it. Now memd changes integer ids to text when it writes and when it
  searches. An id of another type (a list, a
  boolean, a float) causes a `ValueError` in writes, searches and
  `close_session`. Records that an older version stored for id 0
  keep no owner.
- **A time outside the years 1 to 9999 no longer fails a search.** One such
  record made each search with `packing="flat"` that found it raise
  `ValueError`. The reranker had the same defect. Now memd shows the date as
  "unknown".

#### Server

- **A record id with a slash can be read and deleted over REST.** The server
  answered 404 for such an id, thus `get()` returned `None` and `delete()`
  returned `False` for a record that was there. A session id with a line
  break can be closed again. A path with one more slash after the id
  (`/memories/<id>/`) still finds the record; the server now answers it
  directly and does not send a redirect. To address an id that ends with a
  slash, send that slash as `%2F`, as the SDKs do.
- **A cluster node on an IPv6 address gives its peers a correct URL.** The
  default URL had no brackets, and the other nodes answered 500 for each
  namespace of that node. **Behaviour change:** a node does not start if its
  advertise URL is not valid (this includes a port that is not in 1 to
  65535), or if `MEMD_HOST` is empty and there is no `--advertise`. If a
  node of an earlier version registered such a URL, the other nodes answer
  503.
- **The MCP tool `memory_forget` deletes by id.** It used an id as a text
  query and deleted nothing.
- **A cut export no longer looks complete (behaviour change).** When an
  export failed after its start, the server ended the body normally, and the
  client got a short 200. This occurred on a single server, on a server that
  forwards to another process, and in the cluster router when the owner node
  died. The connection now closes before the end of the body, and the client
  gets a protocol error. New metrics: `memd_http_truncated_responses_total`
  and `memd_router_truncated_responses_total`.
- **`NaN` and infinite numbers are refused (behaviour change).** memd
  acknowledged an event with such a number in `meta` (also `1e999`), but a
  get of that record answered 400, and its export line was not valid JSON.
  REST now answers 400 and names the field, and the library raises
  `ValueError`. Get (REST) and export give `null` for a number that an
  earlier version stored.
- **A time outside signed 64 bits gets 422.** `as_of` on search, `find_ids`
  and `forget` gave a 500. The limit also applies to `t_event` and
  `valid_from`.
- **Slow session closes no longer stop the server.** About 40 closes that
  waited for a slow LLM used all threads, and no other route answered,
  `/health` included. Closes now have 40 threads of their own, and `/health`
  needs no thread.

#### SDKs and command line

- **`memd export` names the records that an import will refuse.** A store of
  an earlier version can hold records that `memd import memd` refuses, and
  the export did not tell you. Now it prints a warning with their number,
  ids and reasons. The exit code stays 0.
- **`memd import memd` restores a link whose target is an integer.** It
  changes the integer to text. Before, one such record stopped the full
  import.
- **Security: a record id could destroy a namespace (Python and TypeScript
  SDK).** The clients did not keep an id in its part of the URL. With an
  admin key or a `--scope-override` key, `delete("../../victim")` in Python
  and `delete("..")` in both SDKs became `DELETE /v1/ns/...`, the
  crypto-shred of a full namespace, and returned `True`. Now the clients
  escape each id. An id or a namespace that is empty, or that has a `.` or
  `..` path segment, causes a `ValueError` (Python) or a `TypeError`
  (TypeScript), and the client sends no request.
  - **Behaviour change:** `HostedMemory.destroy_namespace("")` is an error.
    Before, it destroyed the default namespace of the client.
  - **Behaviour change:** in Python, a redirect is a `HostedError`. Before,
    a redirected delete returned `True`, but nothing was deleted.
- **A session id with `/`, `#` or `?` could not be closed over HTTP.**
  `close_session("slack/C1/99")` returned 404, thus memd never extracted the
  facts of that session. Now the SDKs escape the id, and the server accepts
  a session id that contains slashes.
- **`HostedMemory` ignored unknown keyword arguments.** With `user="bob"`
  and not `user_id="bob"`, `search` read the memories of all users, and
  `forget(..., confirm=True)` deleted them. **Behaviour change:** each
  method now has explicit parameters, and an unknown keyword causes a
  `TypeError` before any request. This includes the parameters that only the
  embedded `Memory` has (`actor`, `rerank`, `extract_limit`). `add_events`
  refuses an unknown key in an event.
- **`HostedMemory.pack()` failed with a 422 when the last user message had
  more than 10,000 characters.** Now the client uses the first 10,000
  characters as the search query. It does not change the messages.
- **A 422 `HostedError` contained the text of the user.** Thus the text
  could get into logs. Now the message gives only the field and the reason.
- **`memd export` could write an empty backup and report success.**
  `export`, `import`, `reindex` and `status` ignored `MEMD_DATA` and used
  `./memd-data`. The documented backup command wrote 0 bytes, returned exit
  code 0 and made a new data directory. An import put the records in the
  wrong store. Now these commands use `MEMD_DATA`. **Make sure that your
  existing backups contain records.**
  - **Behaviour change:** `export`, `reindex` and `status` return exit code
    1 if the data root or the namespace does not exist, and they create
    nothing. If `MEMD_DATA` is set but your data is in `./memd-data`, give
    `--data ./memd-data`.
  - `memd export --out` replaces the file only when the export is complete,
    thus a failed export keeps the previous backup. The directory of the
    file must be writable. If something kills an export, a hidden `.tmp`
    file can stay in that directory. It does not stop the next export, but
    it contains memory data: delete it.
  - `memd export` gives a warning if unreadable log frames were left out,
    or if an import will refuse a record.
- **`memd key` and `memd org` ignored `MEMD_STATE_DIR`.** In a cluster, the
  server refused a new key with 401. `memd key revoke` printed "not found",
  and the key stayed valid. Now these commands use `--data`, then
  `MEMD_STATE_DIR`, then `MEMD_DATA`, as the server does. For an `s3://`
  root without `MEMD_STATE_DIR`, they give a warning that names the local
  directory. **If you revoked a key in a cluster with an older version, do
  it again.** Delete the local directory named `s3:` if an older version
  made one.
- **`memd import mem0` lost the agent and the session of a memory.** It read
  `agent_id`, `run_id` and `org_id` only from `metadata`, but mem0 can put
  them at the top level of a row. Thus a memory of one agent was visible to
  all agents. Now the import reads the top level first, and then `metadata`.
  It changes an integer id to a string. Memories that an older version
  imported keep the wide scope. The original values are in
  `meta.raw_import`. To correct them, import again into a new namespace,
  because an import makes new ids.
- **`memd import` checks all records before it writes.** If memd cannot
  store one record of the file, the command gives the number of that record
  and the reason, returns exit code 1 and imports nothing.
- **Common CLI mistakes printed a Python traceback.** A missing file, a file
  that is not JSON, a path that is not writable, a bad namespace name and a
  namespace that another process holds now give one line on stderr and exit
  code 1.

#### Search, text and facts

- **A hard delete could hide other records from search.** It removed the index
  entries of its entity keys, although other records had the same keys, also
  records of other users. The upgrade repairs the index of an existing store.
  It also repairs it if you go back to 0.5.2 and then upgrade again.
- **An update replaces a fact that 0.5.2 stored under an old key.** The keys
  of rules, tools, long preferences and the test and run commands changed in
  this release. Thus the new fact did not find the old one, and both stayed
  current: "policy: deploy on Fridays" (0.5.2 lost the "never") beside
  "policy: never deploy on Fridays". Now `close_session` also looks under
  the old key. It reads the old raw turn, and supersedes the old fact only
  if it is the same rule, purpose or command. An unrelated fact on the same
  old key stays. If the old turn is deleted, the text of a rule or
  preference decides, and an old tool or test command fact stays.
- **More instructions with "always" and "never" give a rule.** "But never
  touch the billing module", "Just always use pnpm", "I need you to never
  use emojis", "I'd like you to always use TypeScript", "Try to always write
  tests", "It is important to never log tokens", "The team should always
  rebase" and "If unsure then always ask me" gave no fact. "and", "but",
  "just", "ok" and "yes" count only at the start of a sentence.
- **Some remarks no longer become a rule.** "I don't want you to always ask
  me first" stored the rule "always ask me first", and "We do not (yet)
  always deploy on Fridays" stored "always deploy on Fridays". "I also never
  eat lunch", "Tests also never pass on CI" and "When I push the build then
  always fails" became rules too.
- **Words such as "anymore" and "since March" are not part of a key.**
  "Never deploy with make anymore" now replaces "Always deploy with make".
  The key of a tool also ends before a second tool: "We use Slack for alerts
  and PagerDuty for on-call" has the key `tool.alerts`, and the fact keeps
  the full text. The second tool must start with a capital letter and have
  the same preposition ("for" or "to") as the first, or come after "we use".
- **The pattern extractor uses less CPU.** 200 turns of 60 words without a
  fact took 41 ms in 0.5.2 and take 10 ms now. `close_session` with 100 chat
  turns takes about 15 ms of CPU (0.5.2: about 16 ms).
- **A word keeps its vowel signs and tone marks.** The word class did not
  include combining marks. Thus "दिल्ली" was two terms of one letter, and
  vocalised Arabic, Hebrew and Thai words were cut in the same way.
  `forget("दिल्ली")` deleted all records that had one of these letters. An
  update that changed only a mark ("मीना" to "मोनी") was a near-duplicate,
  and the old fact stayed live. The entity keys `user.दिन` and `user.दान`
  were both `user.द_न`. Now a mark is part of its word in the two bm25
  backends, the hash embedder, the dedup checks, the entity keys and the
  entity lane. memd ignores zero width joiners and variation selectors in a
  word. Limit: a run of Thai, Lao, Khmer or Burmese text without spaces is
  one term.
- **A long run of combining marks no longer stops the process.** The NFKC
  fold sorted such a run in quadratic time and held the GIL. One write of
  120 KB stopped all threads for 4 to 11 s. Now memd keeps at most 30 marks
  in a run when it makes the terms, and the time is linear. The stored text
  does not change.
- **Search and `forget()` find an email address, a path, a version, an IP
  address or a URL.** The query removed the punctuation in a word and joined
  the parts ("token.py" became "tokenpy"). A record that has the word with
  its punctuation does not have that term. Thus
  `forget("jane.doe@example.com")` deleted nothing. Now such a word is a
  phrase of its parts, on FTS5 and tantivy. The joined word stays as a
  second term: "Ph.D." finds "Ph.D." and "PhD", and "$50,000" finds "50,000"
  and "50000".
  - **Behaviour change:** `find_ids` and `forget()` now match records for
    these queries. "doe@example.com" also matches "jane.doe@example.com",
    because its parts are there in the same sequence.
  - **Behaviour change:** memd does not join two digits across punctuation:
    "1.2.3" does not find "123", and "7/22" does not find "722". There are
    two exceptions: a comma that groups digits, and a time ("9:30" finds
    "930"). A word of more than 64 characters, and a contraction with ’ll,
    ’d or ’re, also has no joined term.
  - **Behaviour change:** a possessive finds the word with and without the
    ’s. The query drops a contraction ("don't"), a stopword with ’s
    ("that's") and stopwords with punctuation between them ("and/or"),
    unless that word is the full query. A phrase uses at most the first 64
    words.
  - The terms of a query without punctuation in its words do not change,
    apart from text with combining marks (see above).
- **With the hash embedder, a similar vector alone no longer deletes a
  record.** `find_ids` and `forget()` accepted a cosine of 0.35 or more as
  evidence. Two different words can have the same hash position, and a short
  record with some parts of an address had a high cosine. Thus
  `forget("10.42.7.19")` also deleted "server 10.42.7.20", and a one-word
  query could delete an unrelated short record.
  - **Behaviour change:** without a bm25 or entity match, the record must
    now also have the words of the query in the same sequence. Real
    embedders do not change.
- **The time lane finds the newest records of a quiet user.** The lane read
  only the newest rows of the full namespace, and applied the scope filter
  after that. When other users wrote about 640 newer records, "what's the
  latest?" returned nothing. Now one more query, with the filter in SQL,
  completes the lane. This query reads all live rows (about 60 to 140 ms at
  150,000 records on a loaded host). It runs only when the usual window is
  too short.
- **A second process waits when another process migrates the index.** The
  first lock at open used a timeout of 5 s. On a busy host, the open failed
  with "database is locked". Now it uses the timeout of the migration.
- **The pattern extractor no longer reverses or invents facts.** It dropped
  "always" and "never", so "Never deploy on Fridays" became the fact
  "policy: deploy on Fridays". "I no longer work at X", "I used to work at
  X" and "I would love to work at X" became "works at X". Now a rule keeps
  its "always" or "never". Negated, past, wished or doubted jobs, negated
  values ("my editor is not vim"), questions and "if" clauses give no fact.
  The raw turn stays searchable.
- **"always" and "never" make a rule only where a rule can start.** "Tests
  never pass on CI" became a policy. **Behaviour change:** only the start of
  a clause, or words such as "please", "let's", "we", "you must" and "make
  sure to", can come before a rule. "I always ..." gives no policy.
- **"Call me tomorrow" no longer replaces the name of the user.** The name
  patterns ignored case. Now a name must start with a capital letter, and
  words such as "Tomorrow" or "Monday" are not names. **Behaviour change:**
  "my name is anna" gives no fact.
- **"I work at home" and "My editor is now Emacs" no longer store a wrong
  value.** They gave the employer "home" and the editor "now", and replaced
  the correct fact. Now "now", "currently" and "still" are not part of a
  value, and words such as "home", "night" and "free" are not an employer.
  "I am working at X" and "I'm working at X" give an employer.
- **Two different rules no longer replace each other.** The key of a rule
  was its first verb, so "Never run migrations by hand" superseded "Always
  run the linter". **Behaviour change:** the key is now the text of the rule
  without "always" or "never" (`policy.run_the_linter_before_a_commit`), so
  "never X" still replaces "always X". Long preference keys and rule keys
  end with a hash. A tool key uses the full purpose, without words such as
  "now" or "instead of X" at the end. "The test command is ..." and "the run
  command is ..." use `repo.test_cmd` and `repo.run_cmd`, not
  `repo.build_cmd`.
- **The pattern extractor does not cut a value at a dot inside it.**
  "python3.12 build.py" was stored as "python3".
- **A long turn, or a long run of spaces, no longer blocks
  `close_session`.** "we use" and 4,000 spaces took about 40 seconds. Now
  the time is linear in the length of the turn. **Behaviour change:** more
  than one space in a value becomes one space.
- **A small change in a long statement is now an update.** On one entity
  key, a statement that shared 85% of its words with the current one was
  dropped as a duplicate by `close_session`, or stayed current together with
  it after `remember`. Now only the same words in the same order are a
  repeat, and all other statements supersede the current one. This also
  applies between two turns of one session. A change of case ("make -C" to
  "make -c") is an update, but the case of the first word does not count.
  The 85% rule stays for facts without an entity key. **Behaviour change:**
  when `remember` repeats a statement, one of the two records supersedes the
  other, so one fact is current.
- **`t_event` decides which fact is newer, not the order of the writes.** An
  old conversation that you imported after a newer one made the old value
  current. **Behaviour change:** the newer value now stays current, and memd
  stores the old one as superseded, with a link in the history. The id that
  `remember` returns can thus be the id of a record that is not current.
  With equal times, the last write wins. A `t_event` in the future counts as
  the time of the write, so a later write can correct a planned date. If an
  old fact has more than one entity key, newer facts supersede it only if
  they hold all its keys. If not, the old fact also stays current.
- **Web and imported content does not replace what the user or the agent
  said.** One web page that said "I live in Moscow" removed the user's "I
  live in Lisbon" from current search. **Behaviour change:** the two facts
  stay current, and the packed context fences the untrusted one. The next
  update from a trusted source supersedes all current values on the key. If
  a more trusted source repeats a fact, memd keeps the new fact. If the user
  states an update in a session that also contains a web page, the pattern
  extractor still supersedes the old fact, and memd fences the new one as
  `web`. In such a session, a fact from an agent turn or from the LLM
  extractor does not supersede a user or agent fact of another session.
- **Queries with words such as "deploy", "run" or "how do I" find pins and
  links.** The planner left these kinds out, and `forget()` did not delete
  them. **Behaviour change:** `forget()` and `find_ids()` now match all
  kinds unless you pass `kinds`.
- **A crash during `close_session` cannot hide a fact behind a missing
  one.** memd wrote the supersede operation before the new fact. Now it
  writes the new fact first. If the close fails between the two, the old and
  the new value are both current. Close the session again to complete it.
- **Facts without an entity key no longer supersede each other.** The
  extraction path files a fact without a key under the key `fact.general`.
  memd used this key as a cluster. Thus each new fact without a key
  superseded the last old fact without a key, also when the two facts had
  no relation. Now such a fact supersedes nothing, and no other fact
  supersedes it. memd still drops a near-duplicate (85% of the words in
  common) as a duplicate. Search and delete do not change.
- **FTS5 finds a word with a capital letter that is not ASCII.** The
  `ascii` tokenizer lowercases only ASCII letters, but the query side
  lowercases all letters. Thus FTS5 did not find "Москва", "Αθήνα" or
  "Ärger" (tantivy found them). Now the record and the query fold the case
  the same way (casefold: "Straße" is "strasse"), and FTS5 finds them.
- **Two different CJK entity keys no longer supersede each other.**
  `normalize_entity_key` changed each character that is not ASCII to "_"
  and then removed it. Thus "用户.城市" and "用户.名字" both became ".", and
  a new fact on one key superseded the fact on the other key. Now a key
  keeps its letters of all scripts, folded with NFKC and casefold. An ASCII
  key does not change. The extractors drop a key with no letter or digit
  (such as "。"). `remember()` stores such a key, but the key is in no
  cluster, so it supersedes nothing. `remember()` now folds its keys with
  NFKC and casefold too, so one key in two forms is one key. An ASCII key
  does not change. The entity lane also finds a key segment that is not
  ASCII. For this, the query must have the segment as a word between
  spaces, with three or more characters. memd does not change stored keys, so an old
  key without its accented letters (`user.caf`) does not match the new key
  (`user.café`).
- **The pattern extractor keeps the letters of all scripts in a key.** Its
  key part kept only `[a-z0-9]`. Thus "I prefer чай" and "I prefer 寿司"
  both got the key `user.pref.`, and each new preference superseded the
  last one. Now they get `user.pref.чай` and `user.pref.寿司`. An ASCII key
  does not change.
- **A lone surrogate no longer makes a namespace fail to open.** A lone
  surrogate (the JSON escape `\ud83d` without its pair) is not valid
  Unicode, and UTF-8 cannot hold it. `add_events()` wrote such a record
  into the WAL, and then the index step raised `UnicodeEncodeError`. Each
  open raised it again in the replay, so the namespace did not open.
  - Now each write path refuses a lone surrogate in a stored string
    before the durable append. The string can be the content, an id, a
    scope id, a session id, an entity key, or a key or value of `meta`. The
    `ValueError` names the field and the index, for example `field
    'content' has a lone surrogate at index 11; send valid Unicode`. The
    HTTP server returns 400 with the same message.
  - If a log already holds such a record (from an older version), memd
    does not put it in the index. memd logs an error, adds it to
    `memd_replay_records_skipped_total`, and opens the namespace. The log
    keeps the record, and an export still holds it.
  - In a query (search, find_ids, forget), memd reads a lone surrogate as
    U+FFFD. Before, `search()` raised `UnicodeEncodeError`, and the HTTP
    search returned a 400 error that named a codec.
- **The date resolver leaves a title at a sentence start alone.** With
  `pack_resolve_dates` on, "Yesterday by the Beatles is my favourite song"
  and "Next Friday is a movie" got a date. Now the resolver does not
  annotate them. The guard is narrow: "Yesterday was a great show" and
  "Yesterday by the Thames, Anna proposed" still get a date.
- **An eval run removes its temporary stores.** Each run of
  `python -m memd.harness` left its directories in `/tmp`. 43 of them used
  327 MB on one machine. With `--data-dir`, the three compared systems also
  used one store, so each baseline saw the records of the system before it.
  Now each system has its own subdirectory. A run no longer deletes other
  files in the directory that you give.

### Changed
- **`remember` with an entity key and `close_session` use much less CPU.**
  SQLite read all current records of the namespace for each entity key. Now
  memd reads only the records of that key. With 10,000 records, `remember`
  with a key takes 1.7 ms (0.5.2: 14.8 ms). `close_session` with 5 turns
  takes 20 ms (0.5.2: 32 ms).
- **`add_events` uses about 8% less CPU than 0.5.2** (100 events: 16.4 ->
  15.0 ms, hash embedder, 10,000 records). A single `add` uses 3 to 8% more
  (1.07 -> 1.10 ms), and `remember` without an entity key 6 to 10% more
  (1.08 -> 1.14 ms). Most of this is the check that the data directory still
  exists. memd does this check two times for each write.
- **A write or a hard delete no longer reads the full entity tables.** Thus
  they do not become slower when a namespace has more entity keys. With 20,000
  records of 3 keys, a hard delete takes 0.33 ms of CPU (before: 11.5 ms).
- **memd is now beta software.** The label was "alpha".
- The index schema is now version 4, and the tantivy state is version 4. The
  first open of an older store, also one of the unreleased version 3,
  rebuilds the fts table and the folded terms. memd rebuilds the tantivy
  index in the background.
- The column `records.folded` now also holds the words that ASCII
  punctuation joins to a folded word ("иван петров пример рф"). The mark "¦"
  separates two such groups when other words are between them.
- `Embedder` has a new method, `sweep_check(query)`. It returns a test that
  the content of a record must pass before a match by vector alone counts in
  `find_ids`. The default accepts all records.
- **sdk-ts development tools:** vitest 4, vite 8 and esbuild 0.28 clear all
  `npm audit` advisories (6 before, 0 now). The published package has no
  dependencies, thus users were not affected. The unit tests need Node 20 or
  later. The package continues to operate on Node 18.
- **`MEMD_HOST=::` accepts IPv4 connections too (behaviour change).** With
  the host `::` (the `fly.toml` template uses it), memd listened on IPv6
  only and refused every IPv4 connection. Now memd listens on both. This
  applies to every spelling of the address, for example `::0`. If you used
  `::` to accept IPv6 only, set `MEMD_HOST` to a specific IPv6 address, or
  block IPv4 in the firewall. The startup log line shows `0.0.0.0` for this
  host.
- **The Docker health check uses `MEMD_PORT`.** The health check always
  connected to port 8700. A container with another `MEMD_PORT`, or with
  `MEMD_HOST=::`, worked but Docker showed it as unhealthy. Set the
  container port with `MEMD_PORT`, not with `serve --port`, because the
  health check cannot see the flag.
- **The Python package has type information.** The package had no `py.typed`
  file, so mypy and other type checkers ignored all memd annotations and
  reported `import-untyped`. Now they read the annotations.
  `HostedMemory.search` returns `SearchResult` for a type checker (before:
  `Any`). A type checker can now report errors in your code that it did not
  see before.
- **The source archive (sdist) contains no tests (behaviour change).** It
  contained the test files without `conftest.py` and other files that they
  need, so the tests did not run. Run the tests from the repository.
- **A PyPI release waits for the real-data gate and the crash oracle.** The
  two jobs ran only on a schedule, and GitHub disables a schedule after 60
  days without activity. A release could go out without them. Now the
  release workflow runs both, and publishes only if they pass. The crash
  oracle job now also runs the long part of the new power-loss test.
  `bench/lme_gate.py --require-data` fails when the dataset is not
  available; without the flag, the gate skips as before.
- **New power-loss test.** `tests/test_power_loss.py` builds disk states that
  a power cut permits, and opens memd on each one. A short part runs by
  default.
- **Tests: the MCP test passes with `mcp` 2.4.** `mcp` 2.4 writes compact
  JSON. One test compared the text and failed, although the server was
  correct.
- **The package now declares Python 3.13 and 3.14.** The full test suite
  passes on both. CI also tests these versions, and checks the contents of the
  wheel and the sdist and the container health check on another port and
  host.
- **The documentation is closer to ASD-STE100.** We split long sentences
  and made most passive sentences active. The STE checker reported 403
  findings before this work.

## [0.5.2] - 2026-10-09

### Changed
- **npm releases use trusted publishing (OIDC).** The release workflow no
  longer uses an npm token. A manual run of the workflow from the default
  branch can also publish a new SDK version. The TypeScript SDK is 0.2.1.
  npm staged publishing is on: a new SDK version waits on npmjs.com until
  the owner approves it (RELEASING.md).

### Added
- **`scripts/ste_check.py`: a report of text that is probably not STE.**
  The docs are in ASD-STE100 Simplified Technical English. The checker
  reads the tracked Markdown files (only [Unreleased] in this file). It
  reports long sentences, passive-voice candidates, `-ing` words and a
  small subset of words that STE does not approve, with the approved word.
  CI runs it in the docs job as a report that does not stop the job
  (CONTRIBUTING.md, "Writing the docs"). The sentences of more than 44
  words in README-engine.md, SECURITY.md and BENCHMARKS.md are now shorter,
  and some words are now approved words. The meaning, the numbers and the
  commands did not change.

### Fixed
- **The links on the PyPI page work.** The PyPI page showed
  README-engine.md, and its relative links (SECURITY.md, the SDK guide)
  were broken on pypi.org. The PyPI page is now README.md, the project's
  landing page, and all its links are absolute GitHub URLs. A test makes
  sure that the PyPI readme has no relative link, and CI runs
  `twine check --strict`.
- **Write forwarding errors have their own HTTP status.** A
  `ForwardTimeoutError` (a forwarded write sent, with no answer) was a
  `500 internal error`, and a `ForwardingError` was a `503 not_owner`.
  Now the REST server sends `503 forward_unavailable` when the call did not
  change data (`Retry-After: 1`). It sends `503 forward_refused` when the
  processes do not share the forwarding secret (no retry hint). It sends
  `504 forward_timeout` when the write possibly changed data
  (`Retry-After: 1`). The body's `may_be_applied` tells which.
- **The table of hard-deleted ids has a size limit.** Write forwarding
  keeps the ids of hard-deleted records for one day, so that a retried
  write does not bring a record back. A bulk hard delete made this table
  as large as the delete. The index now keeps at most the newest 100,000
  ids (`MEMD_HARD_DELETED_KEEP_MAX`). It removes the older ids in the sweep
  that runs at most once a minute. A retry of an
  id that the limit removed is the same as a retry after the day.
- **Hosted metering counts a failed extraction call that got a reply.** A
  call with a malformed, empty, truncated or oversize reply can cost
  money, but the meter did not count its turns as
  `extractions_our_key`. Thus a provoked bad reply on our key let a free
  org go past its cap. Now the meter counts these turns. A call that got no
  reply (an HTTP error status, a transport error, a timeout) is not
  metered, as before. `close_session` also returns `raw_failed_by_reason`:
  the turns of the failed calls by reason.
- **The documentation matches 0.5.1.** The README, the docs site, the
  examples and the SDK guide had old statements. They said that the
  TypeScript SDK is not on npm, and that memd is not on PyPI. They said
  that a second MCP process on one data directory fails, and that the
  held-out 500-question run is not done. They gave old image tags. They
  now give the PyPI and npm install, write forwarding, and S3-compatible
  stores (CI uses RustFS). README-engine.md, "Search throughput", tells
  that the default search scales with processes, not with threads.
- **Install hints name the PyPI package.** Four error messages said
  `install memd[...]`. On PyPI, `memd` is an unrelated project. They now
  say `memd-engine[...]`. The error for a busy namespace now names write
  forwarding. It no longer gives `MEMD_ALLOW_MULTI_PROCESS=1` as the fix:
  that setting is for recovery tools only.

## [0.5.1] - 2026-10-08

### Changed
- **The TypeScript SDK is published on npm as `memd-engine`.** This is the
  same name as the Python package on PyPI. Install it with
  `npm install memd-engine`. The earlier name `@memd/client` was never
  published.

### Fixed
- **The documentation tells the current limits.** The "Limits" section
  now says what write forwarding does, and gives the result of the LLM
  extractor evaluation. The quality-evidence item says what was measured
  and what was not.
- **A test of read replicas no longer fails on slow machines.** It now
  waits as long as a slow machine needs for a replica rebuild.

## [0.5.0] - 2026-10-08

### Added
- **Write forwarding: several processes on one data root.** A process that
  opened a namespace another process held (its lock file on a local root,
  its lease on S3) got `NamespaceBusyError` - at open, when it was the
  facade's own namespace - so `uvicorn --workers N`, one `memd serve --mcp`
  per MCP client, or a script beside a running server could not share a
  data root. Now (`forwarding="auto"`, the default) its `Memory` forwards
  that namespace's writes and strongly consistent reads to the process
  holding it, serves eventual reads from its own read replica, and takes
  the namespace over when the holder goes away (a clean close or a crash:
  the lock frees at once, a lease after its TTL). Every process that may
  write listens on `127.0.0.1` (an ephemeral port; `MEMD_FORWARD_HOST`,
  `MEMD_FORWARD_PORT`, `MEMD_FORWARD_ADVERTISE`) and puts
  `host:pid;fwd=<address>;id=<endpoint id>` in the lock files and leases it
  takes; the holder runs a forwarded call through the same code as a local
  one (quarantine, supersedence, session taint and the audit ledger stay
  the writer's), only while it still holds the namespace. A connection is
  authenticated both ways with a per-root secret (`<data dir>/forward.secret`,
  0600, created on first use, or `MEMD_FORWARD_SECRET`) - the cluster
  router's request signature over both sides' nonces - and every frame
  after that carries an HMAC-SHA256 under a per-connection key and a
  sequence number; nothing is encrypted. The secret file is read without
  following a symbolic link, and only if it is the process's user's own
  with mode 0600 or narrower. A retried call is applied once: a live holder
  answers a repeated request id from the first attempt, and the record ids
  of a write, generated by the caller, are recognised by a new holder in
  the log it replayed - also when the record was hard-deleted since (the
  index keeps a hard-deleted id for a day), so a retry never brings a
  deleted record back. Backpressure: 64 forwarded calls at once per holder,
  on a pool of reused threads (`MEMD_FORWARD_MAX_INFLIGHT`; one that waits
  `MEMD_FORWARD_QUEUE_WAIT_S`, 10 s, for a slot is answered "overloaded"
  and retried), 256 connections; a call
  keeps looking for a writer for `MEMD_FORWARD_WAIT_S` (30 s; on S3 the
  lease TTL + 15 s), then raises `ForwardingError` (a `NamespaceBusyError`:
  nothing applied) or `ForwardTimeoutError` (a write's attempt may have
  been applied). `forwarding="off"` / `MEMD_FORWARDING=off` keeps
  `NamespaceBusyError`; cluster nodes and hosted servers run with it off.
  Measured on one machine (`bench/forward_bench.py`): a forwarded write
  ack p50 3.9 ms against 3.0 ms in the holder on a local root (10.4 against
  9.5 ms on MinIO), a forwarded strong get 0.66 ms, ~77% of the holder's
  own write throughput from a forwarding process (local root); a holder SIGKILLed
  mid-stream stalled its forwarders 0.7-1.1 s (local root) and 3.0-3.2 s
  (S3, 3 s lease TTL). Tests (`tests/test_write_forwarding.py`, local root
  and MinIO): two and three processes writing one namespace with deletes,
  hard deletes and the physical purge, read-your-writes; the holder
  SIGKILLed mid-stream; a clean handoff; an S3 holder frozen past its lease
  and resumed; three `uvicorn --factory --workers 3` workers on one root
  (with forwarding off, all but the first fail to start); an overloaded
  holder pushing back; the secret enforced (a wrong one, a forged proof, a
  tampered frame); a retried write applied once. README-engine.md, "Several processes
  on one data root"; SECURITY.md, "The write-forwarding endpoint".

- **Extraction settings: an output cap, a call timeout and request
  options.** `extraction_max_tokens` (`MEMD_EXTRACTION_MAX_TOKENS`, default
  4096, sent as `max_tokens`; `0` sends none), `extraction_timeout_s`
  (`MEMD_EXTRACTION_TIMEOUT_S`, default 120), `extraction_max_response_bytes`
  (`MEMD_EXTRACTION_MAX_RESPONSE_BYTES`, default 4 MiB: a reply was read
  whole, so a 120 MB one cost 360 MB of memory; a larger one now fails the
  call as `oversize`, read no further) and
  `extraction_request_options` (`MEMD_EXTRACTION_REQUEST_OPTIONS`, a JSON
  object): a dict merged into every request body last, for the provider's
  own settings - OpenRouter `provider` routing, `reasoning` off or a lower
  effort, `temperature`; a `null` value removes a field (e.g.
  `{"max_tokens": null, "max_completion_tokens": 4096}` for a model that
  rejects `max_tokens`). `model`, `messages` and `stream` are refused, as
  are invalid values, when the extractor is built. Table and examples:
  README-engine.md, "Extraction options".
- `close_session` returns `extraction_errors` and `raw_failed`: the
  extraction calls that failed and their turns (see Fixed).
- `packing="sessions" | "flat"` selects the layout of the packed context.
  Give it for each call to `search` or `pack`: in Python, in the REST
  `SearchIn.packing` (any case), in TypeScript `SearchIn.packing`, and in
  the MCP `memory_search` tool. Or set a default in the Memory config
  (`packing`) or in `MEMD_PACKING`. `stats()` shows `packing` and
  `pack_resolve_dates`.
- `pack_resolve_dates` / `MEMD_PACK_RESOLVE_DATES` (off by default). With
  this option, session packing adds the calendar date after a relative time
  expression in a user turn, from the turn's own date: "two weeks ago [=
  Sat 2023-05-06]" (`memd.query.dates`). It resolves:
  - yesterday, today, tomorrow;
  - "N days|weeks|months|years ago" and "... from now", also as a range
    ("3-4 days ago" gives a span of dates);
  - "last / this past / next <weekday>";
  - "last / this / next week|weekend|month|year".

  Vague counts, ranges, and month or year shifts are marked approximate
  (≈). It does not change durations ("in two weeks"), bare weekdays,
  phrases ("the last week of June"), parts of larger numbers ("1.5 years
  ago"), names and titles ("USA Today", "Last Week Tonight", "Tomorrow
  Never Dies"), or dates outside years 1-9999. The option is off because
  the measurement below had it on, and a 20-question pilot showed no sign
  that it helps.

### Changed
- **Search packs dated session excerpts within 12,000 tokens by default.
  Before, it packed a flat list within 2,000 tokens.** This applies to
  `search`, `pack`, `POST /v1/ns/{ns}/search`, the MCP `memory_search` tool
  and both SDKs. The new layout (`sessions`):
  - takes the candidates in rank order;
  - shows each retrieved turn with the turn before it and the turn after it
    in its session;
  - shows a fact under the turn that it came from;
  - shows the sessions oldest first, each under its date, with `[...]`
    between turns that are not adjacent;
  - starts each turn's line with its speaker, and writes each record on one
    line (a line break in a record's text becomes `\n`, so a record cannot
    add a false session header, speaker or fact), and escapes a fence tag in
    trusted text;
  - does not bring back a turn that a newer fact replaced.

  Measurement on LongMemEval_S end-to-end QA (160 stratified questions, one
  run; reader DeepSeek V4.1 Flash, judge gpt-6-luna-pro): a 12K session pack
  scored 0.875 [0.823, 0.920]. That run also used bge-small embeddings, a
  local cross-encoder reranker and the relative-date annotations. The
  previous defaults (hash embedder, no reranker, 2K flat) scored 0.779
  [0.718, 0.838] (+0.095, McNemar p = 0.0015). The same retrieval packed
  flat at 12K scored 0.823. The whole history in the prompt scored 0.906
  (~105K tokens against ~10K; exploratory, from an earlier run's answers).
  Multi-session went from 0.577 to 0.769, temporal from 0.796 to 0.870.
  Nobody measured the new defaults as shipped (no reranker, annotations
  off) end to end. For the details and the limits, see README-engine.md,
  "Packing and the budget", and BENCHMARKS.md.

  **What changes for you:**
  - A search can use up to 6 times more context tokens, if there is that
    much to retrieve. `tokens_used` gives the count.
  - Responses are larger: up to about two times the budget's characters
    over REST and in hosted mode, plus the metadata of each item. An MCP
    `memory_search` result holds the text once (up to about 48,000
    characters at the default budget).
  - `packed_context` has a different shape: no `<memory>` tags and no
    record ids in the text, the speaker on each line, lower-trust content
    still fenced.
  - `items` lists each record that the text shows: the hits in rank order,
    each followed by the turns that it brought (`lanes` `["source"]` or
    `["neighbour"]`, score 0). Each item carries the text as shown: a long
    turn's item carries an excerpt. To get the full record, use `get(id)`.
  - Packing adds a few milliseconds. On a LongMemEval_S-shaped namespace,
    a search took 7.2 ms instead of 4.7 ms (12K, medians, a loaded host).
    `bench/slo_bench.py` now measures the defaults: 25 ms against 18 ms for
    2K flat on that host, above its 20 ms target.
  - The first open of an existing namespace builds a new index,
    `ix_rec_session_t` (0.1 s for 50,000 records). It replaces
    `ix_rec_session`.

  **To keep the old behaviour:** give `budget_tokens=2000` and
  `packing="flat"` for each call. Over REST, give `"budget_tokens": 2000,
  "packing": "flat"`. In TypeScript, give `{ budget_tokens: 2000, packing:
  "flat" }`. Or set `packing="flat"` in the Memory config (or
  `MEMD_PACKING=flat` for the server and MCP processes) and give the
  budget. memd honours an explicit budget as before. When a reranker ran,
  `pack_mode="gated"` still has priority.
- **MCP `memory_search` returns the text once.** Its `items` list only the
  hits, with their metadata (id, kind, source, t_event, valid, score,
  lanes) and no text. The text is in `packed_context`.
- **The hash-embedder fallback says so.** When `embedder="auto"` uses the
  hash embedder because the `local-embeddings` extra (fastembed) is not
  installed, memd logs one warning for each process. The warning names the
  extra. With the extra, "auto" was already BAAI/bge-small-en-v1.5, fused
  with BM25. On LongMemEval_S session retrieval (lane level, 153
  questions), that put all evidence sessions in the top 10 for 0.975 of
  questions. BM25 alone, which search uses with the hash embedder, did this
  for 0.920. The install instructions now start with
  `pip install "memd-engine[local-embeddings]"`.

### Fixed
- **A search forwarded to the namespace's holder keeps the caller's
  `packing`.** Before, it came back in the holder's layout.
- **`MEMD_EXTRACTION_API_KEY` turns LLM extraction on.** It was documented
  as the way to, but nothing read it: only `Memory(config={
  "extraction_api_key": ...})` did, so a server started with the env var
  extracted with the pattern extractor. `MEMD_EXTRACTION_API_KEY`,
  `MEMD_EXTRACTION_MODEL` and `MEMD_EXTRACTION_BASE_URL` (and the new
  settings above) are read from the environment; a config value wins, and
  config `extraction_api_key=""` turns an env key off. **Upgrade note: a
  process with `MEMD_EXTRACTION_API_KEY` set now sends each closed
  session's raw turns to the extraction provider** (SECURITY.md). **In
  hosted mode that is extraction on our key**: the server builds its engine
  from the environment, so with the variable set every session close is
  metered as `extractions_our_key`, the free plan's hard cap (10K turns a
  month) applies - turns past the remaining allowance stay raw-only
  (`raw_skipped`) - and a close with no allowance left answers 402.
  Before, a hosted server with the variable set extracted with the pattern
  extractor and metered nothing.
- **`extractions_our_key` counts only the turns the LLM extracted.** It
  counted every turn the extractor was handed (`raw_considered`), including
  those of a failed call that the pattern extractor took over. A close now
  returns `raw_failed` (those turns; all of them when the extractor raised)
  and the meter records `raw_considered - raw_failed`.
- **`MEMD_EMBEDDING_API_KEY` selects the OpenAI-compatible embedder.** It
  was documented next to `MEMD_EXTRACTION_API_KEY` and, like it, read by
  nothing. `MEMD_EMBEDDING_API_KEY`, `MEMD_EMBEDDING_MODEL` and
  `MEMD_EMBEDDING_BASE_URL` are now read, config winning (config
  `embedding_api_key=""` turns an env key off). **Upgrade note: with the
  variable set and `embedder` left at `auto`, record text and queries are
  sent to the embeddings provider, and a namespace embedded with another
  model is re-embedded in the background when it opens** (vector
  self-heal; SECURITY.md).
- **An extraction call is bounded.** No `max_tokens` was sent: one call to
  a model that looped ran to 131,072 output tokens (413 s, $0.157). The
  60 s client timeout did not stop it: it is a per-read timeout, and a
  provider that keeps the connection alive with whitespace while the model
  generates (OpenRouter does) resets it with every byte. Calls now send the
  cap, and each call - connecting, sending, the response headers and body -
  runs on its own thread and connection, cut off at `extraction_timeout_s`
  (a provider that sent its headers a byte at a time held a call with a
  1 s timeout for 8 s under a deadline checked only between body reads).
- **The extractor says who spoke each turn, and when.** Turns were sent as
  `[id] text`: nothing said whether the user or the assistant spoke, so an
  assistant's suggestion read like the user's own statement. And the prompt
  never asked for the turns a fact came from, so every LLM fact took its
  scope, actor and time from the session's first turn - the assistant's,
  when it spoke first. Each turn is now `[<turn id>] <time, UTC> <speaker>:
  text` on one line (a line break in the text is written as `\n`, so a turn
  cannot pose as another line or speaker; the turn ids are made up for each
  call, so a turn cannot name another), the model is told to attribute each
  fact to who said it and to resolve relative dates against the turn's
  time, and each fact names its turns (`lineage`; one that names none of
  its chunk's turns is traced to the chunk's first user turn). The chunk
  bound counts each whole rendered line. The prompt is version `v2`; facts record the extractor's
  prompt version instead of a fixed `v1`.
- **In a session with several users, one user's fact never supersedes
  another's.** A session closed without `user_id` extracts every user's
  turns; each fact was consolidated against the facts of the session's
  FIRST turn's user, so u2's "works at Globex" superseded u1's "works at
  Initech". Each fact is now consolidated within its own source turn's
  org, agent and user.
- **TypeScript SDK: `CloseSessionResult` has every field a close returns.**
  It lacked `raw_skipped` and `facts_capped` (returned since hosted mode)
  and now carries `raw_failed` and `extraction_errors` too.
- **A failed extraction call falls back to the pattern extractor, counted
  and reported.** A failed call lost its chunk's facts: an HTTP error or a
  timeout was counted without a reason, a reply without a JSON array
  returned nothing without even a count, and a reasoning model that
  answered with its reasoning only (empty or null content) failed on the
  null. Each failed call is now classified (`http_status`, `transport`,
  `timeout`, `truncated` - the reply hit the output cap - `empty`,
  `oversize`, `malformed`), counted as
  `memd_extraction_chunks_failed_total{model, reason}`, never retried, and
  its turns go through the pattern extractor instead; `close_session`
  returns `extraction_errors` and audits `extraction_degraded` with the
  reasons. The raw lane was never affected. Within a reply, one malformed
  item (a `lineage` of 5, `entity_keys` of `[123]`) failed the whole call;
  it is now dropped and counted (`memd_extraction_items_malformed_total`)
  and the reply's other facts are kept; `entity_keys` or `lineage` given as
  one string is one entry, not its characters.

## [0.4.0] - 2026-10-01

### Added
- **Read replicas.** A namespace can be opened READ-ONLY
  (`Memory(path, read_only=True)`; `ReplicaStore`): no lease, no object
  written or deleted (a read-only view of the store and of the keys, and
  every write path of the store refuses), every mutating call refused with
  `ReadOnlyError`. A replica bootstraps from the index snapshot and the
  segments and follows its writer every `MEMD_REPLICA_REFRESH_S` (2 s):
  manifest, WAL and ops tails since its last read (S3: a LIST and a GET per
  new part), manifest again - a fold in between makes it read again from
  the new manifest - and applies events in the one seq order only up to the
  seq every lower event is known to be durable below. A compaction above
  what it applied, a takeover or a new tenure rebuilds it from the bucket
  (its files deleted); a rotation is caught up. A hard delete stops being
  served within the staleness bound and is scrubbed from the replica's
  files when it is applied; a destroyed namespace's replica deletes its
  files. In a cluster, a search or get with `X-Memd-Read-Consistency:
  eventual` (optional `X-Memd-Max-Staleness-Ms`) reaching a node that does
  not hold the namespace's lease is served by that node's replica, and
  falls back to the writer when the replica is too stale or fails; replies
  carry `X-Memd-Served-By` and, from a replica, `X-Memd-Replica-Seq` and
  `X-Memd-Replica-Age-Ms`. Python SDK: `HostedMemory(consistency=...,
  max_staleness_ms=...)` / per call, `last_read`; TypeScript SDK:
  `consistency` / `maxStalenessMs`, `lastRead`; embedded `search` / `get`:
  `consistency=`, `max_staleness_ms=`. Settings: `MEMD_REPLICA_REFRESH_S`,
  `MEMD_REPLICA_MAX_STALENESS_MS`, `MEMD_MAX_REPLICAS` (64),
  `MEMD_REPLICA_IDLE_S` (300), `MEMD_REPLICA_REFRESH_WAIT_MS` (1000),
  `MEMD_REPLICA_CONNECT_TIMEOUT_S` / `MEMD_REPLICA_READ_TIMEOUT_S` /
  `MEMD_REPLICA_MAX_ATTEMPTS` (2 / 5 / 2). Behaviour, settings and
  measurements (including a cache-miss read mix): README-engine.md,
  "Read replicas".
- **Read replicas, hardened before release:**
  a namespace destroyed and created again under its name between two
  refreshes no longer leaves its replicas refusing every read for good (the
  key is resolved again across a lineage, from its record; a refused key is
  never kept; a rebuild that failed part-way runs again, and nothing is
  served until it completes); a bucket that hangs no longer holds eventual
  reads (152 s for one read before; now at most 1 s, then the writer: the
  replica's own clients have short timeouts, and a read waits for a
  refresh at most `MEMD_REPLICA_REFRESH_WAIT_MS`); a replica that failed to
  open (KMS down) is not retried by every read (12-20 s each before; now
  they go to the writer at once for 5 s, doubling to 60 s), and a read
  waits for a replica's open at most `MEMD_REPLICA_REFRESH_WAIT_MS` too (a
  KMS that hangs held the first eventual read of each namespace 10-11 s); a
  read that waited for a rebuild no longer reads the rebuilt index before
  the log tail is applied (a hard delete the replica had served was served
  again, 3.5 s after it was acknowledged against a 1.5 s bound), and a
  read's `age_ms` is that of the state it was served from; a replica built
  from durable data that still holds a hard-deleted record (its purge
  pending) scrubs its files (the text stayed in its WAL until the writer's
  purge); a replica read that falls back to the writer is charged once
  against the rate limits, not twice. The writer's data client gets a 10 s
  connect timeout (its read timeout is unchanged).

## [0.3.2] - 2026-10-01

### Fixed
- **A cache sweep never deletes files another process serves from.**
  Processes sharing one local cache directory each serve their namespaces
  from it. The stale-cache sweep checked that no process had a
  namespace's index open and deleted its caches after: a process that
  opened the namespace in between lost its live files (index, tantivy copy,
  ANN sidecar). And with the `.sqlite` briefly missing - an open rebuilding
  it - the tantivy copy and the sidecar were deleted as "orphaned" with no
  check at all. Every process now holds a per-namespace cache lock
  (`<ns>.lock` in the cache directory, `flock`) shared while it has the
  namespace's caches open; the sweep decides and deletes only under it held
  exclusively, taken without waiting - a namespace in use is left to the
  next sweep - and a destroy takes it too. The lock file goes with the
  caches it guarded.
- **A key file a crash left empty is reported clearly.** On a filesystem
  without hard links the `local` key provider creates a key file in place
  (create, then write); a crash in between left it EMPTY. An empty wrapped
  data key then failed as a bare `ValueError` ("Nonce must be between 8 and
  128 bytes"), and an empty `root.key` as "local root key must be 32
  bytes". A key file still empty or short after the read retry window is
  now a `KeyCustodyError` naming the file and the recovery: restore it from
  a backup, or delete it only when no data was ever written under it.
  memd never replaces a key file itself: it cannot tell a crashed creation
  from a truncated key, and replacing an empty `root.key` automatically
  would orphan every namespace key wrapped under the real one. An in-place
  write that fails removes the file it created.
- **An S3 or KMS error without a parsed reply is raised as itself.** Every
  place the S3 store and the `aws-kms` key provider read an error code did
  `getattr(ex, "response", {}).get(...)`; a transport error (botocore's
  `ReadTimeoutError`, a connection reset) whose `response` is None made
  that raise `AttributeError`, which replaced the real error - and the
  `aws-kms` provider raised it instead of `KeyUnavailableError`. An error
  without a reply now reads as having no code.

### Changed
- **Documented: a logged `set_vector` op is derived state, like every
  vector.** A probe that appended one (an arbitrary vector) found it gone
  after close + reopen. Nothing in memd writes that op: the embed worker and
  `reembed()` put vectors straight into the index and never log them, and no
  fold keeps the op (a record holds no vector). A vector lives in the index
  cache and its snapshot; an open without them, or with a vector of another
  model than the embedder's (the probe's model name was not the embedder's),
  re-derives it from the record's raw text (the vector-lane self-heal). The
  contract is now pinned by tests; nothing changed in behaviour.

## [0.3.1] - 2026-10-01

### Fixed - data integrity / security
- **A namespace whose name contains `.shred-` lost its key** (0.3.0; also
  0.2.1, fixed in 0.2.2). Finishing interrupted key shreds matched any key
  file whose name contained `.shred-`, so the live key of a namespace called
  e.g. `a.shred-b` was destroyed the next time the keys directory was
  loaded. Only the exact leftover name (`<file>.key.shred-` + 8 hex digits)
  is matched now.
- **A crash while creating a key file can no longer destroy that key later.**
  A key file is written under a temporary name and hard-linked into place;
  a crash before the temporary name was removed left it sharing the live
  key's bytes, and the sweep that shreds stale temporaries would have
  overwritten the live key (a `root.key`: every namespace). A stale
  temporary that shares its inode is now only unlinked.

### Fixed
- **A durable delete always reaches the index.** `append_ops` ran the
  ops log's size-triggered rotate before applying the op to the index, so a
  rotate that raised (a damaged WAL frame makes every fold refuse) left the
  delete logged but unapplied: `get()` and search served the record, a hard
  delete's purge was not scheduled, and `close()` stamped the index
  watermark past the op, so no reopen replayed it - after the documented
  frame recovery export said the record was gone while `get()`/search
  served it and its text stayed in the local index. The op now reaches the
  index and the purge schedule before any maintenance runs; an index apply
  that fails keeps the watermark below the op (the next open replays it,
  and the next write or fold first catches the index up in seq order); and
  a compaction tombstones or removes any record it dropped that the index
  still serves, and gives a record a supersede or quarantine op it retires
  targets the log's supersedence and quarantine flag
  (`memd_index_settled_total`), which also heals the deletes, supersedes and
  quarantines an older build left unapplied in the index.
- **One damaged WAL frame no longer blocks export or fails writes.**
  Export - the recovery path - read the WAL with the reader every fold
  uses, which refuses a complete frame that does not read, so a single
  damaged frame made `export()` raise and nothing could be exported. It now
  leaves that frame out and exports everything readable: a warning names
  the frame's byte offset, `memd_export_frames_skipped_total` counts it,
  and the export's audit entry lists it (`skipped_frames`: log, byte,
  fault); nothing is cut or deleted. REST and SDK callers are told too:
  every `POST /v1/ns/{ns}/export` answers `X-Memd-Export-Skipped-Frames: N`
  (0 when complete; the fold now runs before the response starts, so an
  export that refuses answers an error status instead of a 200 stream cut
  short), and the NDJSON body stays records only; the Python SDK's
  `export_jsonl()` sets `last_export_skipped_frames` (with a warning when
  it is not 0), the TypeScript SDK `lastExportSkippedFrames`, and embedded
  `Memory` `last_export_skipped_frames`. A frame under a key this process may
  not hold still refuses the export (every frame would read that way). And
  once the WAL or ops log passed its rotate threshold, every write and
  delete ran the size-triggered rotate after it was durable and raised its
  refusal - callers saw errors for writes that had landed, and retried
  them; `close_session()` raised after its facts were written. Automatic
  maintenance (that rotate, a session close's fold, a hard delete's
  background purge compaction) that raises no longer fails the write: it
  is logged, metered (`memd_ns_maintenance_failures_total{op}`,
  `memd_ns_maintenance_failing`), surfaced as `maintenance` in `stats()`
  and `status()` and as a count in `/health` (`maintenance_failing`), and
  retried after a backoff (30 s, doubling to 10 min) instead of on every
  write; `close_session()` returns `"segment": ""`. Rotate and compaction
  themselves keep refusing until the frame is repaired.
- **A reader outside memd no longer stalls a namespace during a purge.**
  The scrub after a hard-delete purge retries until the index's WAL is
  truncated, and a reader memd does not control (another connection
  holding an old snapshot of the SQLite file) keeps that from happening
  for as long as it holds on. Each attempt waited out the 5 s busy timeout
  holding the index lock, and the compaction ran the scrub holding the
  namespace lock: searches and index writes waited ~5 s at p99, and
  appends and `close()` for the reader's whole lifetime (a 75 s reader:
  append p99 75.7 s). An attempt now waits 50 ms, the index lock is
  released between attempts (backoff 50 ms doubling to 1 s), and the
  compaction scrubs outside the namespace lock. The scrub still never gives
  up and warns every 60 s; a close interrupts it (`Memory.close()` stops
  it before draining background maintenance) and the next open finishes
  it. The LRU does not evict a namespace while its scrub is in progress
  (an eviction used to interrupt it), and an open no longer waits for such
  a reader: it waits up to 1 s for the scrub, then finishes it in the
  background (`memd_index_scrubs_deferred_total`) - an interrupted scrub
  used to make the next open block for the reader's whole lifetime (a
  15 s reader: 14.45 s). Until the scrub is done the purged records are
  not served (their rows are gone; only the file holds the bytes), no
  index snapshot is published, and the cache is not stamped scrubbed.

- **Concurrent first-key creation never reads a partial key file.** With
  the `local` key provider, `root.key` and each namespace's wrapped key
  file were created first and written after: a process creating the first
  key at the same moment could read the file empty and fail ("AESGCM key
  must be 128, 192, or 256 bits"; 17 of 1200 processes in a race). A key
  file is now written and fsynced under a temporary name and hard-linked
  into place (never replacing one that exists), a key file read short -
  one an older build is still writing - is read again for up to 1 s, and
  a temporary key file a crash left (`*.key.tmp-*`, over 5 minutes old)
  is shredded by the next envelope.
- **A node drops its copy of a namespace another node took over.**
  Every node keeps the namespaces it served in its local cache directory -
  the SQLite index (with its `-wal`/`-shm`), the tantivy copy and the ANN
  sidecar, all plaintext - and a node that lost a namespace (its lease
  reclaimed, or released cleanly and taken by another node) kept that copy
  until it took the namespace back: text hard-deleted and purged on the
  new owner stayed on its disk. A node now drops the copy once the
  namespace is closed after a lost lease, and - on a store with leases -
  at startup and every `cache_sweep_s` (300 s; `MEMD_CACHE_SWEEP_S`, `0` =
  never) for every namespace it does not have open whose manifest names
  another tenure's lineage, or that no longer exists
  (`memd_index_cache_drops_total{reason}`). The copy of a namespace this
  node was the last to serve stays (a plain reopen is still warm), as does
  one another process has open (a shared `local_dir`) and one a pending
  migration still reads. Crypto-shred now also deletes the image of a
  snapshot install a crash interrupted.

## [0.3.0] - 2026-09-26

### Added
- **Key providers.** `MEMD_KEY_PROVIDER=local|aws-kms|vault-transit`
  (`Memory(config={"key_provider": ...})`). `local` stays the default and
  byte-compatible; `aws-kms` (boto3, encryption context per namespace) and
  `vault-transit` (httpx, associated data per namespace) keep the wrapped
  data keys as objects in the store (`keys/<ns>.dek`), so any authorised
  node can open any namespace. A namespace with data but no wrapped key is
  refused instead of silently re-keyed; a custody marker makes a node still
  on `local` refuse a migrated store. Crypto-shred deletes the wrapped key
  (every version on a versioned bucket); with a per-namespace key template
  it can also disable or schedule deletion of the CMK / delete the transit
  key. `memd keys status|migrate|rotate` (migrate is crash-safe and
  idempotent, holds every namespace's writer lock, and removes local key
  files only after verification). See SECURITY.md "Key custody".
- **Multi-node serving.** `memd serve --http --node-id N` (with
  `MEMD_CLUSTER_SECRET`, `MEMD_STATE_DIR`, an `s3://` `MEMD_DATA`): nodes
  heartbeat a registry object in the bucket and proxy each namespace's
  requests to the node holding its lease (rendezvous hashing over live nodes
  for a free namespace). Graceful shutdown hands leases off immediately; a
  crashed node's namespaces move after the lease TTL. Hosted usage is metered
  once, on the executing node. See "Multi-node" in README-engine.md; read
  replicas are not built yet.
- **Hosted mode: tenancy, usage metering and Stripe billing** (off by
  default; `memd serve --http --hosted` or `MEMD_HOSTED=1`; Stripe SDK in the
  new optional extra `memd[billing]`, imported lazily - embedded and
  self-hosted memd never import it). See "Hosted mode & billing" in
  [README-engine.md](README-engine.md).
  - Orgs own namespaces, API keys belong to an org and one of its
    namespaces, with `memory` / `billing` / `override` scopes; keys are
    stored as SHA-256 hashes in an admin SQLite store beside (never inside)
    the tenant namespaces. `memd org create|list|set-plan`;
    `memd key create --hosted --org ...`; `memd key migrate` adopts
    self-hosted keys into an org. Non-hosted `memd key` is unchanged.
  - A crash-safe usage ledger (UUID per event, committed with the quota
    rollup in one fsynced transaction after the operation and before its
    ack) with the meters `memories_stored` and `stored_gb` (daily gauges),
    `searches`, `reranked_searches`, `extractions_our_key` and `writes`.
  - Plan entitlements from config (free / dev / scale, overridable
    with `MEMD_PLANS_PATH`): hard caps answer
    `402 {"code": "quota_exceeded", "meter", "limit"}` and hold under
    concurrency (atomic check-and-reserve in the admin store; 50 concurrent
    requests at a cap of 20 admit exactly 20); paid-plan overage is
    allowed and metered; a 7-day grace period after a failed payment, then
    read-only (`402 payment_required` on writes; searches, reads, exports
    work). Deletes are always allowed.
  - `POST /v1/billing/checkout`, `POST /v1/billing/portal`,
    `GET /v1/billing/usage`, and a signed, idempotent
    `POST /v1/billing/webhook` (checkout completed, subscription
    created/updated/deleted, invoice payment failed/succeeded; re-ordered
    events cannot roll a plan back).
  - An hourly push of the ledger as Stripe Billing Meter Events (batched,
    one idempotency key per batch, persisted before the first send) and a
    daily drift report against Stripe's meter summaries
    (`memd_billing_drift_alerts_total`). Usage older than 20 h is never
    auto-pushed (Stripe forgets idempotency keys after ~24 h): it is
    settled against Stripe's summaries, pushing only the verified missing
    quantity under a fresh key, or alerting when that cannot be decided.
  - Docker: `--build-arg MEMD_BILLING=1` builds the hosted variant with the
    Stripe SDK; the default image stays without it.
  - Hardened before release (security review): scopes are exact (`override`
    implies neither `memory` nor `billing`); extraction and session-close
    fact writes reserve their real quantity (extract up to the allowance,
    `raw_skipped` / `facts_capped`); a spent reranked quota serves the
    search unreranked instead of 402; reservations of running requests never
    expire; `checkout.session.completed` requires `mode=subscription`,
    re-reads the subscription from Stripe and respects the event cursor;
    only `active`/`trialing` grant a plan; one subscription per org (409
    while one is live or a checkout is open; a duplicate is flagged and its
    usage held; canceling a non-current subscription never downgrades);
    customers are bound only when memd's checkout created them; unknown
    customers are acked; Stripe error text is redacted everywhere; admin
    files 0600 / directory 0700; reserved namespace names; webhook bodies
    capped at 1 MiB as read; secrets out of `repr`; whitespace in keys and a
    non-positive webhook tolerance refused. Then: a session close holds room
    for one memory while extracting and reserves exactly its facts after;
    every duplicate subscription is tracked (pushes held while any is live)
    and a live one is promoted when the current one ends - each re-read on
    its own (404: dropped; unreadable: kept listed; never a 500), with
    per-subscription cursors and tombstones against re-ordered events;
    `/v1/status`, `/metrics` and `/v1/metrics/json` need the `memory` scope.
  - Hosted mode refuses to start with a live Stripe key (`sk_live_`,
    `rk_live_`) unless `MEMD_ALLOW_LIVE_BILLING=1`.
- **`/metrics` route labels no longer carry request-supplied strings.** The
  http series have no namespace label, so every key sees them; the route
  label kept the path segment after `/v1/ns/{ns}/` (and whole unknown
  paths, 404s included) verbatim, letting any caller show strings - another
  tenant's namespace name, ids - to every tenant and grow the registry.
  Labels are now the server's route templates or `other`; an unknown HTTP
  method is `OTHER`. `memd_rate_limited_total` is labelled with the key's
  authorized namespace, not the path's (a denied request used to mint a
  series per namespace name it tried).
- **Namespace names are matched in full**: `re.match` with `$` let a trailing
  newline through, so `"alpha\n"` became a namespace (and a directory).
- `SearchResult.reranked`: whether the reranker ran for that call (a cache
  hit or a reranker fallback is `False`). The REST response is unchanged.
- The `dev` extra now includes `stripe`, so the billing tests run in CI;
  they are offline (signed webhook payloads, an in-process fake with
  Stripe's idempotency semantics, and `stripe/stripe-mock` in docker for the
  end-to-end test, skipped without docker).
- **usearch ANN sidecar for the vector lane** (`pip install "memd[ann]"`,
  `vector_index` / `MEMD_VECTOR_INDEX` = `auto | flat | usearch`). `auto`
  serves namespaces with at least `ann_min_vectors` (20000) vectors from an
  HNSW index (usearch >= 2.25, cosine, f16 or `ann_dtype`
  i8, connectivity 16) keyed by record rowid, and smaller ones from the
  exact scan; an explicit `usearch` that cannot be honoured raises. The
  index is derived from SQLite's vectors table: changes are queued under the
  index lock with a watermark committed alongside and applied right after
  (the write ack never waits on it), and a file whose watermark, SQLite
  file, format, dtype, metric or purge generation does not match is rebuilt
  in the background (temp file, fsync, rename) while the exact scan serves.
  Queries over-fetch k x `ann_overfetch` (4), widen once, and keep the SQL
  filter, `_passes_filter` post-check and fusion's tie order; selective
  filters (<= `ann_exact_max`, 2000 rows), sweeps and short windows are
  answered exactly (`stats()["vector_index"]["fallback_exact_total"]`).
  A hard-delete purge deletes the sidecar's files and rebuilds it from
  SQLite, because usearch `remove` only marks entries. The sidecar is
  published with the index snapshot (`vector-*.snap`, same generation and
  purge rules), so a cold node installs it instead of rebuilding.
  `bench/ann_bench.py` measures it at 50K / 200K / 1M vectors: recall@10
  1.000 / 0.999 / 0.993 on dense synthetic vectors, lane p50 14-19 ms
  (exact scan: 37 ms at 50K, 54 ms at 200K), no write-ack cost; ~0.94 on
  the hash embedder's sparse vectors. `ann_expansion_search` sets the
  HNSW search-depth floor. While the sidecar loads, rebuilds or failed to
  attach, a namespace over `flat_max_vectors` (200000) never loads the
  exact scan's float32 matrix: sweeps and selective filters are answered
  exactly from SQLite, other queries skip the vector lane
  (`memd_vector_lane_skipped_total{reason="ann_rebuilding"}`) and are not
  cached. Sidecar load (at open) and final save (at close, evictions
  included) run on background threads; usearch holds the GIL for them, so
  the process pauses ~100 ms per save or load at 200K vectors (a memory
  copy: files up to 256 MB are read and written outside the GIL).
  Sidecar files and published images are checksummed (blake2b) and
  verified before usearch reads them; a corrupt file, or a process that
  died while usearch was loading one, is rebuilt from SQLite instead of
  crashing every restart. A snapshot install starts a new local vector
  lineage. Writes still queued for the index are searched exactly
  (read-your-writes); find_ids sweeps stream exactly from SQLite; every
  vector path admits only live rows; after each build poorly linked nodes
  are re-inserted and at least 100 candidates are re-ranked exactly, so
  independent rebuilds answer identically.

### Fixed - data integrity / security
- **A crash inside a namespace key shred no longer bricks the name.** The key
  file was overwritten in place and then unlinked; a crash in between left
  random bytes as `ns-<ns>.key`, and every later open of that namespace name
  failed as a wrong root key. The file is now renamed out of its name before
  it is overwritten, and interrupted shreds are finished when the keys
  directory is next loaded (crash oracle seed 15).
- **A wrong encryption key destroyed the data it could not read**
  (predates this release). A valid key that is not the one the data was
  written with - another deployment's `keys/` directory restored over this
  one, a replaced `root.key` - opened a namespace whose data lived in
  compacted segments as EMPTY: every decrypt failure was swallowed and read
  as corruption, the segments were skipped, and the next compaction deleted
  them. Restoring the right key then served nothing. WAL frames were cut off
  as a "torn tail" the same way, ops too, and a restore without the keys
  directory minted a fresh key over the existing data. Now a complete WAL or
  ops frame, or a segment, that does not authenticate under the key in hand
  is a key-custody failure, not damage: the open raises `KeyCustodyError`
  (`memd.storage.crypto`; decryption no longer surfaces cryptography's bare
  `InvalidTag`) and nothing is truncated, rewritten or deleted, and no key
  is created (a root key too is only created with the first data key it
  wraps) - put the right keys back and the namespace opens with everything.
  Rotation, compaction, migration and export refuse the same way instead of
  folding past such data. The namespace manifest now carries a fingerprint
  of its data key (`key_check`: HMAC-SHA256 under the key of a fixed label,
  128 bits; it reveals nothing about the key), checked before an open reads
  or repairs anything - so a warm open that replays nothing refuses a wrong
  key too, and never mints a key for a namespace that has encrypted data. A
  namespace written by an older version has no fingerprint and is probed:
  its encrypted objects (WAL frames, ops records, segments, and the
  checkpoint the manifest names) are tried until one decrypts, and the key
  is refused only if none does - a damaged segment does not make the right
  key look wrong. The fingerprint is written only once the key has
  decrypted something, or when nothing encrypted exists yet, so a wrong key
  never stamps its own over data it could not read. v0.2.0 ignores the
  field. An encrypted namespace opened with encryption off is refused as
  well: by its fingerprint, or - a namespace an older version wrote - when
  none of its data parses as plaintext (one open and close of such a store
  with encryption off, no write, cut its WAL off and emptied its ops log:
  acked records lost, an acked delete undone). Only a frame cut short by
  its length prefix is a torn tail and still repaired: a complete WAL or ops
  frame that does not read - does not decrypt, or does not parse, with
  encryption on or off - is never cut off or folded away, and the refusal
  says which it is: the key does not match, a ciphertext read with
  encryption off, or a frame damaged under the right key (with its byte
  offset; [SECURITY.md](SECURITY.md) has the recovery procedure). Legacy
  plaintext frames and segments (written before encryption was on) still
  load. Once the key is proven, a segment that still does not authenticate
  or parse is damage: it is still skipped by reads - and compaction now
  keeps it, quarantined in place (`"unreadable": true` in the manifest,
  `memd_segments_quarantined_total`), instead of deleting it. The deletes
  such a compaction cannot apply to it ride on in its output's header, and
  a hard delete among them stays pending (`pending_hard_deletes`,
  `memd_pending_purges`; not counted in `hard_deleted_purged`) until a
  compaction that reads the segment again purges it: a repaired segment
  never serves a deleted or hard-deleted record again. Refusals count in
  `memd_key_custody_refusals_total`; a refused open releases the
  namespace's lock or lease and its index handle, so it opens again, in
  the same process, once the keys are fixed.

### Fixed
- `test_mcp_budget_clamped` skips when the optional `mcp` extra is not
  installed (it failed with `ModuleNotFoundError`), like `test_mcp.py`.
- The flat vector scan returned nothing for a sweep-size limit (>= 1024)
  with no restrictive filter.
- The flat vector scan's matrix now follows every eligibility change made
  after it loaded. A record unquarantined (by hand or by the rotate-time
  quarantine expiry) or restored by a re-add was invisible to the default
  vector lane and its sweeps until a compaction; a re-embedded record kept
  its old vector beside the new one; and rows that stopped being live
  stayed in it, so enough of them near a query crowded every eligible row
  out of its windows.
- A usearch sidecar graph loaded from a file or snapshot stays on
  probation: the loading marker is kept until it has served 200 searches
  or 300 s without damage (a clean close clears it), so a graph that
  crashes the process only in a real query is rebuilt at the next open
  instead of crashing every restart. Its bookkeeping (count, dims,
  connectivity, kind, capacity, levels, edges) is checked at load, and its
  first answers are re-checked against the exact scan in the background:
  recall below 0.8 rebuilds it (`memd_vector_index_corrupt_total`
  `source="structure"` / `"recall"`).
- The sidecar's post-build repair pass no longer re-inserts every
  duplicate vector, only those a search cannot reach: a self-search
  answered by an identical twin is repeated top-16 and counts as found
  only if it returns the node itself (30% duplicates at 50K x 64: ~300
  re-inserts instead of ~15200, repair 1.2 s instead of 5.3-6.2 s). A
  twin alone was not enough - an unreachable duplicate stayed invisible
  to a scoped search that drops its twin (another user's copy, or one
  quarantined or deleted since): 1-19 misses in 6000-9000 such searches,
  now none, and none at three copies either (12-30 before).
- Vector-lane searches no longer stall behind a snapshot publish and a
  write backlog (p99 9-16 s, max up to 38 s, under a publish loop, a bulk
  writer and 4 writer-searchers; now 0.4-0.5 s): the sidecar's search lock
  is phase-fair, the SQLite image is copied from a pinned read snapshot
  with no lock held, and the read-your-writes pass filters in SQL only the
  queued rows that can make the page. A hard-delete purge that scrubs the
  index meanwhile aborts that copy (its image predates the purge and is
  never published), waits for it to let go without the index lock, and
  retries until the WAL is truncated; it no longer gives up after the busy
  timeout, which left the erased text and vectors in the local SQLite
  file until the next open.

### Changed
- **The S3 owner lease is a compare-and-swap** on its ETag for every write
  after the create (refresh, stale reclaim, heartbeat): of several nodes
  reclaiming one stale lease exactly one wins, and a holder that stalled
  between reading and renewing fences itself instead of overwriting the new
  owner's lease. A holder that cannot renew for 2/3 of the TTL refuses to
  write (`LeaseLostError`, a `RuntimeError`); taking over a stale lease
  burns the next part of the WAL/ops/audit logs so a stalled previous
  holder's resumed append conflicts instead of landing unseen; a namespace
  that fails to open releases its lease; `MEMD_LEASE_TTL_S` sets the TTL for
  `s3://` roots. Endpoints without conditional writes keep the old
  behaviour.
- With `local` keys on an `s3://` root, a node that has no key for a
  namespace that already has encrypted data refuses to open it
  (`KeyCustodyError`, the manifest's key check or a probe of the data - see
  "A wrong encryption key destroyed the data" above) instead of minting a
  new key - which made the existing data unreadable and wrote new data under
  a different key. With a remote provider the key is resolved when the
  namespace opens, and one is never minted for a namespace that already has
  a manifest; `MEMD_KEYS_ALLOW_MINT_EXISTING=1` overrides that (e.g. a
  namespace written unencrypted).
- **Conditional writes for every object rewritten in place**:
  the manifest commit, the migration report, the audit checkpoint sidecar,
  the key-custody marker, wrapped-key rotation, the cluster registry and the
  lease release (a CAS'd "released" tombstone instead of read-then-delete)
  use compare-and-swap - S3 If-Match / If-None-Match, emulated under the
  process lock on a local root. A failed precondition on the manifest
  fences the namespace (`LeaseLostError`, 503 `lease_lost`), never retried.
  A takeover rewrites the manifest before replay; log deletes after a commit
  are bounded to what the commit read, and part numbers never go backwards.
- **Handoffs no longer lose acked writes** (found re-verifying multi-node): the
  S3 store's part counters were cached per process, so a node taking a
  namespace back (A -> B -> A, no fault needed) numbered new parts below the
  ones written meanwhile, and a retaking node failed writes with "append
  conflict". Every (re)acquisition now re-seeds from the bucket and the
  manifest's recorded per-log high-water mark (`log_hw`); the takeover fence
  takes the next slot above every part; an incomplete takeover releases with
  an "aborted" (not clean) tombstone; buffered audit entries are flushed
  before a lease is released.
- **A retaken namespace no longer serves what other nodes deleted**: a node
  taking a namespace back kept its local index cache and replayed only past
  its old watermark, but a compaction another node ran meanwhile had retired
  the deletes it folded - soft and hard deletes (purges) came back through
  GET and search while export was right. The manifest now records the
  `lineage` of the tenure that opened the namespace last; a cache is caught
  up only in its own lineage, and any other is deleted - file, WAL and
  tantivy copy and the usearch sidecar's files, so purged text and vectors
  go with it - and rebuilt from the snapshot plus the tail. An open
  killed between committing its lineage and stamping its cache (a crash in a
  usearch sidecar load lands there) keeps that cache: a pending stamp,
  written once the replay is flushed, says it is current for that lineage. A clean release racing a heartbeat renewal no
  longer leaves the lease live (the next node waited out the TTL and took
  over); a local data key wrapped by another root key raises
  `KeyCustodyError`, not a raw `InvalidTag`.
- **Key custody fails closed on every root and under every provider**: an
  unreadable custody marker refuses the open; the data-key check and probe
  above hold for remote providers too - a `keys/<ns>.dek` object that
  unwraps fine but is another deployment's (a restore mix-up) is refused
  before anything is read, nothing deleted (the key check fingerprints the
  data key, not its wrapping, so it stays valid across `memd keys migrate`
  and `memd keys rotate`); a key-custody refusal answers REST
  `500 key_custody`.
- An invalid namespace name is answered before any cluster routing; a single
  server no longer imports the cluster module; a refused open of a
  namespace that does not exist leaves no lease object behind.
- REST: a namespace another process holds answers `503 not_owner` (with
  `Retry-After` and `X-Memd-Not-Owner`) instead of `500`; a lease lost
  mid-request answers `503 lease_lost`.
- `MEMD_STATE_DIR` (optional; required in cluster mode) moves the server's
  own state - `keys.toml.json`, the hosted admin database - out of the data
  root. Unset, nothing moves.
- The `dev` extra now includes `moto[server]` (KMS for the key-provider and
  multi-node tests).
- `MEMD_S3_ACCESS_KEY` / `MEMD_S3_SECRET_KEY` set bucket credentials apart
  from the `AWS_*` chain (a MinIO/R2 bucket beside AWS KMS).
- Deploy: `docker-compose.yml` (MinIO + 3 memd nodes + optional Vault) and a
  `fly.toml` template (not deployed); the image takes
  `--build-arg MEMD_S3=1` for boto3 and has a `/state` volume.

## [0.2.0] - 2026-09-26

First release evaluated on real data: LongMemEval (ICLR 2025), not memd's synthetic
suite. Session retrieval ndcg@5 on LongMemEval_S dev: 0.727 (0.1.0) -> 0.866 (zero-key
default) -> 0.955 (with the Jev reranker). See [BENCHMARKS.md](BENCHMARKS.md).


### Added
- **TypeScript SDK `memd-engine`** ([sdk-ts/](sdk-ts/README.md)): a typed
  client for the REST API with zero runtime dependencies, shipped as ESM and
  CJS. It runs on Node >= 18, Bun, Deno and Cloudflare Workers, and its
  methods mirror the Python `HostedMemory`, including `pack`/`observe`.
  Errors are typed per status and carry the server's `code`. A forget
  confirm made from its preview sends the preview's `fingerprint`.
  Idempotent calls are retried with backoff, honoring `Retry-After`;
  writes are not, because the API has no idempotency key.

### Fixed
- **tantivy lane: a write after hard-deleting the newest rows was never
  indexed.** SQLite reused their rowids below the accelerator's watermark.
  Rowids are now never reused (a high-water mark committed with the delete);
  indexes of the previous version are rebuilt once on open.
- **tantivy lane: tokens of 40+ bytes were dropped** (`en_stem`'s length
  filter): hashes, long ids and unspaced CJK are now indexed; a query term
  near tantivy's 65,530-byte term limit is served by FTS5.
- **tantivy lane: overwriting an existing id** (`memd import --native`) now
  re-indexes it; the old text and scope no longer match.
- **bm25 lane: tied scores are ordered by content** (score, -t_event,
  content hash, id) on both backends, including where the limit cuts a tied
  group; FTS5 used to return ties oldest-first and tantivy newest-first. With
  tantivy the top-k is deterministic for the same operation history *and
  commit schedule*, not across commit rhythms: its BM25 statistics count
  deleted and superseded docs until their segments merge, so two near-equal
  docs can swap. (Re-scoring tantivy's window in FTS5 would remove that, at
  11 ms p50 / 51 ms p95 per query at 20K docs against 0.6 ms for the window.)
- **tantivy lane: a short window widens once, then FTS5 answers.** On
  templated data a tie group filled every window, and the lane widened
  60 -> 240 -> 960 -> 3840 -> 4096 (47-54 ms) before falling back to FTS5
  (8-16 ms) anyway; the tantivy share is now 2-3 ms.
- **tantivy failures**: only damage (I/O, missing or corrupt files, a panic)
  rebuilds the index, into a fresh directory, with exponential backoff; other
  errors send that query to FTS5. It is never disabled until restart;
  `stats()["lexical"]` counts every rebuild and shows `failures`,
  `failures_total` and `retry_in_s`. The failure history survives a
  successful rebuild and decays after 10 minutes without a failure, so damage
  that only shows at search time backs off (3 rebuilds in 12 s, not 6).
- **Reranker calls are bounded**: at most `max_inflight` (default 8) run at
  once, timed-out ones included; past that a search skips reranking
  (`reason="busy"`), and a call whose deadline passed while queued never
  sends its texts; a Jev request also re-checks its deadline right before it
  is sent (checked only before the ~1-1.5 s client build, texts could leave
  0.7 s after their search returned). Until the Jev client is built, in the
  background, searches skip reranking (`reason="warming"`). A
  `BaseException` from a reranker no longer escapes search (KeyboardInterrupt
  and SystemExit still propagate).

### Added
- **`memd migrate --report <data_root>`** (and
  `StorageEngine.migration_report()`): JSON, per namespace - its store
  format, whether its migration is pending, the ids whose ledger delete was
  kept live on ambiguous evidence (with the reason), the deletes recovered
  and applied, and the losses an older version left that cannot be
  recovered (batch/forget deletes the ledger logged as a count; records
  served that the old local index had no row for; ledger entries past a
  chain break). Read-only: a pending namespace is previewed, never
  migrated, locked or written. See Upgrade notes.
- **Reranker plug-in** (`memd.query.rerank`): the top-30 of the bm25 lane
  (plus the vector lane with a real embedder) is reordered by a relevance
  judge. `reranker` / `MEMD_RERANKER` = `auto | none | jev | local`; `auto`
  picks Jev (TypeSafe System One, `pip install "memd[jev]"`) only when
  `TYPESAFE_API_KEY` is set, otherwise none - no key, no egress. With Jev
  active the query and the top-30 candidate texts are sent to TypeSafe's API
  (SECURITY.md). One request per query, one Noul per candidate, chunks of 25
  issued concurrently, 1.5s total deadline. Any error, timeout or malformed
  answer keeps the unreranked order and counts
  `memd_rerank_fallback_total{reason}`; search never fails because of it.
  `local` is a fastembed cross-encoder (default `BAAI/bge-reranker-base`),
  loaded in the background. LongMemEval_S session ndcg@5: bm25 0.891 ->
  bm25 + Jev 0.954 (experiment 015).
- **Gated evidence packing**, experimental and opt-in (`pack_mode="gated"`;
  `auto` = ranked with every reranker): the context holds only the
  candidates a calibrated reranker judges relevant (p >= `rerank_gate`,
  default 0.5, else the top 3) plus the turn before and after each in the
  same session, grouped by session under a session-date header,
  budget-capped, with the same provenance fencing. Experiment 018: equal QA
  accuracy to top-k packing at 27% fewer tokens over a 100-candidate
  shortlist; over the product's top-30 it drops second evidence sessions
  (experiments 020/021, Jev: session ndcg@5 0.906 / recall_all@5 0.803 gated vs
  0.955 / 0.928 ranked), so it is not the default.
- **tantivy lexical accelerator** (`pip install "memd[fast]"`,
  `lexical_backend` = `auto | fts5 | tantivy`). A derived index fed in the
  background; FTS5 stays the synchronous source of truth, so the write ack
  is unchanged and unindexed writes are served from FTS5. Rebuilt in the
  background when missing, corrupt, foreign or not closed cleanly; removed
  on crypto-shred. `bench/lexical_bench.py` measures it filtered, through
  `Memory.search`.
- **Nightly real-data gate**: `bench/lme_gate.py` runs 60 fixed LongMemEval_S
  questions (10 per type, dev split) through `Memory.search` and fails below
  session ndcg@5 0.80 (hash embedder, no reranker);
  `.github/workflows/nightly-gate.yml` runs it nightly and skips offline.
- **Crash oracle** (`tests/fuzz/test_crash_oracle.py`, marked `slow`: skipped
  unless `MEMD_RUN_SLOW=1` or `-m slow`; `MEMD_CRASH_SEEDS` picks seeds):
  randomized mixed workloads killed at random store calls - inside rotate,
  compaction, the format-1 migration, garbage collection, the index scrub,
  or by SIGKILL on a timer - then checked against an fsync'd journal of
  what was acknowledged, warm, cold, rebuilt and compacted, through export,
  and for hard-deleted text left in any file.
  `.github/workflows/nightly-crash-oracle.yml` runs 30 seeds nightly.
- **S3-compatible object store backend** (`pip install "memd[s3]"`,
  `Memory("s3://bucket/prefix")`) for AWS S3, Cloudflare R2, MinIO and Ceph.
  S3 has no append, so each append is its own immutable object and the logical
  object is their ordered concatenation: one durable write ack = one PUT, and a
  torn frame cannot exist. Single-writer is enforced by a lease rather than a
  file lock, since `flock` cannot see another machine. Exercised in CI against
  a real S3 server. This makes memd's hosted SLOs evidenced rather
  than aspirational - with the caveat that the measurements are against a
  server on loopback, so the latencies are a floor and the round-trip counts
  (1 PUT per write, 0 reads per warm search) are the durable claim.
- An `ObjectStore` contract suite that every backend must pass, with
  `LocalObjectStore` as the oracle. The interface previously had one
  implementation and therefore no specification.
- CI: tests on 3.11/3.12, the eval gate at three seed/scale configs, bandit,
  a clean-install smoke test, and a container smoke test. Benchmarks run
  nightly as informational artifacts and never gate the build.
- `POST /v1/ns/{ns}/reembed` - rebuilds the vector lane from raw. Previously
  CLI-only, which a hosted operator cannot reach on the node that needs it.
- Derived-index snapshots: compaction publishes a gzipped, encrypted image of
  the folded index, so a cold node restores it instead of re-folding every
  record. Cold open at 40K records: 2111ms -> 922ms.
- Per-namespace rate ceiling (`MEMD_NS_RATE_LIMIT_PER_MIN`), so a tenant can no
  longer multiply its quota by minting keys.
- Process resource gauges (RSS, fds, threads, CPU), per-request object-store
  I/O counts, per-stage search timings, and a bounded vector-health gauge with
  self-heal.

### Fixed - data integrity
- **A crash after an acked delete undid it** (soft or hard, single or batch;
  predates this release): recovery replayed the whole ops log before the WAL
  records, so a record deleted while still in the WAL was re-created by its
  own frame on the next open - hard-deleted content served again. Recovery
  now reproduces the acknowledged history in one order: every WAL frame is
  stamped with its seq (ops already carried theirs), and open, rebuild,
  rotate and compaction all fold one seq-ordered stream, a segment standing
  in for every event at or below its fold_seq. The same order fixes three
  siblings: a rotate dropped ops whose target lived in an older segment (a
  cache wipe, `rebuild_index` or a second node resurrected those records,
  and a due hard delete folded by a rotate was never purged); and frame seqs
  inferred from position hid a frame written after `[frame, op, frame]` and
  a restart from the replay watermark, losing it from the index on a crash.
  Data written by older versions is migrated once (next entry); older
  versions refuse the new format (see Upgrade notes).
- **Upgrading could undo deletes the old version had acked and still hid.**
  Older WAL frames carry no seq, and the old seq counter was rebuilt from
  the ops log after a crash, so it reused numbers; filling frame seqs into
  the gaps the ops leave put frames after their own tombstones (for
  `[add A, add B | crash | del B, add D, del D]` the first open served A, B
  and D; the old binary's own warm open served A). Each namespace in the
  old layout (store format 1) is now migrated on its first open: its WAL and
  ops log are folded into one segment in the order the seq counts prove -
  gap-filled when every seq reconciles, otherwise every frame before every
  op, and never with a record copy ingested before a delete placed after
  it - so a delete wins wherever the order is ambiguous (logged as a
  warning). Deletes and supersedes an old rotate dropped from durable data
  but the node's local index still applied are kept too. The migration
  commits with one manifest put and changes nothing it reads before it -
  neither the old layout nor the local index: a crash (or a failed put, say
  ENOSPC, and a retry) before the commit leaves both in force and the next
  open migrates again to the same result; a crash after it leaves only log
  residue the next open removes. (It used to wipe the local index before
  the commit, so a migration killed at its segment or manifest put lost the
  only record of those deletes and resurrected them for good. Killed at
  every write of the migrating open, for stores written by three older
  builds: 36, 36 and 44 of 120-124 runs ended with more records than an
  uninterrupted migration; now none.) The same fix covers a downgrade, a
  crash and an upgrade.
- **An upgrade served hard deletes the older version had lost from durable
  data** (a compliance failure: the old version's warm open hid them). It
  recorded a hard delete in its local index by removing the row, so when it
  was killed between a fold's ops-log delete and its re-append of the
  pending hard deletes, the delete survived nowhere the migration read. The
  migration now also reads the namespace's audit ledger - read-only,
  decoded like the engine reads it (encrypted too) - and applies a
  `hard_delete` or `delete` entry to a record durable data still holds
  (last in history; a hard delete no durable op still schedules gets a
  purge due now) only on unambiguous evidence: the hash chain verifies up
  to the entry; the entry is this namespace's (no released build wrote a
  namespace field and v0.1 filed every namespace's entries in the default
  namespace's ledger, so no other namespace under the data root may hold
  the id); durable data no longer has a delete op for it (if it does,
  nothing was lost, and replaying that op in its place keeps a restore that
  followed it); and nothing says the id was written after it - no later
  ledger entry for it or restore marker, no copy ingested after it, no copy
  in the WAL or in a segment a rotate wrote after it, the old local index
  not still serving it, and the entry not dated after the logs were last
  reset (no fold since could have lost it) or in the future. Anything else
  keeps the record, logs a warning with its id and the reason, and lists it
  in the migration report (`memd migrate --report`, see Added). (The first
  cut applied every entry: a record deleted in one namespace and restored
  into another was deleted by v0.1's misfiled entry, and a restore after a
  delete in the same namespace was deleted again.) On the recorded crash
  histories that lost a hard delete (replayed through the old versions'
  facade: 2, 2 and 3 runs on the three builds) the upgraded store serves
  what the old warm open served, warm and cold; the purge runs as the
  namespace opens and the text is in no file; a cold upgrade also keeps the
  soft deletes an old rotate dropped, which the local index used to be the
  only record of.
- **An upgrade deleted records restored after their delete.** A
  full-fidelity restore (`memd import memd`) writes the original id and
  ingest time again; the migration placed any copy ingested before a
  delete on its id before that delete, so the restore was deleted, and a
  hard-deleted id re-added with a fresh ingest time lost its re-add as well
  (the hard delete op carries a deadline, not a time). A copy of an id that
  already had one (an earlier frame, an older segment) now keeps the place
  the seq counts give it - after the delete, it is the restore - unless a
  first copy had to be moved before its own delete, which proves those
  places wrong; a hard delete takes its tombstone's time. The old
  versions' own stores with a restore or re-add after a soft and a hard
  delete, same namespace or across two: the upgrade serves what the old
  warm open served (it deleted the restores on all three builds before).
- **A cold open served soft deletes acked since the last index snapshot.**
  A snapshot was installed whenever it was newer than the last purge, but a
  compaction retires the tombstones it applies - the records they deleted
  are simply absent from its output - so an image taken before it still
  held them as live rows and nothing replayed deleted them again (200 of
  200 acked deletes back, and reads disagreeing with export, when deletes
  took a namespace under the 2,000-record snapshot floor so the compaction
  published no new image; 30 of 30 with a kill between the compaction's
  commit and its publish). The manifest now records the newest compaction
  (`compact_seq`); the compaction's commit unreferences the snapshot it
  outdates, a snapshot is published only if the image covers both the
  newest compaction and the newest purge (scrubbed to it, too), and open
  checks the image's own watermark before it replaces the cache. A
  rotate's checkpoint does not outdate a snapshot: its output carries the
  effect of every op it retires, and replay catches the image up.
- **A crash inside a compaction whose output was empty resurrected what it
  deleted**: with no segment referenced, orphan adoption re-adopted every
  segment the compaction had replaced on the next cold open. Adoption now
  requires positive evidence - rotate, compaction and migration commit the
  name of the segment they wrote in the same manifest put as the segment
  list (an explicit empty checkpoint when they wrote none) - and any other
  unreferenced segment is never read.
- **A crash inside a compaction kept a hard delete's bytes past the
  purge deadline**: the segments and the index snapshot it had replaced stayed on
  disk for good. Open, every compaction that purges and a clean close now
  delete every unreferenced segment and index snapshot provably older than
  the newest checkpoint (written under an earlier manifest generation; a
  segment also folded at or below its seq; anything a writer may still own
  is never touched), under the namespace's lock or lease, with a
  `segment_gc` / `snapshot_gc` audit entry per deletion and
  `stats()["segments_collected"]` / `stats()["snapshots_collected"]`.
  Collecting at open only let an orphan a crash left (a segment or snapshot
  written but never committed - as new as the checkpoint at that open) keep
  hard-deleted text past the purge that followed until the process
  restarted. The temp file a put killed before its rename leaves (a
  segment's records, in plaintext when unencrypted) is deleted the same way:
  temp names carry a per-process tag, and the owner deletes any that is not
  its own.
- **Hard-deleted text survived in the local index cache and its snapshot.**
  Deleting a row left its FTS5 terms in older segments, its bytes in freed
  pages and its page images in the SQLite WAL, and a snapshot published
  before the purge kept serving it to cold nodes. Index connections now run
  with `secure_delete=ON` and new cache files with incremental auto-vacuum;
  a compaction that purges hard deletes then merges the FTS5 index, vacuums
  the freed pages, truncates the WAL and rebuilds the tantivy copy, and
  drops a snapshot older than the purge. A node whose cache or snapshot
  predates a purge (a kill mid-compaction, a node that was offline) does
  the same on open. Write ack unchanged (`add_events` of 50: p50 11.4-12.0
  ms before, 11.6-12.0 ms after); the scrub costs 70 ms at 20K records.
- **A torn ops-log tail was never repaired** (only the WAL's was): a delete
  acked after it was invisible to a cold open and dropped by the next
  rotate. Open now cuts a torn tail off, durably, before anything is
  appended; a failed append is cut back before the next op; and ops an
  older version acked behind a torn record are recovered by resynchronizing
  on the next frame that parses as a later op.
- **Two processes on one data root silently destroyed acked data** (8 of 150
  writes lost, measured). A second writer now fails fast with
  `NamespaceBusyError`.
- **A write acked after `compact()` was lost on restart** - compaction unlinked
  the WAL while the log writer held its fd, so later appends went to a ghost
  inode. This predated every prior release.
- **Group commit acked writes that no fsync covered** (160 false acks, up to
  3108 bytes) - the durability watermark was published after the fsync instead
  of captured before it.
- A due hard-delete purge ran a full-namespace compaction inline on the next
  ordinary write: 804ms write ack at 20K records, now 6.9ms on a maintenance
  thread. The hard-delete purge guarantee is unchanged.
- **A purge that came due while the process was down waited for a write.**
  Only a write to the namespace checked the purge deadline, so on one that
  only served reads - or right after an upgrade that recovered hard
  deletes from the ledger, due at once - the text stayed on disk past the
  deadline. Opening a namespace now hands a due purge to the maintenance
  thread immediately (the default namespace at startup, any other on first
  use).
- A clean close or an LRU eviction of a namespace listed its objects (to
  collect garbage) while holding the engine-wide lock, stalling every other
  namespace's open for that store round trip. It now runs under the
  namespace's own lock only, and a reopen of that namespace waits for it.
- A clean `close()` discarded queued embeddings (1 of 40 vectors kept, now 40).
- ABBA deadlock between namespace destroy and engine shutdown.
- A segfault when the index closed under a live reader.

### Fixed - retrieval correctness
- **The BM25 lane did not rank by BM25.** For natural-language questions the
  AND tier almost never fired (0 of 376 LongMemEval questions), and the OR
  fallback re-ranked an *unordered* 320-row window by distinct-term coverage,
  with no IDF and no TF. It is now one FTS5 `ORDER BY bm25()` query, filtered in
  SQL. Lane-alone ndcg@5 went from 0.739 to 0.891 on LongMemEval_S and from 0.241 to 0.884
  on LongMemEval_M, and it was also 78-85% of search CPU.
- The time lane returned the newest rows for *every* query. It now runs only on
  recency intent ("recently", "latest", ...) or an explicit time bound (+0.048 ndcg@5).
- The stopword list contained words fitted to the synthetic test generator
  ("session", "number", "notes", "agreed", ...), silently dropping real query
  words. Removed, from both the BM25 and the hash-embedder paths.
- Ranking depended on the wall clock: recency was scored against `now()` and
  then quantized, so memories a few years old collapsed into shared score
  tiers. `now` is now data-relative (or `as_of`), and ordering uses the exact score.
- Retrieval was nondeterministic: re-ingesting identical data changed the
  top-10 for ~23% of queries (ULID/ingest-time tie-breaks). Tie-breaks are now
  content-derived; a separate-process rerun is identical on 126/126 questions.
- `forget()` over-deleted under real embeddings: its fixed 0.35 cosine
  "strong match" floor sits below bge-small's median for *unrelated* strings.
  The floor is now per-embedder (hash 0.35, bge 0.85), with a margin check.
- The embedder silently changed with installed packages. Selection is now
  explicit (`embedder` / `MEMD_EMBEDDER`), reported in `stats()`, and the
  model loads lazily and is shared per process (`Memory()` no longer blocks
  on a model load; an open/close cycle no longer grows RSS by ~67 MB).
- `load_real` did not read the real LongMemEval format (it yielded zero events).
- The BM25 lane discarded its own exact matches when it found fewer than ten,
  and its bounded window counted rows *before* filtering, so eligible records
  were starved out entirely (0 of 5 returned; now 5 of 5). A routine bulk
  delete made every survivor invisible.
- A query-plan inversion made the lexical lane 22 seconds at 10K records.

### Fixed - security
- An encrypted audit ledger silently skipped COMPLETE frames that failed to
  decrypt, so junk appended at the end left `verify()` True. Such frames now
  fail verification; a torn final frame (crash mid-append) is still tolerated.
- **Exports contained deleted records.** `export_jsonl` (`memd export`,
  `POST /v1/ns/{ns}/export`, the SDK) dumped stored copies with no op
  applied: soft- and hard-deleted records came back out (444 across 69 of
  100 crash runs) until a compaction purged their bytes, and superseded
  facts lost their supersedence. An export now holds exactly what reads
  serve - deleted and hard-deleted records are left out, including while a
  purge is pending; superseded and quarantined records stay, with their
  flags. The other bulk paths were audited: import only writes, re-embed
  and the index snapshot read the op-applied index, and `load_all_records`
  is documented as a raw inspection API.
- **A record captured with only a session id was visible to every other user**
  in the namespace. Session is now the private leaf of the scope hierarchy.
- Audit entries were filed under the facade's default namespace, putting one
  tenant's record ids in another's exportable SIEM trail.
- The audit hash chain reset on every reopen under encryption, so `verify()`
  returned False forever after the first restart.
- **The audit chain was forgeable by anyone who could write the store**: a
  forged entry re-chained with plain SHA-256 - or a whole plaintext ledger
  put where the encrypted one was, which the reader passed through -
  verified. An encrypted namespace's ledger is now chained with HMAC-SHA256
  under a key derived from the namespace's envelope key (entries say
  `"alg": "hmac-sha256"`); an unkeyed entry after a keyed one, and a
  plaintext ledger object in an encrypted namespace, break the chain.
  Without encryption there is no key: the chain stays unkeyed SHA-256,
  which shows damage and naive edits, not a deliberate forgery. Ledgers
  written before (unkeyed entries) still verify by the unkeyed rule and
  continue keyed.
- `/metrics`, `/v1/metrics/json` and `/v1/status` returned the whole fleet's
  telemetry and namespace inventory to any authenticated key.
- A wrong-namespace 403 was booked as an authentication failure, letting any
  valid key lock a chosen client bucket out of the entire API.
- A crypto-shredded namespace could be resurrected - with a fresh data key - by
  an in-flight snapshot or a late audit append.
- Interactive docs and the OpenAPI schema are no longer public by default.
- `kinds` is bounded and validated; the Dockerfile no longer masks a failed
  core install.

### Fixed - REST API
- **A confirmed `forget` ignored `as_of` and `kinds`** (data loss): only
  the preview applied them, so a preview filtered to `kinds: ["fact"]`
  followed by the confirm deleted every kind the query matched. The
  confirm (`POST /v1/ns/{ns}/forget`, `Memory.forget`, the SDK) now applies
  exactly the preview's filters, and the preview returns a `fingerprint`:
  a confirm that passes it back is refused with 409 (`preview_mismatch`)
  and deletes nothing if the matches changed since.
- **A hard `DELETE` of a soft-deleted record answered 404**, so its text
  could not be purged through REST: hard delete now accepts it.
- **`?history=true` served soft-deleted content** until a compaction purged
  it. Deleted records are no longer returned by `GET .../memories/{id}` or
  in a `history` chain (superseded versions still are), unless an
  override-capable key passes `include_deleted=true` (403 otherwise).
- 429 responses carry `Retry-After` (whole seconds).
- `DELETE /v1/ns/{ns}` on a namespace that does not exist answers 404 (it
  used to create it, shred it and answer 200).
- Error bodies carry a machine-readable `code` next to `detail`
  (`validation_error`, `unauthorized`, `forbidden`, `not_found`,
  `preview_mismatch`, `rate_limited`, ...); `detail` is unchanged.

### Fixed - observability
- **Every latency quantile in the system was the mean.** Millisecond values
  were recorded into second-scale buckets, so no observation was ever bucketed
  and p50/p95/p99 all collapsed to the average. Durations are now measured,
  named and bucketed in milliseconds throughout.
- `bench/slo_bench.py` graded the retrieval SLO on memd's self-reported latency
  while ~87% of its samples were cache hits replaying a stale value.
- `snapshot()` held the global metrics lock across the whole quantile
  computation, stalling every hot path for the duration of a scrape.

### Changed
- The hash embedder's "vector" lane is no longer fused into ranking
  (`fuse_vector` = `auto | true | false`; `auto` fuses only a real
  embedder). Once bm25 ranked by bm25 it cost ~0.07 ndcg@5 on LongMemEval.
  Hash vectors are still computed: forget() and dedupe use them.
- The hash embedder is now `hash-ngram-384-v2`: patch 2 changed its features
  but not its name, so older vectors were never re-embedded. The open-time
  vector-health check now flags them and the maintenance thread re-embeds.
- The process-wide model cache is keyed by (kind, model): the local
  cross-encoder shares it with the local embedder.
- Local ONNX models (embedder and cross-encoder) run with
  `embed_threads` / `MEMD_EMBED_THREADS` intra-op threads, default
  min(4, cores // 2), instead of every core (throughput collapsed to ~4
  vectors/s at load 35 from oversubscription). Embedding batches are sorted
  by length and text is cut at `embed_max_chars` (2000; 0 = off): a batch
  pads to its longest member, and raw bge-small managed 1.2 turns/s batched
  vs 3.4 one at a time on LongMemEval turns.
- Write amplification: FTS5 no longer stores a second copy of every record and
  vectors are stored at half width. 800B records 7.29x -> 5.02x; 4KB 2.80x.
  The write-amplification SLO's flat 3x bar is amended to a record-size-aware
  one, with the arithmetic - a dense vector is a *fixed* cost per record, so a
  flat ratio stated per raw byte is unreachable below ~4KB at any embedding
  dimension.
- Audit ledgers are per-namespace, O(1) to open, and bounded in size.
- Index schema v1 -> v2, migrated on open. No re-embed required.

### Upgrade notes
- **The first open of each namespace migrates it** to store format 2, once:
  its WAL and ops log are folded into a segment, the node's local index is
  rebuilt from durable state and its file vacuumed once (vectors re-embed
  in the background, as after a cache loss), and the old index snapshot is
  dropped (the next compaction
  publishes a new one). That open costs O(namespace) and holds only that
  namespace's lock: other namespaces open, serve and close meanwhile (the
  whole open used to run under the engine-wide lock - 25 s at 120K records
  during which no other namespace could be opened). Its phases are logged at
  INFO. A local index built by a pre-release format-2 build is rebuilt once
  on its first open by this version.
- **Upgrade on the node that holds the local cache** (`<data>/_cache`, or
  `local_dir` with S3). Older rotates dropped some deletes and supersedes
  from durable data; the old local index still applies them, and the
  migration keeps what it proves. It is also what lets the migration tell
  a lost delete from one the old version never applied (a live row keeps
  the record). A first open without that cache recovers only the deletes
  the audit ledger unambiguously names (see Known limitations), not the
  supersedes (an old cold open served all of them again too).
- **Run `memd migrate --report <data_root>` before and after upgrading**,
  on that node, with the service stopped. Before: the new binary previews
  every namespace still in the old format without changing anything -
  which ledger deletes it would apply, which it would keep live as
  ambiguous and why, and what cannot be recovered. After: the same report
  for what each namespace's migration did (it is written with the
  migration). Review `ambiguous_deletes` (records kept live; delete them
  again if they should be gone) and `legacy_losses` (deletes an older
  version lost that no evidence names - re-issue them if you know them).
  Migration warnings are also logged, with the ids.
- **No downgrades.** Once this version has opened a namespace, older
  versions stop at its manifest with `ValueError: invalid literal for int()
  ... 'memd store format 2: ... downgrades are not supported'` and change
  nothing - reading it would ignore the deletes segment headers now carry,
  and their next compaction would make the resurrection permanent. Back up
  the data root first if you may need to roll back. A namespace this
  version never opened stays readable by older versions; a newer format
  than this version reads raises `StoreFormatError`.

### Known limitations
- Search latency grows with namespace size under FTS5 (p50 15/44/114 ms at
  10K/50K/150K records on real turns); install `memd[fast]` (tantivy: 5.7/7.3/8.8 ms).
- Multi-session aggregation questions ("how many X did I ...") remain the
  weakest category end to end (see BENCHMARKS.md).
- The Jev reranker adds ~1 s per search (network) and sends candidate texts to TypeSafe.
- Single writer per data root, on every backend. `uvicorn --workers N` with
  N>1 does not work.
- Recovering deletes an older version lost from durable data is
  best-effort (see Fixed): it applies only what the namespace's audit
  ledger unambiguously names. A batch delete or `forget()` logged a count,
  not ids; with the default buffered ledger (`audit_flush_every` 32) a
  crash can lose the last entries; nothing past a break in the hash chain
  is applied - including v0.1 encrypted ledgers, whose chain restarted at
  every reopen (fixed in 0.2.0), so only their first session counts
  (logged as an error); an entry v0.1 misfiled from another namespace, or
  one for an id another namespace also holds, is kept live as ambiguous.
  Ledgers written before this release are chained with unkeyed SHA-256:
  anyone who could write an UNENCRYPTED store could have re-chained a
  forged delete, and one dated before the last fold that names a record in
  an older segment is indistinguishable from a real lost delete - with the
  old local cache present, a record its index still serves is kept.
  `memd migrate --report` lists what was applied and what was not.
- With the S3 backend, envelope keys stay local: a second node cannot decrypt
  the bucket. A KMS key provider is not built.
- BM25 tokenization is `ascii`, so CJK is not indexed by the lexical lane.
- Flat vector scan; no IVF/HNSW above the documented ~50K-vector ceiling.

## [0.1.0]
Initial engine: record schema with bitemporal supersedence and trust tiers,
WAL/segment storage with compaction and crypto-shred, hybrid retrieval
(BM25 + vector + entity + time, RRF-fused, budget-packed), async fact
extraction and consolidation, REST/SDK/MCP doors, and a frozen eval harness
with an adversarial ship gate.

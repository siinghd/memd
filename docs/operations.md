# Operations

This page tells how to run memd as a server, on object storage and on more
than one node. It also tells how to recover memd after a failure. The sections
below are the engine README and [SECURITY.md](security.md). The docs build
includes them here, so that they cannot become different.

## Several processes on one data root

{% include-markdown "../README-engine.md" start="## Several processes on one data root" end="## Object storage as the source of truth (S3-compatible stores)" %}

## Object storage (S3-compatible stores)

{% include-markdown "../README-engine.md" start="## Object storage as the source of truth (S3-compatible stores)" end="### Key custody: local, AWS KMS or Vault transit" %}

[`examples/06_s3_minio.py`](../examples/06_s3_minio.py) is a walk-through that
you can run against an S3-compatible store, for example RustFS.

## Key custody

{% include-markdown "../README-engine.md" start="### Key custody: local, AWS KMS or Vault transit" end="## Multi-node" %}

[Security: key custody](security.md#key-custody) gives the threat model of
each provider and the key binding. It also tells what crypto-shred can promise
with a shared KMS (Key Management Service) key, and what it cannot promise.

## Multi-node

{% include-markdown "../README-engine.md" start="## Multi-node" end="## Hosted mode & billing" %}

## Backups

This list tells what to include in a backup. It agrees with the rest of
this page and with [Security](security.md):

- **The data root** (the directory, or the bucket prefix). The object store
  is the source of truth. The SQLite index next to it is a cache, and memd
  rebuilds the index from the object store.
- **The keys, with the data, restored together.** With the `local` provider,
  the keys are the `keys/` directory (`root.key` and one key file for each
  namespace). This directory is in the data directory, or in `local_dir` for
  an `s3://` root. With `aws-kms` or `vault-transit`, the keys are the
  `keys/` objects in the store. If you restore data without its keys, or
  with the keys of another deployment, memd refuses it with
  `KeyCustodyError`. memd never reads it as empty.
- **Erasure and backups.** A backup that you made before a crypto-shred
  still contains the wrapped key of the namespace. Keep the `keys/` prefix
  under the retention that you promise for erasure, or do not include it in
  backups. [Security: key custody](security.md#key-custody) gives the details.
- **Hosted mode:** memd cannot rebuild `admin/admin.sqlite3` (orgs, keys,
  the usage ledger). Include it in the backup with the data root.
- **A portable copy:** `memd export --out backup.jsonl` writes the records
  of a namespace as JSON lines. `memd import memd --export backup.jsonl`
  restores such a copy. Both use the data root in `MEMD_DATA` (or `--data`).
  Stop the process that holds the namespace before an import. If the data
  root or the namespace does not exist, the export stops with exit code 1.
  The export replaces `backup.jsonl` only when it is complete, thus the
  directory of that file must be writable. Read the warnings of the export.
  They give the ids of the records that an import will refuse, because an
  earlier version stored a bad value. Correct or remove those lines before the import.
  If something kills an export, a hidden file `.backup.jsonl.*.tmp` can stay
  in that directory. It contains memory data: delete it.
- **A damaged or stale search index:** `memd rebuild-index` builds the index
  of a namespace again from the log and the segments, and then the vectors.
  Stop the server first.
- Do not attach long-lived readers to the index cache files. Examples are a
  backup tool that holds a read transaction, or an `sqlite3` shell. A
  hard-delete purge waits for them.

## Recovering from an unreadable log frame

{% include-markdown "../SECURITY.md" start="## Recovering from an unreadable log frame" end="## Hardening checklist for a real deployment" %}

## Hardening checklist

{% include-markdown "../SECURITY.md" start="## Hardening checklist for a real deployment" %}

## Hosted mode & billing

{% include-markdown "../README-engine.md" start="## Hosted mode & billing" end="## Doors (one engine)" %}

## Benchmarks and maintenance commands

{% include-markdown "../README-engine.md" start="## Ops" %}

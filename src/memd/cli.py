"""CLI: `memd serve --http|--mcp [--hosted] [--node-id N]`, `memd key create`,
`memd keys status|migrate|rotate`, `memd org`, `memd export`, `memd import
mem0`, `memd reindex`, `memd rebuild-index`, `memd status`, `memd migrate
--report`."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile


class _CliError(Exception):
    """A mistake the operator can correct: main() prints it as one line."""


def _data_root() -> str:
    """The data root when --data is not given: the one `memd serve` uses. A
    command with its own default wrote an empty backup of ./memd-data and
    reported success."""
    return os.environ.get("MEMD_DATA") or "./memd-data"


def _state_dir(args) -> str:
    """The directory of the server's API keys and hosted admin database, in
    create_app's order. A key written anywhere else is a key the server
    refuses - and one revoked anywhere else stays valid."""
    path = args.data or os.environ.get("MEMD_STATE_DIR") or _data_root()
    if path.startswith("s3://"):
        # not an error: a single server without MEMD_STATE_DIR reads the same
        # local directory, relative to where it was started
        print(f"warning: the API keys are not in the bucket but in the local directory "
              f"{os.path.abspath(path)}; set MEMD_STATE_DIR (for the server too) to choose it",
              file=sys.stderr)
    return path


def _namespaces_in(data: str) -> list[str]:
    """The namespaces of an existing data root. Read-only on a local root:
    opening a Memory creates the root, its keys and the namespace, so a
    mistyped name must be refused before one is opened."""
    if not data.startswith("s3://") and not os.path.isdir(os.path.join(data, "store")):
        raise _CliError(f"no memd data root at {data!r} (see --data and MEMD_DATA)")
    store, _ = _keys_store(data)
    names = sorted(k.split("/")[1] for k in store.list("ns/")
                   if k.count("/") == 2 and k.endswith("/manifest.json"))
    if not names and data.startswith("s3://"):
        raise _CliError(f"no memd data root at {data!r} (see --data and MEMD_DATA)")
    return names


def _require_namespace(data: str, namespace: str) -> None:
    from memd.storage.engine import _validate_ns

    key = f"ns/{_validate_ns(namespace)}/manifest.json"
    if data.startswith("s3://"):
        found = _keys_store(data)[0].exists(key)
    else:
        found = os.path.isfile(os.path.join(data, "store", *key.split("/")))
    if not found:
        raise _CliError(f"no namespace {namespace!r} in the data root {data!r} "
                        "(see --namespace, --data and MEMD_DATA)")


def _cmd_serve(args) -> int:
    if args.mcp:
        from memd.server.mcp_server import main as mcp_main

        mcp_main()
        return 0
    import uvicorn

    host = args.host or os.environ.get("MEMD_HOST", "127.0.0.1")
    port = args.port or int(os.environ.get("MEMD_PORT", "8700"))
    # --node-id (or MEMD_NODE_ID): one node of a fleet on one s3:// data
    # root, routing each namespace to the node holding its lease.
    # A single server never imports the cluster module.
    cluster = None
    if args.node_id or os.environ.get("MEMD_NODE_ID"):
        from memd.server.cluster import ClusterConfig

        cluster = ClusterConfig.from_env(node_id=args.node_id, advertise=args.advertise,
                                         host=host, port=port)
    from memd.server.http import listen_host

    app = create_app_from_env(hosted=True if args.hosted else None, cluster=cluster)
    # graceful: SIGTERM stops accepting, drains in-flight requests, then the
    # lifespan hook deregisters the node and releases its leases
    uvicorn.run(app, host=listen_host(host), port=port,
                timeout_graceful_shutdown=int(os.environ.get("MEMD_SHUTDOWN_GRACE_S", "30")))
    return 0


def create_app_from_env(hosted: bool | None = None, cluster=None):
    """`hosted` None: MEMD_HOSTED decides (default off)."""
    from memd.server.http import create_app

    return create_app(
        data_dir=_data_root(),
        admin_key=os.environ.get("MEMD_ADMIN_KEY"),
        hosted=hosted,
        cluster=cluster,
    )


def _admin_store(args):
    from memd.hosted.store import AdminStore

    data_dir = _state_dir(args)
    os.makedirs(data_dir, exist_ok=True)
    return AdminStore.for_data_root(data_dir), data_dir


def _cmd_key_hosted(args) -> int:
    """Hosted mode: keys live in the admin store, belong to an org and are
    bound to one of its namespaces (claimed for the org on first use)."""
    from memd.hosted.store import OwnershipError

    store, data_dir = _admin_store(args)
    try:
        if args.sub == "create":
            if not args.org:
                print("hosted mode: --org is required (see `memd org create`)", file=sys.stderr)
                return 2
            scopes = (args.scopes or "memory").replace(",", " ").split()
            if args.scope_override and "override" not in scopes:
                scopes.append("override")
            try:
                full, kid = store.create_key(args.org, args.namespace, name=args.name or "",
                                             scopes=scopes, pinned_user=args.pin_user)
            except (KeyError, OwnershipError, ValueError) as ex:
                print(f"refused: {ex}", file=sys.stderr)
                return 1
            print(json.dumps({"key": full, "key_id": kid, "namespace": args.namespace, "org": args.org,
                              "scopes": sorted(set(scopes))}, indent=1))
            print("# store this now - it is not retrievable later", file=sys.stderr)
            return 0
        if args.sub == "list":
            for k in store.list_keys(org_id=args.org):
                print(json.dumps(k))
            return 0
        if args.sub == "revoke":
            return _revoked(store.revoke_key(args.key_id), data_dir)
        if args.sub == "migrate":
            return _migrate_legacy_keys(store, data_dir, args)
        return 2
    finally:
        store.close()


def _revoked(ok: bool, where: str) -> int:
    print("revoked" if ok else "not found")
    if not ok:  # the key may still be live, in another state directory
        print(f"looked in {where} (see --data and MEMD_STATE_DIR)", file=sys.stderr)
    return 0 if ok else 1


def _migrate_legacy_keys(store, data_dir: str, args) -> int:
    """Adopt self-hosted keys (keys.toml.json) into an org: same key string,
    same secret hash, now metered. Namespace-wide ('*') keys are skipped -
    in hosted mode only the operator's MEMD_ADMIN_KEY spans namespaces."""
    from memd.hosted.store import OwnershipError

    if not args.org:
        print("--org is required", file=sys.stderr)
        return 2
    path = os.path.join(data_dir, "keys.toml.json")
    try:
        with open(path) as f:
            recs = json.load(f)
    except FileNotFoundError:
        print(f"no legacy key file at {path}", file=sys.stderr)
        return 1
    moved = skipped = 0
    for r in recs:
        if (r.get("revoked") or not r.get("hash") or r.get("namespace") in (None, "*")
                or (args.namespace and r["namespace"] != args.namespace)):
            skipped += 1
            continue
        scopes = ["memory"] + (["override"] if r.get("scope_override") else [])
        try:
            store.import_key(args.org, r["namespace"], r["key_id"], r["hash"], name=r.get("name", ""),
                             scopes=scopes, pinned_user=r.get("pinned_user"), created=r.get("created"))
            moved += 1
        except (OwnershipError, KeyError, ValueError) as ex:
            print(f"skipped {r['key_id']}: {ex}", file=sys.stderr)
            skipped += 1
    print(json.dumps({"migrated": moved, "skipped": skipped, "org": args.org}))
    return 0


def _cmd_org(args) -> int:
    """Hosted-mode orgs (the billing unit): create / list / set-plan."""
    store, _ = _admin_store(args)
    try:
        if args.sub == "create":
            from memd.hosted.plans import Plans

            if args.plan not in Plans.from_env():
                print(f"unknown plan {args.plan!r}", file=sys.stderr)
                return 2
            oid = store.create_org(args.name, plan=args.plan)
            print(json.dumps({"org": oid, "name": args.name, "plan": args.plan}))
            return 0
        if args.sub == "list":
            for o in store.list_orgs():
                print(json.dumps(o))
            return 0
        if args.sub == "set-plan":
            # operator override (comped / enterprise accounts); Stripe
            # webhooks keep syncing paying orgs
            from memd.hosted.plans import Plans

            if args.plan not in Plans.from_env():
                print(f"unknown plan {args.plan!r}", file=sys.stderr)
                return 2
            if store.get_org(args.org_id) is None:
                print("not found", file=sys.stderr)
                return 1
            store.update_org(args.org_id, plan=args.plan)
            print(json.dumps({"org": args.org_id, "plan": args.plan}))
            return 0
        return 2
    finally:
        store.close()


def _cmd_key(args) -> int:
    from memd.hosted import hosted_enabled

    if hosted_enabled(True if getattr(args, "hosted", False) else None):
        return _cmd_key_hosted(args)
    if args.sub == "migrate":
        print("`memd key migrate` adopts keys into a hosted org: pass --hosted (or MEMD_HOSTED=1)",
              file=sys.stderr)
        return 2
    from memd.server.auth import KeyStore

    data_dir = _state_dir(args)
    os.makedirs(data_dir, exist_ok=True)
    ks = KeyStore(os.path.join(data_dir, "keys.toml.json"))
    if args.sub == "create":
        full, kid = ks.create(
            args.namespace,
            name=args.name or "",
            pinned_user=args.pin_user,
            scope_override=args.scope_override,
        )
        print(json.dumps({"key": full, "key_id": kid, "namespace": args.namespace}, indent=1))
        print("# store this now - it is not retrievable later", file=sys.stderr)
        return 0
    if args.sub == "list":
        for k in ks.list_keys():
            print(json.dumps(k))
        return 0
    if args.sub == "revoke":
        return _revoked(ks.revoke(args.key_id), ks.path)
    return 2


@contextlib.contextmanager
def _replacing(path: str):
    """A file to write `path` through: it takes the place of `path` when all
    of it is on disk, so a failed export never costs the previous backup. An
    unwritable directory fails here, before any work."""
    # /dev/stdout, or /dev/fd/63 of a shell's >(...), is an open file of this
    # process: write to it. (Tested before realpath, which turns a pipe into
    # a name that does not exist.)
    is_open_file = os.path.abspath(path).startswith(("/dev/std", "/dev/fd/", "/proc/"))
    if is_open_file or (os.path.exists(path) and not os.path.isfile(path)):
        with open(path, "wb") as f:  # a pipe or a device: nothing to replace
            yield f
        return
    path = os.path.realpath(path)  # through a symlink, not over it
    # a unique name: a killed export leaves its file, and in a container the
    # next one has the same pid
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            if os.path.exists(path):
                shutil.copymode(path, tmp)
            else:  # mkstemp makes 0600; a new file gets the mode open() gives
                umask = os.umask(0)
                os.umask(umask)
                os.chmod(tmp, 0o666 & ~umask)
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def _cmd_export(args) -> int:
    _require_namespace(args.data, args.namespace)
    if not args.out:
        sys.stdout.buffer.write(_export(args))
        return 0
    with _replacing(args.out) as f:
        blob = _export(args)
        f.write(blob)
    print(f"wrote {len(blob)} bytes to {args.out}", file=sys.stderr)
    return 0


def _export(args) -> bytes:
    from memd.engine.memory import Memory

    mem = Memory(args.data, namespace=args.namespace)
    try:
        blob = mem.export_jsonl(namespace=args.namespace)
        skipped = mem.last_export_skipped_frames
    finally:
        mem.close()
    if skipped:
        print(f"warning: the export is incomplete: {skipped} unreadable log frame(s) were left out",
              file=sys.stderr)
    _warn_unrestorable(blob)
    return blob


def _warn_unrestorable(blob: bytes) -> None:
    """Name the records of an export that `memd import` will refuse: a store
    of an earlier version can hold them, and the operator must learn it when
    the backup is made, not when it is needed."""
    bad = []
    for line in blob.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            _native_record(row)
        except ValueError as ex:
            bad.append((row.get("id"), ex))
    if not bad:
        return
    print(f"warning: {len(bad)} record(s) of this export cannot be restored: `memd import memd` "
          "refuses a file that holds them. Correct or remove their lines before an import:",
          file=sys.stderr)
    for rid, ex in bad[:20]:
        print(f"  {json.dumps(rid)}: {ex}", file=sys.stderr)
    if len(bad) > 20:
        print(f"  ... and {len(bad) - 20} more", file=sys.stderr)


def _native_record(row: dict):
    """One line of a memd export as a record the store can hold, or a
    ValueError."""
    from memd.core.schema import MemoryRecord, id_text
    from memd.storage.engine import require_storable

    try:
        rec = MemoryRecord.from_dict(row)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as ex:
        raise ValueError(f"not a memd record ({type(ex).__name__}: {ex})") from ex
    # integer ids that an earlier version logged, as the index holds them
    if rec.kind == "link" and "target" in rec.meta:
        rec.meta["target"] = id_text(rec.meta["target"])
    rec.time.superseded_by = id_text(rec.time.superseded_by)
    require_storable(rec)
    return rec


def _refused(args, i: int, ex: Exception) -> _CliError:
    """An import is all or nothing, so each record is checked before a
    Memory is opened."""
    return _CliError(f"{args.file}: record {i}: {ex}; nothing was imported")


def _import_native(records_in: list[dict], args, ns_name: str) -> int:
    """Full-fidelity restore of a memd export: kind, provenance tiers,
    bitemporal fields, scopes and entity keys preserved verbatim."""
    from memd.engine.memory import Memory

    recs = []
    for i, r in enumerate(records_in, 1):
        try:
            recs.append(_native_record(r))
        except ValueError as ex:
            raise _refused(args, i, ex) from ex
    for r in recs:
        r.namespace = ns_name  # retarget to the import namespace
    mem = Memory(args.data, namespace=ns_name)
    try:
        ns_store = mem._ns_for(ns_name)
        # preserve original ids: replay is idempotent by id
        ns_store.append(recs)
        count = len(recs)
    finally:
        mem.close()
    print(f"restored {count} records into namespace {ns_name!r} of {args.data} (native full-fidelity restore)")
    return 0


def _cmd_import(args) -> int:
    """Importers map onto the explicit lane with provenance.source=import
    and t_event preserved (a known gap: no lineage)."""
    import os as _os

    from memd.core.schema import Kind, MemoryRecord, Scope, Source
    from memd.engine.memory import Memory
    from memd.storage.engine import _validate_ns, require_storable

    _validate_ns(args.namespace)  # before an open creates the data root
    max_bytes = 100 * 1024 * 1024
    fsize = _os.path.getsize(args.file)
    if fsize > max_bytes:
        print(f"refusing: export file {fsize} bytes exceeds {max_bytes} cap; split it first", file=sys.stderr)
        return 1
    with open(args.file, encoding="utf-8") as f:
        raw = f.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # memd native exports are JSONL: one record per line
        try:
            data = [json.loads(l) for l in raw.splitlines() if l.strip()]
        except json.JSONDecodeError as ex:
            raise _CliError(f"{args.file} is not JSON or JSON lines: {ex}") from ex
    records: list[MemoryRecord] = []
    ns_name = args.namespace

    def norm_scope(item: dict) -> Scope:
        # mem0 returns its scope ids at the top level of a row; other exports
        # keep them in the metadata. An id missed here makes the record
        # visible to every agent.
        md = item.get("metadata") or item.get("meta")
        places = (item, md if isinstance(md, dict) else {})

        def first(*names: str):
            v = next((src[n] for src in places for n in names if src.get(n) not in (None, "")), None)
            # a number is an id too; anything else is left for require_storable to refuse
            return str(v) if type(v) is int else v

        return Scope(user=first("user_id"), agent=first("agent_id"),
                     session=first("session_id", "run_id"), org=first("org_id"))

    def t_event_of(item: dict) -> int | None:
        for k in ("created_at", "timestamp", "t", "time"):
            v = item.get(k)
            if v is None:
                continue
            if isinstance(v, (int, float)):
                try:
                    return int(v * 1000 if v < 10**12 else v)
                except (OverflowError, ValueError):  # Infinity or NaN: not a time
                    continue
            try:
                import datetime as dt

                d = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
                return int(d.timestamp() * 1000)
            except Exception:
                pass
        return None

    if isinstance(data, dict):
        # memd native export: full-fidelity restore (kind, tiers, times,
        # scopes preserved); foreign formats fall through to mem0 mapping
        if all(k in data for k in ("id", "namespace")):
            return _import_native(data["results"] if isinstance(data.get("results"), list) else [data], args, ns_name)
        if isinstance(data.get("events"), list) and isinstance(data.get("cases"), list):
            print("harness dataset detected - not an importable export", file=sys.stderr)
            return 1
        # mem0 export shapes: {"results":[...]} / {"events":[...]} / list under any key
        items = []
        for v in data.values():
            if isinstance(v, list):
                items.extend(x for x in v if isinstance(x, dict))
    elif isinstance(data, list):
        # could be memd JSONL-parsed list OR foreign rows: sniff first row
        first = next((x for x in data if isinstance(x, dict)), None)
        if first and "id" in first and "namespace" in first and "kind" in first:
            return _import_native(data, args, ns_name)
        items = [x for x in data if isinstance(x, dict)]
    else:
        items = []

    if not items:
        raise _CliError(f"no importable records found in {args.file}; expected a mem0-style export")

    for i, it in enumerate(items, 1):
        text = it.get("memory") or it.get("text") or it.get("content") or it.get("data")
        if not text:
            continue
        te = t_event_of(it)
        try:
            rec = MemoryRecord.create(
                namespace=ns_name,
                kind=Kind.FACT,
                content=str(text),
                scope=norm_scope(it),
                source=Source.IMPORT,
                actor_id="import",
                entity_keys=[],
                t_event=te,
                meta={"imported_from": args.source, "raw_import": {k: str(v)[:200] for k, v in it.items() if k not in ("memory", "text", "content", "data")}},
            )
            require_storable(rec)
        except ValueError as ex:
            raise _refused(args, i, ex) from ex
        records.append(rec)

    mem = Memory(args.data, namespace=ns_name)
    try:
        nstore = mem._ns_for(ns_name)
        nstore.append(records)
        count = len(records)
    finally:
        mem.close()
    print(f"imported {count} facts into namespace {ns_name!r} of {args.data} "
          "(source=import, supersedable, not re-runnable)")
    return 0


def _cmd_reindex(args) -> int:
    """Re-embedding batch job: rebuild the vector lane from raw."""
    from memd.engine.memory import Memory

    _require_namespace(args.data, args.namespace)
    mem = Memory(args.data, namespace=args.namespace)
    try:
        rep = mem.reembed(namespace=args.namespace)
        print(json.dumps(rep))
        return 0
    finally:
        mem.close()


def _cmd_rebuild_index(args) -> int:
    """Rebuild a namespace's derived index from its log and segments, then
    embed its records again (the rebuild drops the vectors)."""
    from memd.engine.memory import Memory

    _require_namespace(args.data, args.namespace)
    mem = Memory(args.data, namespace=args.namespace)
    try:
        # the store itself, not a forwarded call: only the namespace's writer
        # can rebuild its index (NamespaceBusyError otherwise)
        records = mem._ns_for(args.namespace).rebuild_index()
        rep = mem.reembed(namespace=args.namespace)
        print(json.dumps({"namespace": args.namespace, "records": records,
                          "embedded": rep["embedded"], "model": rep["model"]}))
        return 0
    finally:
        mem.close()


def _cmd_metrics(args) -> int:
    """Emit the in-process metrics snapshot (JSON). For live graphing use
    GET /metrics on a running server, or set MEMD_METRICS_PATH for dumps."""
    from memd.metrics import METRICS

    snap = METRICS.snapshot()
    import time as _t

    snap["_epoch_ms"] = int(_t.time() * 1000)
    print(json.dumps(snap, indent=1))
    return 0


def _cmd_status(args) -> int:
    from memd import __version__
    from memd.engine.memory import Memory

    names = _namespaces_in(args.data)
    if args.namespace:
        _require_namespace(args.data, args.namespace)
    if not names:  # a root with no namespace: opening one would create it
        print(json.dumps({"mode": "embedded", "namespaces": [], "version": __version__}, indent=1))
        return 0
    mem = Memory(args.data, namespace=args.namespace or ("default" if "default" in names else names[0]))
    try:
        print(json.dumps(mem.status(), indent=1))
        for nsmeta in mem.engine.list_namespaces():
            st = mem.stats(namespace=nsmeta)
            print(f"{nsmeta}: {json.dumps(st)}")
    finally:
        mem.close()
    return 0


def _cmd_migrate(args) -> int:
    """`memd migrate --report DATA`: per namespace, its store format, whether
    its format-1 migration is still pending (previewed, not run), the ledger
    deletes kept live on ambiguous evidence, the deletes recovered and
    applied, and the losses an older version left that cannot be recovered.
    Read-only: nothing is migrated, locked or written - run it before an
    upgrade and after it (see the CHANGELOG's upgrade notes)."""
    from memd.storage.crypto import LocalKeyEnvelope, NullKeyEnvelope
    from memd.storage.engine import StorageEngine

    data = args.report
    if str(data).startswith("s3://"):
        print("migrate --report reads a local data root; for S3, run it on the node that "
              "holds local_dir and the keys", file=sys.stderr)
        return 2
    store_dir = os.path.join(data, "store")
    if not os.path.isdir(store_dir):
        print(f"no memd data root at {data!r} (expected {store_dir})", file=sys.stderr)
        return 1
    keys = os.path.join(data, "keys")
    # an encrypted root has its keys here; never create them just to read
    env = (LocalKeyEnvelope(keys) if os.path.exists(os.path.join(keys, "root.key"))
           else NullKeyEnvelope())
    rep = StorageEngine(store_dir, envelope=env).migration_report()
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


def _keys_store(data: str):
    """(object store, local dir) for a data root: a local path, or s3://
    with MEMD_LOCAL_DIR (the node-local dir that holds `local` key files)."""
    if str(data).startswith("s3://"):
        from memd.storage.s3store import S3ObjectStore

        bucket, _, prefix = str(data)[len("s3://"):].partition("/")
        store = S3ObjectStore(bucket=bucket, prefix=prefix,
                              endpoint_url=os.environ.get("MEMD_S3_ENDPOINT"),
                              access_key=os.environ.get("MEMD_S3_ACCESS_KEY"),
                              secret_key=os.environ.get("MEMD_S3_SECRET_KEY"),
                              region=os.environ.get("AWS_REGION"))
        local = os.environ.get("MEMD_LOCAL_DIR") or os.path.join(".memd-local", bucket, prefix or "_")
        return store, local
    from memd.storage.objectstore import LocalObjectStore

    return LocalObjectStore(os.path.join(data, "store")), data


def _cmd_keys(args) -> int:
    """`memd keys status|migrate|rotate`: data-key custody.

    migrate --to aws-kms|vault-transit re-wraps every namespace's LOCAL data
    key under the remote provider. The data key itself does not change, so
    no data is re-encrypted; what moves is who can unwrap it. Crash-safe by
    construction - every step is idempotent and ordered so that each
    namespace always has at least one usable wrapped key:
      1. per namespace: wrap under the provider, create keys/<ns>.dek
         (conditional create), read it back and unwrap it, compare;
      2. only when EVERY namespace verified: write the custody marker
         (keys/_custody.json) - the swap: from here on a node still on the
         `local` provider refuses to open the store instead of minting keys;
      3. then shred the local wrapped key files (root.key alone decrypts
         nothing). Until this step completes, crypto-shred of a migrated
         namespace does NOT cover its local copy - rerun to finish.
    Rerunning after a crash at any point converges to the same end state."""
    from memd.storage.crypto import (LocalKeyEnvelope, ObjectStoreKeyEnvelope, legacy_key_path,
                                     provider_from_config, read_custody,
                                     resolve_key_provider_name, wrapped_key_object)

    store, local_dir = _keys_store(args.data)
    keys_dir = os.path.join(local_dir, "keys")
    if args.sub == "status":
        custody = read_custody(store)
        out: dict = {"custody": custody or {"provider": "local"}, "namespaces": {}}
        local_env = (LocalKeyEnvelope(keys_dir)
                     if os.path.exists(os.path.join(keys_dir, "root.key")) else None)
        nss = set(n for n in (local_env.namespaces() if local_env else []))
        for k in store.list("keys/"):
            if k.endswith(".dek"):
                nss.add(k[len("keys/"):-len(".dek")])
        for ns in sorted(nss):
            row: dict = {"local_key": bool(local_env and os.path.exists(legacy_key_path(keys_dir, ns)))}
            raw = store.get(wrapped_key_object(ns))
            if raw:
                rec = json.loads(raw)
                row["wrapped"] = {k: rec.get(k) for k in ("provider", "key_id", "key_version", "created_ms")}
            out["namespaces"][ns] = row
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0

    target = args.to if args.sub == "migrate" else resolve_key_provider_name({})
    if target == "local":
        print("the target must be a remote provider (aws-kms or vault-transit); moving keys back "
              "to local files is not supported", file=sys.stderr)
        return 2
    provider = provider_from_config(target, {})
    remote = ObjectStoreKeyEnvelope(provider, store)

    if args.sub == "rotate":
        done = []
        for k in store.list("keys/"):
            if k.endswith(".dek"):
                done.append(remote.rewrap(k[len("keys/"):-len(".dek")]))
        print(json.dumps({"rotated": len(done), "namespaces": done}, indent=1))
        return 0

    # ---- migrate
    if not os.path.exists(os.path.join(keys_dir, "root.key")):
        print(f"no local key directory at {keys_dir} (MEMD_LOCAL_DIR / --data)", file=sys.stderr)
        return 1
    custody = read_custody(store)
    if custody and custody.get("provider") not in (target,):
        print(f"refused: this store's keys are already held by {custody.get('provider')!r}",
              file=sys.stderr)
        return 1
    local = LocalKeyEnvelope(keys_dir)
    report: dict = {"to": target, "migrated": [], "already": [], "errors": {}}
    # Hold every namespace's single-writer lock for the whole migration: a
    # node still running on the `local` provider would otherwise MINT a new
    # local key for a namespace it opens after step 3 removed the old one -
    # and write data no key can read. Busy namespaces refuse the migration.
    held, busy = _hold_namespaces(store, local.namespaces())
    try:
        if busy:
            print(json.dumps({"to": target, "busy": busy}, indent=1))
            print("refused: these namespaces are open in a running memd - stop it first",
                  file=sys.stderr)
            return 1
        return _migrate_keys(args, store, keys_dir, local, provider, remote, target, report)
    finally:
        _release_namespaces(store, held)


def _hold_namespaces(store, names: list[str]) -> tuple[list, list[str]]:
    from memd.storage.engine import _acquire_owner, NamespaceBusyError, owner_lock_path

    held: list = []
    busy: list[str] = []
    for ns in names:
        leaser = getattr(store, "try_acquire_owner", None)
        try:
            if callable(leaser):
                if leaser(ns, f"memd-keys-migrate@{os.getpid()}"):
                    held.append(("lease", ns))
                else:
                    busy.append(ns)
            else:
                path = owner_lock_path(store.root, ns)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                held.append(("flock", _acquire_owner(path)))
        except NamespaceBusyError:
            busy.append(ns)
    return held, busy


def _release_namespaces(store, held: list) -> None:
    from memd.storage.engine import _release_owner

    for kind, what in held:
        try:
            if kind == "lease":
                store.release_owner(what)
            else:
                _release_owner(what)
        except Exception:  # noqa: BLE001 - leases expire; flocks die with us
            pass


def _migrate_keys(args, store, keys_dir, local, provider, remote, target, report) -> int:
    from memd.storage.crypto import (KeyCustodyError, WrappedKey, _overwrite_unlink,
                                     legacy_key_path, wrapped_key_object, write_custody)

    for ns in local.namespaces():
        try:
            dk = local.peek_data_key(ns)
            if dk is None:
                continue
            rec = remote.read_record(ns)
            if rec is None:
                wk = provider.wrap(ns, dk)
                body = json.dumps(wk.to_record(ns), sort_keys=True).encode()
                store.put_if_absent(wrapped_key_object(ns), body)
                rec = remote.read_record(ns)
                bucket = report["migrated"]
            else:
                bucket = report["already"]
            if rec is None or rec.get("provider") != target:
                raise KeyCustodyError(f"wrapped key for {ns!r} is missing or under another provider")
            if provider.unwrap(ns, WrappedKey.from_record(rec)) != dk:
                # someone minted a DIFFERENT key for this namespace remotely:
                # never paper over that - both copies are kept for an operator
                raise KeyCustodyError(f"the remote key for {ns!r} differs from the local one")
            bucket.append(ns)
        except Exception as ex:  # noqa: BLE001 - report every namespace
            report["errors"][ns] = f"{type(ex).__name__}: {ex}"
    if report["errors"]:
        report["swapped"] = False
        print(json.dumps(report, indent=1, sort_keys=True))
        print("not swapped: fix the errors above and rerun (nothing local was removed)", file=sys.stderr)
        return 1
    write_custody(store, provider)           # the swap point
    report["swapped"] = True
    removed = []
    if not args.keep_local:
        for ns in report["migrated"] + report["already"]:
            p = legacy_key_path(keys_dir, ns)
            if os.path.exists(p):
                _overwrite_unlink(p)
                removed.append(ns)
    report["local_keys_removed"] = removed
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def _run(args) -> int:
    """Run a command. The errors an operator can act on become one line on
    stderr and exit code 1; anything else is a defect and keeps its traceback."""
    from memd.storage.crypto import KeyCustodyError
    from memd.storage.engine import NamespaceBusyError

    if args.fn is _cmd_serve:
        return args.fn(args)  # a server that does not start shows why, in full
    try:
        return args.fn(args)
    except NamespaceBusyError as ex:
        msg = str(ex)
        if args.fn in (_cmd_import, _cmd_rebuild_index):
            # these two write the namespace directly and are never forwarded
            msg = (f"the namespace {args.namespace!r} of {args.data!r} is open in another process "
                   f"(a server, an MCP server or a script); stop it, then run "
                   f"`memd {args.cmd}` again. Nothing was changed.")
    except (_CliError, OSError, ValueError, KeyCustodyError) as ex:  # (JSON errors are ValueErrors)
        msg = str(ex) or type(ex).__name__
    print("memd: " + " ".join(msg.split()), file=sys.stderr)
    return 1


def main(argv=None) -> int:
    from memd import __version__

    p = argparse.ArgumentParser(prog="memd", description="memd - agent memory engine")
    p.add_argument("--version", action="version", version=f"memd {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    data_help = "data root: a local path or s3://bucket/prefix (default: MEMD_DATA, else ./memd-data)"
    state_help = ("the directory that holds the server's API keys (default: MEMD_STATE_DIR, else "
                  "MEMD_DATA, else ./memd-data)")

    serve = sub.add_parser("serve", help="start a server")
    serve.add_argument("--http", action="store_true", help="REST API on :8700")
    serve.add_argument("--mcp", action="store_true", help="MCP over stdio")
    serve.add_argument("--hosted", action="store_true",
                       help="hosted mode: orgs, metering, quotas, Stripe billing (also MEMD_HOSTED=1)")
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--host", default=None)
    serve.add_argument("--node-id", default=None,
                       help="cluster mode (also MEMD_NODE_ID): this node's id; nodes sharing an "
                            "s3:// MEMD_DATA route each namespace to its leaseholder")
    serve.add_argument("--advertise", default=None,
                       help="cluster mode: the URL peers reach this node at (MEMD_ADVERTISE_URL; "
                            "default http://HOST:PORT)")
    serve.set_defaults(fn=_cmd_serve)

    key = sub.add_parser("key", help="manage API keys")
    ksub = key.add_subparsers(dest="sub", required=True)
    kc = ksub.add_parser("create")
    kc.add_argument("--ns", "--namespace", dest="namespace", required=True)
    kc.add_argument("--name", default="")
    kc.add_argument("--pin-user", default=None)
    kc.add_argument("--scope-override", action="store_true")
    kc.add_argument("--org", default=None, help="hosted mode: the org the key belongs to (required)")
    kc.add_argument("--scopes", default=None,
                    help="hosted mode: comma-separated subset of memory,billing,override (default memory)")
    kl = ksub.add_parser("list")
    kl.add_argument("--org", default=None, help="hosted mode: only this org's keys")
    kr = ksub.add_parser("revoke")
    kr.add_argument("key_id")
    km = ksub.add_parser("migrate", help="hosted mode: adopt keys.toml.json keys into an org")
    km.add_argument("--org", required=True)
    km.add_argument("--ns", "--namespace", dest="namespace", default=None, help="only this namespace's keys")
    for x in (kc, kl, kr, km):
        x.add_argument("--data", default=None, help=state_help)
        x.add_argument("--hosted", action="store_true", help="use the hosted admin store (also MEMD_HOSTED=1)")
    key.set_defaults(fn=_cmd_key)

    org = sub.add_parser("org", help="hosted mode: manage orgs (the billing unit)")
    osub = org.add_subparsers(dest="sub", required=True)
    oc = osub.add_parser("create")
    oc.add_argument("--name", required=True)
    oc.add_argument("--plan", default="free")
    ol = osub.add_parser("list")
    op_ = osub.add_parser("set-plan")
    op_.add_argument("org_id")
    op_.add_argument("plan")
    for x in (oc, ol, op_):
        x.add_argument("--data", default=None, help=state_help)
    org.set_defaults(fn=_cmd_org)

    exp = sub.add_parser("export", help="full JSONL export (anti-lock-in)")
    exp.add_argument("--namespace", default="default")
    exp.add_argument("--data", default=_data_root(), help=data_help)
    exp.add_argument("--out", default=None)
    exp.set_defaults(fn=_cmd_export)

    imp = sub.add_parser("import", help="import from another system (mem0) or restore a memd export")
    imp.add_argument("source", choices=["mem0", "memd"], help="source format")
    imp.add_argument("--export", dest="file", required=True, help="path to their export JSON")
    imp.add_argument("--namespace", default="default")
    imp.add_argument("--data", default=_data_root(), help=data_help)
    imp.set_defaults(fn=_cmd_import)

    rex = sub.add_parser("reindex", help="re-embed records missing/outdated vectors (batch job)")
    rex.add_argument("--namespace", default="default")
    rex.add_argument("--data", default=_data_root(), help=data_help)
    rex.set_defaults(fn=_cmd_reindex)

    rbx = sub.add_parser("rebuild-index",
                         help="rebuild the derived search index from the log and segments, vectors "
                              "included (stop the server first)")
    rbx.add_argument("--namespace", default="default")
    rbx.add_argument("--data", default=_data_root(), help=data_help)
    rbx.set_defaults(fn=_cmd_rebuild_index)

    st = sub.add_parser("status", help="engine + namespaces overview")
    st.add_argument("--namespace", default=None, help="the namespace to open first (it must exist)")
    st.add_argument("--data", default=_data_root(), help=data_help)
    st.set_defaults(fn=_cmd_status)

    mt = sub.add_parser("metrics", help="dump in-process metrics snapshot (JSON)")
    mt.set_defaults(fn=_cmd_metrics)

    ks = sub.add_parser("keys", help="data-key custody: status, migrate to a KMS, rotate")
    kssub = ks.add_subparsers(dest="sub", required=True)
    kst = kssub.add_parser("status", help="custody marker + where each namespace's key is wrapped")
    ksm = kssub.add_parser("migrate", help="re-wrap local data keys under a remote provider")
    ksm.add_argument("--to", required=True, choices=["aws-kms", "vault-transit"])
    ksm.add_argument("--keep-local", action="store_true",
                     help="keep the local wrapped key files (crypto-shred will NOT cover them)")
    ksr = kssub.add_parser("rotate", help="re-wrap every data key under the provider's current key version")
    for x in (kst, ksm, ksr):
        x.add_argument("--data", default=_data_root(), help=data_help + "; for s3://, MEMD_LOCAL_DIR holds the local keys")
    ks.set_defaults(fn=_cmd_keys)

    mg = sub.add_parser("migrate", help="store-format upgrade: report what it did or would do")
    mg.add_argument("--report", metavar="DATA", required=True,
                    help="data root to report on (read-only; JSON on stdout)")
    mg.set_defaults(fn=_cmd_migrate)

    args = p.parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Production readiness, the S3 backend: refused deletes, failed commits, and
one writer per namespace within a process."""
import os
import shutil
import sys
import uuid
import warnings

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

boto3 = pytest.importorskip("boto3")

from memd.core.schema import Kind, MemoryRecord  # noqa: E402
from memd.storage.engine import NamespaceBusyError, StorageEngine  # noqa: E402
from memd.storage.s3store import S3ObjectStore  # noqa: E402

ENDPOINT = os.environ.get("MEMD_TEST_S3_ENDPOINT")
KEY = os.environ.get("MEMD_TEST_S3_KEY", "minioadmin")
SECRET = os.environ.get("MEMD_TEST_S3_SECRET", "minioadmin")
needs_s3 = pytest.mark.skipif(not ENDPOINT, reason="no S3 endpoint (set MEMD_TEST_S3_ENDPOINT)")


# ----------------------------------------------- several stores of one process


def test_a_store_under_construction_does_not_fail_an_open(monkeypatch):
    """A store was visible to the others before it had its lease table."""
    ready = S3ObjectStore("b", client=object())
    seen = []

    def client(*args, **kwargs):
        seen.append(ready._held_beside("n1", "h"))   # another thread, in the middle of it
        return object()
    monkeypatch.setattr(boto3, "client", client)
    second = S3ObjectStore("b", region="us-east-1")
    second.read_view()
    assert seen == [False] * 3


class LeaseClient:
    """One lease object, with conditional PUTs. `on_put` runs after a PUT."""

    class meta:
        endpoint_url = "http://stub"

    def __init__(self):
        self.objects, self.version, self.on_put = {}, 0, None

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None, **kw):
        have = self.objects.get(Key)
        if (IfNoneMatch and have) or (IfMatch and (not have or have[1] != IfMatch)):
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.version += 1
        self.objects[Key] = (Body, f'"{self.version}"')
        hook, self.on_put = self.on_put, None
        if hook:
            hook()
        return {"ETag": f'"{self.version}"'}

    def get_object(self, Bucket, Key, **kw):
        import io
        body, etag = self.objects[Key]
        return {"Body": io.BytesIO(body), "ETag": etag}


def test_two_stores_that_open_a_namespace_at_once_do_not_share_its_lease():
    """The lease object names the process: the second one read it as its own
    until the first had noted that it holds it."""
    client = LeaseClient()
    a, b = S3ObjectStore("b", client=client), S3ObjectStore("b", client=client)
    got = []
    client.on_put = lambda: got.append(b.try_acquire_owner("n1", "host:1"))
    try:
        assert a.try_acquire_owner("n1", "host:1")
        assert got == [False]
        assert not b.try_acquire_owner("n1", "host:1")
        a.release_owner("n1")
        assert b.try_acquire_owner("n1", "host:1")
    finally:
        a._lease_stop.set()
        b._lease_stop.set()


# --------------------------------------------------- durability-7: a stub S3


class Refusing:
    """A client whose DeleteObjects answers 200 and refuses keys."""

    def __init__(self, keys, code="AccessDenied", times=10 ** 9, versioning=None):
        self.objects = {k: b"x" for k in keys}
        self.code, self.times, self.versioning = code, times, versioning
        self.batches = []

    def delete_objects(self, Bucket, Delete):
        self.batches.append([o["Key"] for o in Delete["Objects"]])
        if self.times > 0:
            self.times -= 1
            return {"Errors": [{"Key": o["Key"], "VersionId": o.get("VersionId", ""),
                                "Code": self.code, "Message": "no"}
                               for o in Delete["Objects"][:1]]}
        for o in Delete["Objects"]:
            self.objects.pop(o["Key"], None)
        return {}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            ex = Exception("404")
            ex.response = {"Error": {"Code": "404"}}
            raise ex
        return {"ContentLength": 1}

    def get_bucket_versioning(self, Bucket):
        return {"Status": self.versioning} if self.versioning else {}

    def get_paginator(self, op):
        objects = self.objects

        class Pages:
            def paginate(self, **kw):
                hits = [k for k in sorted(objects) if k.startswith(kw["Prefix"])]
                if op == "list_object_versions":
                    return [{"Versions": [{"Key": k, "VersionId": "null"} for k in hits]}]
                return [{"Contents": [{"Key": k, "Size": 1} for k in hits]}]
        return Pages()


PART = "ns/a/wal.__part-000000000000"


@pytest.mark.parametrize("call", [
    lambda s: s.remove_prefix("ns/a"), lambda s: s.delete("ns/a/wal"),
    lambda s: s.delete_log("ns/a/wal", 5)], ids=["remove_prefix", "delete", "delete_log"])
def test_a_refused_delete_raises(call):
    s = S3ObjectStore("b", client=Refusing([PART]))
    with pytest.raises(Exception, match="AccessDenied") as ei:
        call(s)
    assert s._code(ei.value) == "AccessDenied" and PART in str(ei.value)


def test_a_transient_refusal_is_retried_for_the_failed_keys_only(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = Refusing(["ns/a/x", "ns/a/y"], code="SlowDown", times=1)
    S3ObjectStore("b", client=c).remove_prefix("ns/a")
    assert c.batches[:2] == [["ns/a/x", "ns/a/y"], ["ns/a/x"]]
    c = Refusing(["ns/a/x"], code="InternalError")
    with pytest.raises(Exception, match="InternalError"):
        S3ObjectStore("b", client=c).remove_prefix("ns/a")
    assert 1 < len(c.batches) < 10
    c = Refusing(["ns/a/x"], code="NoSuchKey")
    S3ObjectStore("b", client=c).remove_prefix("ns/a")   # gone is what was asked for


def test_shred_with_versioned_deletes_refused():
    c = Refusing(["keys/n.dek"])
    S3ObjectStore("b", client=c).shred("keys/n.dek")   # not versioned: the plain delete is enough
    assert not c.objects
    with pytest.raises(RuntimeError, match="s3:DeleteObjectVersion"):
        S3ObjectStore("b", client=Refusing(["keys/n.dek"], versioning="Enabled")).shred("keys/n.dek")


# ----------------------------------------------------------------- a real one


def client():
    return boto3.client("s3", endpoint_url=ENDPOINT, aws_access_key_id=KEY,
                        aws_secret_access_key=SECRET, region_name="us-east-1")


@pytest.fixture
def bucket():
    c, b = client(), f"memd-prod-{uuid.uuid4().hex[:10]}"
    c.create_bucket(Bucket=b, ObjectLockEnabledForBucket=True)   # (versioned too)
    yield b
    r = c.list_object_versions(Bucket=b)
    for v in (r.get("Versions") or []):
        c.put_object_legal_hold(Bucket=b, Key=v["Key"], VersionId=v["VersionId"],
                                LegalHold={"Status": "OFF"})
    for v in (r.get("Versions") or []) + (r.get("DeleteMarkers") or []):
        c.delete_object(Bucket=b, Key=v["Key"], VersionId=v["VersionId"])
    c.delete_bucket(Bucket=b)


def store(b: str, **kw) -> S3ObjectStore:
    return S3ObjectStore(b, endpoint_url=ENDPOINT, access_key=KEY, secret_key=SECRET,
                         region="us-east-1", **kw)


def rec(content: str) -> MemoryRecord:
    return MemoryRecord.create(namespace="n1", kind=Kind.RAW_EVENT, content=content)


@needs_s3
@pytest.mark.s3
def test_shred_of_a_held_object_raises(bucket):
    s = store(bucket)
    s.put_if_absent("keys/n1.dek", b"WRAPPED")
    client().put_object_legal_hold(Bucket=bucket, Key="keys/n1.dek", LegalHold={"Status": "ON"})
    with pytest.raises(RuntimeError, match="keys/n1.dek"):
        s.shred("keys/n1.dek")


@needs_s3
@pytest.mark.s3
@pytest.mark.parametrize("lands", [False, True], ids=["not-written", "written-but-raised"])
def test_a_failed_compaction_commit_keeps_the_segments_on_s3(bucket, tmp_path, monkeypatch, lands):
    e = StorageEngine(str(tmp_path / "a"), store=store(bucket))
    ns = e.namespace("n1")
    for i in range(2):
        ns.append([rec(f"fact-{i}")])
        ns.rotate()
    e.close()
    e = StorageEngine(str(tmp_path / "a"), store=store(bucket))
    ns = e.namespace("n1")
    real, left = S3ObjectStore.put_if_match, [1]

    def put(self, key, data, version, **kw):
        if left and key.endswith("manifest.json"):
            left.pop()
            if lands:
                real(self, key, data, version, **kw)
            raise ConnectionError("Read timeout on endpoint")
        return real(self, key, data, version, **kw)

    monkeypatch.setattr(S3ObjectStore, "put_if_match", put)
    with pytest.raises(ConnectionError):
        ns.compact()
    e.close()
    monkeypatch.undo()
    shutil.rmtree(tmp_path / "a")
    e = StorageEngine(str(tmp_path / "a"), store=store(bucket))
    ns = e.namespace("n1")
    assert not ns._took_over, "the lease was not released"
    assert sorted(r.content for r in ns.export_records()[0]) == ["fact-0", "fact-1"]
    e.close()


@needs_s3
@pytest.mark.s3
def test_two_engines_of_one_process_do_not_share_a_lease(bucket, tmp_path):
    a = StorageEngine(str(tmp_path / "a"), store=store(bucket))
    ns = a.namespace("n1")
    ns.append([rec("one")])
    b = StorageEngine(str(tmp_path / "b"), store=store(bucket))
    with pytest.raises(NamespaceBusyError):
        b.namespace("n1")
    shared = StorageEngine(str(tmp_path / "c"), store=a.store)
    with pytest.raises(NamespaceBusyError):
        shared.namespace("n1")
    ns.append([rec("two")])
    a.close()
    assert len(b.namespace("n1").export_records()[0]) == 2
    b.close()
    shared.close()


@needs_s3
@pytest.mark.s3
def test_a_forked_child_does_not_touch_the_parents_lease(bucket, tmp_path):
    s = store(bucket)
    e = StorageEngine(str(tmp_path / "a"), store=s)
    e.namespace("n1").append([rec("one")])
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        out = []
        for call in (lambda: s.put("ns/n1/x", b"child"), lambda: s.append("ns/n1/wal", b"child")):
            try:
                call()
                out.append("wrote")
            except Exception as ex:  # noqa: BLE001
                out.append(type(ex).__name__)
        out.append(str(s.try_acquire_owner("n1", s._leases["n1"])))
        s.release_owner("n1")
        e.close()
        os.write(w, ",".join(out).encode())
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 4096).decode() == "LeaseLostError,LeaseLostError,False"
    assert store(bucket).read_owner("n1") is not None, "the child released the parent's lease"
    e.namespace("n1").append([rec("two")])
    assert len(e.namespace("n1").export_records()[0]) == 2
    e.close()


# ------------------------------------------------------------- the audit ledger


@pytest.fixture
def ledgers():
    import uuid
    s = S3ObjectStore(os.environ.get("MEMD_TEST_S3_BUCKET", "memd-engine"), prefix=f"audit-{uuid.uuid4().hex[:10]}",
                      endpoint_url=ENDPOINT, access_key=KEY, secret_key=SECRET, region="us-east-1")
    try:
        s._client.create_bucket(Bucket=s.bucket)
    except Exception:   # it is there
        pass
    yield s
    s.remove_prefix("ns/")


def _audit(store):
    from memd.storage.audit import BufferedAuditLog
    log = BufferedAuditLog(store, "ns/n/audit", None, flush_every=1)
    log.rotate_bytes = 1500
    return log


@needs_s3
@pytest.mark.parametrize("sidecar", ["not written", "lost"])
def test_a_sealed_audit_segment_without_a_sidecar_is_found_on_s3(ledgers, sidecar):
    class Killed(BaseException):
        pass
    log = _audit(ledgers)
    real, n = log._checkpoint, 0

    def checkpoint(size=None):
        if sidecar == "not written" and size == 0 and log._segments == 2:
            raise Killed
        real(size)
    log._checkpoint = checkpoint
    try:
        while log._segments < 2:
            n += 1
            log.append("a", "add", f"t{n}")
    except Killed:
        pass
    if sidecar == "lost":
        ledgers.delete("ns/n/audit.state")
    log = _audit(ledgers)
    for _ in range(12):
        n += 1
        log.append("a", "add", f"t{n}")
    assert [e["target"] for e in log.read()] == [f"t{i}" for i in range(1, n + 1)]
    assert log.verify()


@needs_s3
@pytest.mark.parametrize("times", [1, 3])
@pytest.mark.parametrize("fault", ["first parts", "base object", "hint"])
def test_a_rotation_whose_delete_fails_half_way_loses_nothing_on_s3(ledgers, fault, times, monkeypatch):
    left = [times]

    def fail(when, then):
        if when and left[0]:
            left[0] -= 1
            then()
            raise ConnectionError("503")
    batch, delete, put = ledgers._delete_batch, ledgers._raw_delete, ledgers._raw_put

    def delete_batch(objects):
        live = [o for o in objects if "/audit.__part-" in o["Key"]]
        fail(fault == "first parts" and len(live) > 1, lambda: batch(live[:len(live) // 2]))
        return batch(objects)

    def raw_delete(key):
        fail(fault == "base object" and key.endswith("/audit"), lambda: None)
        return delete(key)

    def raw_put(key, data, *a, **kw):
        fail(fault == "hint" and key.endswith("/audit.__seq") and log._segments > 0, lambda: None)
        return put(key, data, *a, **kw)
    monkeypatch.setattr(ledgers, "_delete_batch", delete_batch)
    monkeypatch.setattr(ledgers, "_raw_delete", raw_delete)
    monkeypatch.setattr(ledgers, "_raw_put", raw_put)
    log = _audit(ledgers)
    want = [f"t{i}" for i in range(40)]
    for i, t in enumerate(want):
        log.append("a", "add", t)
        if log._sealed is not None:   # (a crash here)
            assert [e["target"] for e in _audit(ledgers).read()] == want[:i + 1]
    assert left == [0] or fault == "hint"
    assert [e["target"] for e in log.read()] == want and log.verify()
    log = _audit(ledgers)
    log.append("a", "add", "after")
    assert [e["target"] for e in log.read()] == [*want, "after"] and log.verify()

"""The CLI: every command uses the data root the server uses, a backup is
never silently empty, keys go where the server reads them, a mem0 import
keeps agent and session scopes, and a mistake is one line on stderr."""
import json
import os
import sqlite3
import stat
import subprocess
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

import memd
from memd import Memory
from memd.cli import main
from memd.server.auth import KeyStore


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    for k in ("MEMD_DATA", "MEMD_STATE_DIR", "MEMD_HOSTED", "MEMD_LOCAL_DIR", "MEMD_NODE_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MEMD_EMBEDDER", "hash")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


def _store(path, n=5, **kw) -> str:
    m = Memory(str(path), **kw)
    for i in range(n):
        m.remember(f"fact number {i}", user_id="u")
    m.close()
    return str(path)


def _lines(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(ln) for ln in f]


def _one_error_line(capsys) -> str:
    err = capsys.readouterr().err
    assert "Traceback" not in err
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("memd: "), err
    return lines[0]


# --------------------------------------------------- the data root (MEMD_DATA)

def test_export_import_status_and_reindex_use_memd_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMD_DATA", _store(tmp_path / "real"))
    assert main(["export", "--out", "b.jsonl"]) == 0
    assert len(_lines("b.jsonl")) == 5
    assert main(["reindex"]) == 0
    capsys.readouterr()
    assert main(["status"]) == 0
    assert '"records": 5' in capsys.readouterr().out
    monkeypatch.setenv("MEMD_DATA", str(tmp_path / "restored"))
    assert main(["import", "memd", "--export", "b.jsonl"]) == 0
    assert str(tmp_path / "restored") in capsys.readouterr().out
    assert main(["export", "--out", "b2.jsonl"]) == 0
    assert {r["id"] for r in _lines("b2.jsonl")} == {r["id"] for r in _lines("b.jsonl")}
    assert not os.path.exists("memd-data")


def test_an_explicit_data_root_wins_over_memd_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMD_DATA", str(tmp_path / "other"))
    assert main(["export", "--data", _store(tmp_path / "real", 2), "--out", "b.jsonl"]) == 0
    assert len(_lines("b.jsonl")) == 2
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("cmd", [["export", "--out", "x.jsonl"], ["reindex"], ["rebuild-index"], ["status"]])
def test_a_missing_root_is_an_error_and_is_not_created(tmp_path, cmd, capsys):
    root = tmp_path / "nowhere"
    assert main([*cmd, "--data", str(root)]) == 1
    assert str(root) in _one_error_line(capsys)
    assert not root.exists() and os.listdir(".") == []


@pytest.mark.parametrize("cmd", [["export", "--out", "x.jsonl"], ["reindex"], ["rebuild-index"], ["status"]])
def test_an_unknown_namespace_is_an_error_and_is_not_created(tmp_path, cmd, capsys):
    root = _store(tmp_path / "real", 1)
    before = sorted(os.listdir(os.path.join(root, "keys")))
    assert main([*cmd, "--data", root, "--namespace", "typo"]) == 1
    assert "typo" in _one_error_line(capsys)
    assert sorted(os.listdir(os.path.join(root, "keys"))) == before
    assert os.listdir(os.path.join(root, "store", "ns")) == ["default"]
    assert os.listdir(".") == []


def test_status_does_not_create_the_default_namespace(tmp_path, capsys):
    root = _store(tmp_path / "real", 1, namespace="acme")
    assert main(["status", "--data", root]) == 0
    assert "acme: " in capsys.readouterr().out
    assert os.listdir(os.path.join(root, "store", "ns")) == ["acme"]


def test_an_empty_namespace_still_exports_nothing_and_succeeds(tmp_path):
    root = _store(tmp_path / "real", 0)
    assert main(["export", "--data", root, "--out", "b.jsonl"]) == 0
    assert _lines("b.jsonl") == []


@pytest.mark.s3
@pytest.mark.skipif(not os.environ.get("MEMD_TEST_S3_ENDPOINT"), reason="needs MEMD_TEST_S3_ENDPOINT")
def test_the_checks_work_on_an_s3_root(tmp_path, monkeypatch, capsys):
    boto3 = pytest.importorskip("boto3")
    key = os.environ.get("MEMD_TEST_S3_ACCESS_KEY", "minioadmin")
    secret = os.environ.get("MEMD_TEST_S3_SECRET_KEY", "minioadmin")
    for k, v in (("ENDPOINT", os.environ["MEMD_TEST_S3_ENDPOINT"]), ("ACCESS_KEY", key), ("SECRET_KEY", secret)):
        monkeypatch.setenv(f"MEMD_S3_{k}", v)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("MEMD_LOCAL_DIR", str(tmp_path / "local"))
    c = boto3.client("s3", endpoint_url=os.environ["MEMD_TEST_S3_ENDPOINT"], aws_access_key_id=key,
                     aws_secret_access_key=secret, region_name="us-east-1")
    bucket = f"memd-cli-{uuid.uuid4().hex[:8]}"
    c.create_bucket(Bucket=bucket)
    try:
        root = f"s3://{bucket}/r"
        assert main(["status", "--data", root]) == 1
        assert main(["export", "--data", root, "--out", "x.jsonl"]) == 1
        assert root in capsys.readouterr().err
        assert "Contents" not in c.list_objects_v2(Bucket=bucket)
        _store(root, 3)
        assert main(["export", "--data", root, "--out", "b.jsonl"]) == 0
        assert len(_lines("b.jsonl")) == 3
        assert main(["status", "--data", root]) == 0
    finally:
        for o in c.list_objects_v2(Bucket=bucket).get("Contents", []):
            c.delete_object(Bucket=bucket, Key=o["Key"])
        c.delete_bucket(Bucket=bucket)


# --------------------------------------------------------- the backup file

def test_a_failed_export_leaves_the_previous_backup_alone(tmp_path, monkeypatch, capsys):
    root = _store(tmp_path / "real", 1)
    with open("b.jsonl", "w") as f:
        f.write("the last good backup")

    def boom(self, namespace=None):
        raise OSError("disk trouble")
    monkeypatch.setattr(Memory, "export_jsonl", boom)
    assert main(["export", "--data", root, "--out", "b.jsonl"]) == 1
    assert "disk trouble" in _one_error_line(capsys)
    assert open("b.jsonl").read() == "the last good backup"
    assert os.listdir(".") == ["b.jsonl"]


def test_export_replaces_a_backup_and_keeps_its_mode_and_symlink(tmp_path):
    root = _store(tmp_path / "real", 2)
    with open("target.jsonl", "w") as f:
        f.write("old")
    os.chmod("target.jsonl", 0o600)
    os.symlink("target.jsonl", "b.jsonl")
    assert main(["export", "--data", root, "--out", "b.jsonl"]) == 0
    assert os.path.islink("b.jsonl") and len(_lines("target.jsonl")) == 2
    assert stat.S_IMODE(os.stat("target.jsonl").st_mode) == 0o600
    assert sorted(os.listdir(".")) == ["b.jsonl", "target.jsonl"]


def test_export_writes_through_a_path_that_is_not_a_regular_file(tmp_path):
    # (os.replace over /dev/null would replace the device)
    root = _store(tmp_path / "real", 1)
    assert main(["export", "--data", root, "--out", os.devnull]) == 0
    assert not os.path.isfile(os.devnull)


def test_a_temporary_file_of_a_killed_export_does_not_block_the_next_one(tmp_path):
    # a container's `memd` always has the same pid
    root = _store(tmp_path / "real", 2)
    stale = f".b.jsonl.{os.getpid()}.tmp"
    with open(stale, "w") as f:
        f.write("half")
    old = os.umask(0o027)
    try:
        assert main(["export", "--data", root, "--out", "b.jsonl"]) == 0
    finally:
        os.umask(old)
    assert len(_lines("b.jsonl")) == 2
    assert stat.S_IMODE(os.stat("b.jsonl").st_mode) == 0o640  # as a plain open() makes it
    assert sorted(os.listdir(".")) == [stale, "b.jsonl"]


@pytest.mark.skipif(not os.path.exists("/dev/stdout"), reason="needs /dev/stdout")
@pytest.mark.parametrize("to_file", [False, True])
def test_export_to_dev_stdout_reaches_a_pipe_and_a_redirect(tmp_path, to_file):
    root = _store(tmp_path / "real", 2)
    src = os.path.dirname(os.path.dirname(memd.__file__))
    cmd = [sys.executable, "-m", "memd.cli", "export", "--data", root, "--out", "/dev/stdout"]
    env = {**os.environ, "PYTHONPATH": src}
    if to_file:  # the shell's file stays the same file: later output lands in it too
        with open("redirected", "wb") as f:
            assert subprocess.run(cmd, env=env, stdout=f, timeout=120).returncode == 0
            assert os.fstat(f.fileno()).st_ino == os.stat("redirected").st_ino
        assert len(_lines("redirected")) == 2
    else:
        r = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert len(r.stdout.splitlines()) == 2


# ------------------------------------------------- MEMD_STATE_DIR: API keys

def _status_of(app_data, state, key) -> int:
    from memd.server.http import create_app

    with TestClient(create_app(data_dir=str(app_data), state_dir=str(state))) as c:
        return c.get("/v1/ns/acme/stats", headers={"Authorization": f"Bearer {key}"}).status_code


def test_keys_are_created_listed_and_revoked_where_the_server_reads_them(tmp_path, monkeypatch, capsys):
    state = tmp_path / "state"
    monkeypatch.setenv("MEMD_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("MEMD_STATE_DIR", str(state))
    assert main(["key", "create", "--ns", "acme"]) == 0
    made = json.loads(capsys.readouterr().out)
    assert not (tmp_path / "data").exists()
    assert _status_of(tmp_path / "data", state, made["key"]) == 200
    assert main(["key", "list"]) == 0
    assert made["key_id"] in capsys.readouterr().out
    assert main(["key", "revoke", made["key_id"]]) == 0
    assert _status_of(tmp_path / "data", state, made["key"]) == 401


def test_the_cluster_environment_makes_no_s3_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMD_DATA", "s3://memd/cluster")
    monkeypatch.setenv("MEMD_STATE_DIR", str(tmp_path / "state"))
    assert main(["key", "create", "--ns", "acme"]) == 0
    key = json.loads(capsys.readouterr().out)["key"]
    assert KeyStore(str(tmp_path / "state" / "keys.toml.json")).authenticate(key)
    assert os.listdir(".") == []


def test_hosted_orgs_and_keys_use_the_state_dir(tmp_path, monkeypatch, capsys):
    from memd.hosted.store import AdminStore

    monkeypatch.setenv("MEMD_DATA", "s3://memd/cluster")
    monkeypatch.setenv("MEMD_STATE_DIR", str(tmp_path / "state"))
    assert main(["org", "create", "--name", "acme"]) == 0
    org = json.loads(capsys.readouterr().out)["org"]
    assert main(["key", "create", "--hosted", "--org", org, "--ns", "acme"]) == 0
    kid = json.loads(capsys.readouterr().out)["key_id"]
    store = AdminStore.for_data_root(str(tmp_path / "state"))
    assert [k["org_id"] for k in store.list_keys()] == [org]
    store.close()
    assert main(["key", "revoke", "--hosted", kid]) == 0
    assert os.listdir(".") == []


def test_an_explicit_data_root_wins_over_the_state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMD_STATE_DIR", str(tmp_path / "state"))
    assert main(["key", "create", "--ns", "acme", "--data", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "keys.toml.json").exists() and not (tmp_path / "state").exists()


def test_an_s3_root_without_a_state_dir_still_matches_the_server_and_warns(tmp_path, monkeypatch, capsys):
    """A single node on s3:// keeps its keys in the same relative directory
    the CLI writes: that setup works today, so it is a warning, not an error."""
    monkeypatch.setenv("MEMD_DATA", "s3://memd/single")
    assert main(["key", "create", "--ns", "acme"]) == 0
    out = capsys.readouterr()
    assert "MEMD_STATE_DIR" in out.err
    assert KeyStore("s3://memd/single/keys.toml.json").authenticate(json.loads(out.out)["key"])


@pytest.mark.parametrize("hosted", [[], ["--hosted"]])
def test_revoking_an_unknown_key_says_where_it_looked(tmp_path, monkeypatch, capsys, hosted):
    monkeypatch.setenv("MEMD_STATE_DIR", str(tmp_path / "state"))
    assert main(["key", "revoke", *hosted, "nokey"]) == 1
    out = capsys.readouterr()
    assert out.out.strip() == "not found" and str(tmp_path / "state") in out.err


# ------------------------------------------------------------ import mem0

def _mem0(tmp_path, *rows) -> str:
    f = tmp_path / "mem0.json"
    f.write_text(json.dumps({"results": list(rows)}))
    assert main(["import", "mem0", "--export", str(f), "--data", str(tmp_path / "d")]) == 0
    return str(tmp_path / "d")


@pytest.mark.parametrize("row", [
    {"agent_id": "support-bot", "run_id": "r1", "org_id": "o"},
    {"agent_id": "support-bot", "session_id": "r1", "org_id": "o", "metadata": None},
    {"metadata": {"agent_id": "support-bot", "run_id": "r1", "org_id": "o"}},
    {"agent_id": "support-bot", "run_id": "r1", "org_id": "o", "metadata": "a string"},
    {"agent_id": "support-bot", "run_id": "r1", "org_id": "o", "metadata": {"agent_id": "other-bot"}},
])
def test_a_mem0_import_keeps_agent_session_and_org(tmp_path, row):
    m = Memory(_mem0(tmp_path, {"memory": "likes tea", "user_id": "u", **row}))
    try:
        rec = json.loads(m.export_jsonl())
        assert rec["scope"] == {"user": "u", "agent": "support-bot", "session": "r1", "org": "o"}
        assert not m.search("tea", agent_id="other-bot").items
        assert len(m.search("tea", agent_id="support-bot").items) == 1
        assert len(m.search("tea", user_id="u").items) == 1
    finally:
        m.close()


def _kept(root) -> list[dict]:
    assert main(["export", "--data", root, "--out", "kept.jsonl"]) == 0
    return _lines("kept.jsonl")


def test_numeric_scope_ids_are_imported_as_strings(tmp_path):
    # an integer went to the log, the index refused it, and the namespace
    # could not be opened again
    root = _store(tmp_path / "d", 1)
    _mem0(tmp_path, {"memory": "likes tea", "user_id": 7, "agent_id": 8, "run_id": 9, "org_id": 0})
    recs = _kept(root)
    assert [r["content"] for r in recs][:1] == ["fact number 0"] and len(recs) == 2
    assert recs[1]["scope"] == {"user": "7", "agent": "8", "session": "9", "org": "0"}
    assert main(["rebuild-index", "--data", root]) == 0


@pytest.mark.parametrize("bad", [{"user_id": ["u"]}, {"agent_id": {"id": "a"}}, {"run_id": True},
                                 {"org_id": 1.5}, {"created_at": 10**30}, {"user_id": "\ud800"}])
def test_a_mem0_row_the_store_cannot_hold_is_refused_before_anything_is_written(tmp_path, capsys, bad):
    root = _store(tmp_path / "d", 1)
    f = tmp_path / "mem0.json"
    f.write_text(json.dumps([{"memory": "good", "user_id": "u"}, {"memory": "bad", **bad}]))
    for target in (root, str(tmp_path / "new")):
        capsys.readouterr()
        assert main(["import", "mem0", "--export", str(f), "--data", target]) == 1
        line = _one_error_line(capsys)
        assert "record 2" in line and "nothing was imported" in line
    assert not (tmp_path / "new").exists()
    assert len(_kept(root)) == 1


@pytest.mark.parametrize("bad", [
    {"scope": {"user": 1.5}}, {"scope": {"session": ["s"]}}, {"content": None}, {"kind": {}},
    {"entity_keys": [1]}, {"time": {"valid_from": {}}}, {"time": {"t_event": 10**30}},
    {"time": {"t_event": float("inf")}}, {"provenance": {"actor_id": ["a"]}},
    {"kind": "link", "meta": {"target": {"a": 1}}}])
def test_a_native_record_the_store_cannot_hold_is_refused_before_anything_is_written(tmp_path, capsys, bad):
    root = _store(tmp_path / "d", 1)
    good = _kept(root)[0]
    f = tmp_path / "e.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in ({**good, "id": "a"}, {**good, "id": "b", **bad})))
    capsys.readouterr()
    assert main(["import", "memd", "--export", str(f), "--data", root]) == 1
    line = _one_error_line(capsys)
    assert "record 2" in line and "nothing was imported" in line
    assert len(_kept(root)) == 1


def _logged(root, *changes) -> list[str]:
    """Records as an earlier version logged them: past the append check."""
    from memd.core.schema import MemoryRecord
    from memd.storage import engine as se

    m = Memory(root)
    try:
        good = json.loads(m.export_jsonl().splitlines()[0])
        recs = [MemoryRecord.from_dict({**good, "id": f"old-{i}", **c}) for i, c in enumerate(changes)]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(se, "_require_values", lambda rec: None)
            m._ns_for("default").append(recs)
    except (ValueError, OverflowError):  # (the index refused what the log took)
        pass
    finally:
        m.close()
    return [r.id for r in recs]


def test_an_export_names_the_records_an_import_will_refuse(tmp_path, capsys):
    root = _store(tmp_path / "d", 2)
    out = tmp_path / "b.jsonl"
    assert main(["export", "--data", root, "--out", str(out)]) == 0
    assert "warning" not in capsys.readouterr().err
    ids = _logged(root, {"time": {"t_event": "2024-01-01"}}, {"time": {"t_event": 2**70}})
    for args in (["--out", str(out)], []):
        assert main(["export", "--data", root, *args]) == 0
        err = capsys.readouterr().err
        assert "warning: 2 record(s)" in err and "memd import" in err, err
        assert all(i in err for i in ids) and "time.t_event" in err
    assert len(_lines(out)) == 4
    assert main(["import", "memd", "--export", str(out), "--data", str(tmp_path / "r")]) == 1


def test_a_link_with_an_integer_target_is_restored(tmp_path, capsys):
    """The index of an upgraded store serves it, so its backup must restore."""
    root = _store(tmp_path / "d", 1)
    _logged(root, {"kind": "link", "meta": {"target": 5}})
    out = tmp_path / "b.jsonl"
    assert main(["export", "--data", root, "--out", str(out)]) == 0
    assert "warning" not in capsys.readouterr().err
    new = str(tmp_path / "r")
    assert main(["import", "memd", "--export", str(out), "--data", new]) == 0
    assert {r["id"]: r["meta"] for r in _kept(new)}["old-0"] == {"target": "5"}


def test_a_scope_id_that_is_not_a_string_never_reaches_the_log(tmp_path):
    # the same loss through the Python API: the check is in the store
    root = _store(tmp_path / "d", 1)
    m = Memory(root)
    try:
        with pytest.raises(ValueError, match="user"):
            m.remember("likes tea", user_id=["7"])
    finally:
        m.close()
    assert len(_kept(root)) == 1


# ------------------------------------------------------- mistakes, --version

def test_version(capsys):
    with pytest.raises(SystemExit) as ex:
        main(["--version"])
    assert ex.value.code == 0 and memd.__version__ in capsys.readouterr().out


@pytest.mark.parametrize("content", [None, "not json", '{"a": 1}\nnot json', '["just a string"]',
                                     '{"id": "x", "namespace": "n", "kind": "fact"}', b"\xff\xfe\x00"])
def test_a_bad_import_file_is_one_line(tmp_path, capsys, content):
    f = tmp_path / "e.json"
    if isinstance(content, bytes):
        f.write_bytes(content)
    elif content is not None:
        f.write_text(content)
    assert main(["import", "mem0", "--export", str(f), "--data", str(tmp_path / "d")]) == 1
    _one_error_line(capsys)
    assert not (tmp_path / "d").exists()


def test_an_unwritable_out_path_is_one_line_before_the_export_runs(tmp_path, monkeypatch, capsys):
    root = _store(tmp_path / "real", 1)
    monkeypatch.setattr(Memory, "export_jsonl", lambda *a, **k: pytest.fail("exported first"))
    assert main(["export", "--data", root, "--out", str(tmp_path / "nope" / "x.jsonl")]) == 1
    assert "nope" in _one_error_line(capsys)


@pytest.mark.parametrize("cmd", [["export"], ["reindex"], ["status"], ["import", "mem0", "--export", "f.json"]])
def test_an_invalid_namespace_is_one_line(tmp_path, cmd, capsys):
    with open("f.json", "w") as f:
        json.dump([{"memory": "x"}], f)
    root = _store(tmp_path / "real", 1)
    assert main([*cmd, "--data", root, "--namespace", "../x"]) == 1
    assert "invalid namespace" in _one_error_line(capsys)
    if cmd[0] == "import":  # the one command that creates a root
        assert main([*cmd, "--data", str(tmp_path / "new"), "--namespace", "../x"]) == 1
        assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("cmd", [["import", "mem0", "--export", "f.json"], ["rebuild-index"]])
def test_a_namespace_another_process_holds_says_to_stop_it(tmp_path, monkeypatch, capsys, cmd):
    with open("f.json", "w") as f:
        json.dump([{"memory": "x"}], f)
    root = _store(tmp_path / "real", 1)
    src = os.path.dirname(os.path.dirname(memd.__file__))
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys; from memd import Memory; m = Memory(sys.argv[1]); "
         "print('up', flush=True); sys.stdin.read(); m.close()", root],
        env={**os.environ, "PYTHONPATH": src}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "up"
        assert main([*cmd, "--data", root]) == 1
        line = _one_error_line(capsys)
        assert "stop" in line and "another process" in line
        # export and status forward to the holder, as before
        assert main(["export", "--data", root, "--out", "b.jsonl"]) == 0
        assert len(_lines("b.jsonl")) == 1
    finally:
        holder.stdin.close()
        holder.wait(60)


# ---------------------------------------------------------- rebuild-index

def test_rebuild_index_repairs_the_derived_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMD_LEXICAL_BACKEND", "fts5")
    root = str(tmp_path / "real")
    m = Memory(root)
    m.remember("東京タワーに行きました", user_id="u")
    m.remember("likes tea", user_id="u")
    m.close()
    # what an older version leaves when it changes a record: stale folded terms
    con = sqlite3.connect(os.path.join(root, "store", "_cache", "default.sqlite"))
    with con:
        assert con.execute("UPDATE records SET folded='stale' WHERE folded IS NOT NULL").rowcount == 1
    con.close()

    def lexical_hits() -> int:
        m = Memory(root)
        try:
            return sum("bm25" in i.lanes for i in m.search("東京タワー", user_id="u").items)
        finally:
            m.close()

    assert lexical_hits() == 0
    capsys.readouterr()
    assert main(["rebuild-index", "--data", root]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["namespace"] == "default" and rep["records"] == 2 and rep["embedded"] == 2
    assert lexical_hits() == 1
    m = Memory(root)
    st = m.stats()
    m.close()
    assert st["records"] == 2 and st["vectors"] == 2

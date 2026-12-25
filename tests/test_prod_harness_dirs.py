"""Eval runs clean up after themselves and keep to their own directories."""
import os
import tempfile

import pytest

from memd.harness import run


@pytest.fixture()
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def leftovers(root):
    # the embedding model cache also lives in the temp directory, on purpose
    return [d for d in os.listdir(root) if d.startswith("memd-harness-")]


def test_runs_leave_nothing_in_the_temp_directory(tmp_root):
    assert run.run_adversarial()["passed"]
    run.run_halumem()
    run.run_longmemeval(users=1)
    assert leftovers(tmp_root) == []


def test_a_failed_run_leaves_nothing_either(tmp_root, monkeypatch):
    def boom(mem):
        raise RuntimeError("probe crashed")

    monkeypatch.setattr(run.adversarial, "run_probes", boom)
    with pytest.raises(RuntimeError, match="probe crashed"):
        run.run_adversarial()
    assert leftovers(tmp_root) == []


def test_a_given_directory_keeps_the_callers_files_and_the_stores(tmp_path):
    base = tmp_path / "eval"
    base.mkdir()
    (base / "notes.txt").write_text("mine")
    for _ in range(2):  # the second run starts from empty stores again
        run.run_adversarial(str(base))
    assert (base / "notes.txt").read_text() == "mine"
    assert (base / "adversarial").is_dir()


def test_systems_do_not_share_a_given_directory(tmp_path):
    """One shared store gave each baseline the records of the system before
    it, so --data-dir changed the baseline numbers."""
    alone = run.run_longmemeval(users=1)
    given = run.run_longmemeval(str(tmp_path / "eval"), users=1)
    key = lambda rs: [(r.system, r.summary()["accuracy"], r.summary()["tokens_per_query_avg"]) for r in rs]
    assert key(given) == key(alone)

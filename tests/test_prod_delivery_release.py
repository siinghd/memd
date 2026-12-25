"""What a release waits for, and the interpreters CI runs."""
import json
import os
import re
import subprocess
import sys
import tomllib

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _read(*parts: str) -> str:
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def _workflow(name: str) -> dict:
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load(_read(".github", "workflows", name))
    wf["on"] = wf.pop(True)  # YAML 1.1 reads the bare key `on` as a boolean
    return wf


def _steps(job: dict) -> str:
    return "\n".join(s.get("run", "") for s in job["steps"])


def test_publishing_waits_for_the_real_data_gate_and_the_crash_oracle():
    jobs = _workflow("release-pypi.yml")["jobs"]
    for publisher in ("publish-pypi", "github-release"):
        used = {jobs[n].get("uses"): jobs[n] for n in jobs[publisher]["needs"]}
        assert "./.github/workflows/nightly-crash-oracle.yml" in used, publisher
        gate = used["./.github/workflows/nightly-gate.yml"]
        # without it, a dataset that cannot be fetched passes unmeasured
        assert gate["with"]["require_data"] is True
    for name in ("nightly-gate.yml", "nightly-crash-oracle.yml"):
        assert "workflow_call" in _workflow(name)["on"], name
    assert "--require-data" in _steps(_workflow("nightly-gate.yml")["jobs"]["lme-gate"])


@pytest.mark.parametrize("flags, code", [([], 0), (["--require-data"], 1)])
def test_lme_gate_without_data_skips_unless_data_is_required(tmp_path, flags, code):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bench", "lme_gate.py"),
                        "--data", str(tmp_path / "absent.json"), *flags],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == code, r.stderr
    assert json.loads(r.stdout)["reason"] == "dataset unavailable"


def test_ci_runs_every_python_version_the_package_claims():
    legs = {leg["python"] for leg in
            _workflow("ci.yml")["jobs"]["test"]["strategy"]["matrix"]["include"]}
    claimed = set(re.findall(r"Python :: (3\.\d+)", " ".join(
        tomllib.loads(_read("pyproject.toml"))["project"]["classifiers"])))
    assert claimed <= legs
    # requires-python has no upper bound: the current interpreters install memd
    assert {"3.13", "3.14"} <= legs

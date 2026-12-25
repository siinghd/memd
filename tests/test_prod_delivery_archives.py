"""The sdist and the wheel, and the types a user's type checker sees."""
import os
import shutil
import subprocess
import sys
import tarfile
import typing
import zipfile

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    """(sdist, wheel) member names, built from a copy: an in-place build
    writes build/ and *.egg-info into the source tree."""
    pytest.importorskip("setuptools", minversion="68")
    work = tmp_path_factory.mktemp("build")
    tree = work / "tree"
    tree.mkdir()
    for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
        if os.path.exists(os.path.join(ROOT, name)):
            shutil.copy(os.path.join(ROOT, name), tree / name)
    skip = shutil.ignore_patterns("__pycache__", "*.egg-info", "node_modules")
    for name in ("src", "tests"):
        shutil.copytree(os.path.join(ROOT, name), tree / name, ignore=skip)
    code = ("from setuptools import build_meta as b\n"
            f"b.build_sdist({str(work)!r})\n"
            f"b.build_wheel({str(work)!r})\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=tree, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]
    (sdist,), (wheel,) = work.glob("*.tar.gz"), work.glob("*.whl")
    with tarfile.open(sdist) as t, zipfile.ZipFile(wheel) as z:
        return [n.split("/", 1)[-1] for n in t.getnames()], z.namelist()


def test_the_wheel_and_the_sdist_carry_the_py_typed_marker(archives):
    sdist, wheel = archives
    assert "memd/py.typed" in wheel
    assert "src/memd/py.typed" in sdist


def test_the_hosted_client_search_is_typed():
    from memd.engine.memory import SearchResult
    from memd.sdk import HostedMemory

    # `Any` would hide every mistake with the result from a type checker. The
    # name must resolve at run time too: MCP servers and other schema builders
    # read the annotations of the bound method
    assert typing.get_type_hints(HostedMemory.search)["return"] is SearchResult


def test_the_sdist_ships_no_partial_test_suite(archives):
    sdist, _ = archives
    assert [n for n in sdist if n.startswith("tests")] == []
    assert "src/memd/cli.py" in sdist

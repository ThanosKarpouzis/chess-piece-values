"""Tests for piecevalue_ext.size against scripts/check_month.py and on temporary repositories."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from piecevalue_ext import common, size

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_month_for_ext", REPO / "scripts" / "check_month.py")
check_month = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_month)


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def put(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commit(root: Path) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", "c")


@pytest.fixture
def root(tmp_path):
    """data/a changed once (10 bytes in history); data/local committed once and not counted."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    put(r, "data/a", "x" * 10)
    put(r, "data/local/z", "l" * 1000)
    put(r, "other", "o" * 500)
    commit(r)
    put(r, "data/a", "y" * 20)
    (r / "data/local/z").unlink()
    commit(r)
    return r


def test_equals_main_study_total_without_extension(root):
    rep = size.check_size(root)
    main = check_month.check_size(root, "2025-09")
    assert rep["ok"] and rep["total_bytes"] == main["repository_bytes"] == 30
    assert rep["history_only_bytes"] == main["git_history_only_bytes"] == 10


def test_real_repository_data_equals_main_study():
    if size.git(REPO, "rev-parse", "--is-shallow-repository").strip() == b"true":
        pytest.skip("shallow clone")
    rep, main = size.check_size(REPO), check_month.check_size(REPO, "2025-09")
    assert rep["trees"]["data"]["working_tree_bytes"] == main["working_tree_bytes"]
    assert rep["trees"]["data"]["history_only_bytes"] == main["git_history_only_bytes"]


def test_extension_counted_with_history_each_blob_once(root):
    put(root, "extension/low-ratings/games/a b.parquet", "g" * 7)
    put(root, "extension/low-ratings/copy", "g" * 7)  # the same blob twice
    put(root, "extension/x\tπ\n\"q\".json", "j" * 3)
    put(root, "data/moved", "x" * 10)  # the old data/a blob is at HEAD again
    commit(root)
    rep = size.check_size(root)
    assert rep["trees"]["extension"] == {"working_tree_bytes": 17, "history_only_bytes": 0}
    assert rep["trees"]["data"] == {"working_tree_bytes": 30, "history_only_bytes": 0}
    for p in ("low-ratings/games/a b.parquet", "low-ratings/copy", "x\tπ\n\"q\".json"):
        (root / "extension" / p).unlink()
    commit(root)
    rep = size.check_size(root)
    assert rep["trees"]["extension"] == {"working_tree_bytes": 0, "history_only_bytes": 10}
    assert rep["total_bytes"] == 40 and rep["history_only_blobs"] == 2


def test_untracked_extension_file_counts(root):
    put(root, "extension/new", "n" * 9)
    assert size.check_size(root)["total_bytes"] == 39


def test_blobs_of_other_branches_and_dropped_merges_count(root):
    git(root, "checkout", "-q", "-b", "side")
    put(root, "extension/side", "s" * 11)
    commit(root)
    (root / "extension/side").unlink()
    commit(root)
    git(root, "checkout", "-q", "main")
    put(root, "other", "changed")
    commit(root)
    git(root, "merge", "-q", "--no-ff", "-m", "m", "side")
    git(root, "branch", "-D", "side")  # the side commit is reachable only through the merge
    assert size.check_size(root)["trees"]["extension"]["history_only_bytes"] == 11
    git(root, "checkout", "-q", "-b", "other")
    put(root, "extension/other", "t" * 13)
    commit(root)
    git(root, "checkout", "-q", "main")
    assert size.check_size(root)["trees"]["extension"]["history_only_bytes"] == 24


def test_budget_gates_on_the_total(root, monkeypatch, capsys):
    monkeypatch.setattr(common, "BUDGET_BYTES", 31)
    assert size.main(["--root", str(root)]) == 0
    monkeypatch.setattr(common, "BUDGET_BYTES", 30)
    capsys.readouterr()
    assert size.main(["--root", str(root)]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert size.main(["--root", str(root), "--no-git"]) == 0  # 20 bytes in the working tree


def test_git_failure_and_shallow_clone_fail_closed(root, tmp_path):
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{root}", str(clone))
    rep = size.check_size(clone)
    assert not rep["ok"] and rep["total_bytes"] is None and "shallow" in rep["git_error"]
    plain = tmp_path / "plain"
    put(plain, "data/a", "x")
    assert not size.check_size(plain)["ok"]
    assert size.check_size(plain, no_git=True)["ok"]
    rep = size.check_size(root / "data")  # below the top of a repository
    assert not rep["ok"] and "not the top" in rep["git_error"]

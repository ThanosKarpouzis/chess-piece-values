"""Tests for piecevalue_ext.modelcheck: the real checks on main bands, and the gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

from types import SimpleNamespace

import pytest

from piecevalue_ext import check, combine, common, fits, modelcheck
from test_ext_size import commit, git, put

REPO = Path(__file__).resolve().parents[2]
OK = {"ok": True, "problems": []}
CLEAN = {"commit": "abc", "dirty": False}
REAL_EXTRACTION, REAL_UNTOUCHED = modelcheck.check_extraction, check.check_main_study_untouched


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A tree with source files and stand-ins for the checks that need the study's data."""
    for f in ("src/piecevalue/model.py", "src/piecevalue_ext/combine.py", "uv.lock"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(f)
    common.ext_dir(tmp_path).mkdir(parents=True)
    for name in ("check_extraction", "check_model", "check_combination"):
        monkeypatch.setattr(modelcheck, name, lambda root: dict(OK))
    monkeypatch.setattr(check, "check_main_study_untouched", lambda root: dict(OK))
    monkeypatch.setattr(modelcheck, "code_commit", lambda: dict(CLEAN))
    return tmp_path


def cli(root, *args) -> int:
    return modelcheck.main(["run", "--root", str(root), *args])


def refused(root, match):
    with pytest.raises(RuntimeError, match=match):
        modelcheck.require_passed(root)


# --------------------------------------------------------------------------- real main bands


def test_check_2_fit_of_800_999_reproduces_the_report():
    got = modelcheck.check_model(REPO)
    assert got["ok"] and got["compared"] == 20 and got["max_relative_difference"] <= 1e-6


def test_check_3_single_bands_reproduce_the_report():
    got = modelcheck.check_combination(REPO)
    assert got["ok"] and got["compared"] == 8 * 20 * 4


def test_check_3_fails_when_a_reference_value_differs(monkeypatch):
    bands = modelcheck.main_bands(REPO)
    bands["4"]["quantities"]["v_R"]["interval"]["hi"] *= 1 + 2e-6
    monkeypatch.setattr(modelcheck, "main_bands", lambda root: bands)
    got = modelcheck.check_combination(REPO)
    assert not got["ok"] and got["problems"] == ["band 4 v_R hi differs"]


def test_check_3_fails_when_the_combination_is_wrong(monkeypatch):
    real = combine._average
    monkeypatch.setattr(combine, "_average", lambda a, w: real(a, w) + 1e-4)
    assert not modelcheck.check_combination(REPO)["ok"]


def test_check_2_fails_when_the_fit_did_not_converge(monkeypatch):
    values = {q: r["point"] for q, r in modelcheck.main_bands(REPO)["0"]["quantities"].items()}
    monkeypatch.setattr(fits, "prepare", lambda *a: None)
    for converged in (True, False):
        monkeypatch.setattr(modelcheck.SN, "fit", lambda prep: SimpleNamespace(
            derived=values, converged=converged))
        got = modelcheck.check_model(REPO)
        assert got["ok"] is converged
        assert got["problems"] == ([] if converged else ["the fit did not converge"])


# --------------------------------------------------------------------------- pieces


@pytest.mark.parametrize("a, b, want", [
    (2.0, 2.0, 0.0), (1.1, 1.0, 0.1), (-1.0, 1.0, 2.0), (0.0, 0.0, 0.0), (1e-9, 0.0, math.inf),
    (None, math.nan, 0.0), (1.0, None, math.inf), (math.nan, 1.0, math.inf),
])
def test_relative_difference(a, b, want):
    assert modelcheck.relative_difference(a, b) == pytest.approx(want)


def test_compare_uses_the_fixed_tolerance():
    assert modelcheck.TOLERANCE == 1e-6
    assert modelcheck._compare([("x", 1 + 9e-7, 1.0)])["ok"]
    got = modelcheck._compare([("x", 1 + 1.1e-6, 1.0), ("y", 1.0, 1.0)])
    assert not got["ok"] and got["problems"] == ["x differs"]
    assert not modelcheck._compare([])["ok"]


def _extraction_tree(root) -> dict:
    for p in (common.games_path(root, 3), common.positions_path(root, 3)):
        p.parent.mkdir(parents=True)
        p.write_text(p.parent.name)
    common.manifest_path(root).write_text(json.dumps(
        {"shard": 3, "positions_sha256": common.sha256_file(common.positions_path(root, 3))}) + "\n")
    return {"ok": True, "pinned_games_sha256": {"3": common.sha256_file(common.games_path(root, 3))},
            "checks": {"same_rows": {"ok": True}, "eligible_counts": {"ok": True}}}


def test_recorded_extraction_check(tmp_path):
    doc = _extraction_tree(tmp_path)

    def result(d):
        common.check_path(tmp_path).write_text(json.dumps(d))
        return modelcheck.check_extraction(tmp_path)

    assert result(doc)["ok"]
    assert not result(doc | {"ok": False})["ok"]
    assert not result(doc | {"checks": doc["checks"] | {"same_rows": {"ok": False}}})["ok"]
    assert not result(doc | {"pinned_games_sha256": None})["ok"]
    common.positions_path(tmp_path, 3).write_text("other")
    assert result(doc)["problems"] == ["shard 3: positions file differs from the manifest"]
    common.positions_path(tmp_path, 3).write_text("positions")
    common.games_path(tmp_path, 3).write_text("other")
    assert result(doc)["problems"] == ["shard 3: games file changed since the extraction check"]


# --------------------------------------------------------------------------- run and gate


def test_run_writes_a_record_that_the_gate_accepts(root, capsys):
    refused(root, "missing")
    assert cli(root, "--tests-passed", "12") == 0
    doc = json.loads(modelcheck.path(root).read_text())
    assert doc["ok"] and list(doc["checks"]) == sorted(modelcheck.CHECK_NAMES)
    assert doc["checks"]["4_test_suite"]["passed"] == 12
    assert "not verified" in doc["checks"]["4_test_suite"]["note"]
    assert set(doc["source_sha256"]) == {"src/piecevalue/model.py", "src/piecevalue_ext/combine.py",
                                         "uv.lock"}
    modelcheck.require_passed(root)
    assert "FAIL" not in capsys.readouterr().out


@pytest.mark.parametrize("args", [(), ("--tests-passed", "0")])
def test_test_suite_count_is_required(root, args):
    assert cli(root, *args) == 1
    refused(root, "did not pass")


def test_there_is_no_tolerance_option(root):
    with pytest.raises(SystemExit):
        cli(root, "--tolerance", "1")


@pytest.mark.parametrize("name", ["check_extraction", "check_model", "check_combination"])
def test_a_failed_or_crashed_check_blocks(root, monkeypatch, name):
    def crash(root):
        raise ValueError("unreadable")

    for stand_in in (lambda root: {"ok": False, "problems": ["x"]}, crash):
        monkeypatch.setattr(modelcheck, name, stand_in)
        assert cli(root, "--tests-passed", "5") == 1
        refused(root, "did not pass")


def test_changed_main_study_blocks(root, monkeypatch):
    monkeypatch.setattr(check, "check_main_study_untouched", lambda root: {"ok": False, "problems": ["x"]})
    assert cli(root, "--tests-passed", "5") == 1
    refused(root, "did not pass")


@pytest.mark.parametrize("dirty", [True, None])
def test_dirty_tree_blocks(root, monkeypatch, dirty, capsys):
    monkeypatch.setattr(modelcheck, "code_commit", lambda: {"commit": "abc", "dirty": dirty})
    assert cli(root, "--tests-passed", "5") == 0
    assert "will not accept" in capsys.readouterr().out
    refused(root, "dirty or unknown")


def test_any_source_change_blocks(root):
    cli(root, "--tests-passed", "5")
    model, new = root / "src/piecevalue/model.py", root / "src/piecevalue_ext/new.py"
    new.write_text("x")
    refused(root, "new.py")
    new.unlink()
    modelcheck.require_passed(root)
    model.write_text("changed")
    refused(root, "model.py")
    model.unlink()
    refused(root, "model.py")


def test_altered_data_blocks(root, monkeypatch):
    """The gate repeats checks 1 and 4 on the files as they are, not as recorded."""
    cli(root, "--tests-passed", "5")
    for d in ("data", "manifests", "reports", "src/piecevalue_check"):
        put(root, f"{d}/file", d)
    put(root, "scripts/check_month.py", "code")
    common.check_path(root).write_text(json.dumps(_extraction_tree(root)))
    git(root, "init", "-q", "-b", "main")
    commit(root)
    git(root, "tag", "approved")
    monkeypatch.setattr(common, "MAIN_STUDY_COMMIT", "approved")
    monkeypatch.setattr(modelcheck, "check_extraction", REAL_EXTRACTION)
    monkeypatch.setattr(check, "check_main_study_untouched", REAL_UNTOUCHED)
    modelcheck.require_passed(root)

    games = common.games_path(root, 3)
    games.write_text("altered")
    refused(root, "shard 3: games file changed")
    games.write_text("games")
    modelcheck.require_passed(root)
    put(root, "data/file", "altered")
    refused(root, "changed: data/file")
    put(root, "data/file", "data")
    common.check_path(root).unlink()
    refused(root, "not completed")


def test_invalid_file_blocks(root):
    modelcheck.path(root).write_text("{}")
    refused(root, "not a valid model check")

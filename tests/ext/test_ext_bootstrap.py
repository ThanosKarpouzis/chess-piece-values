"""Tests for piecevalue_ext.bootstrap: committed band-0 replicates reproduced, synthetic new bands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from test_ext_fits import MONTH, REPO, make_tree, raw_rows

from piecevalue import bootstrap as B
from piecevalue_ext import bootstrap as X
from piecevalue_ext import common, fits

COMMITTED = REPO / "data" / "replicates"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return make_tree(tmp_path_factory.mktemp("boot"))


@pytest.fixture(autouse=True)
def fresh_cache():
    B._CACHE.update(key=None, prep=None)


@pytest.fixture
def gate(monkeypatch):
    """The gate opened for synthetic data; holds the roots it was asked about."""
    calls = []
    mod = types.ModuleType("piecevalue_ext.modelcheck")
    mod.require_passed = calls.append
    monkeypatch.setitem(sys.modules, "piecevalue_ext.modelcheck", mod)
    monkeypatch.setattr("piecevalue_ext.modelcheck", mod, raising=False)
    return calls


@pytest.fixture
def clean(monkeypatch):
    commit = {"commit": B.code_commit()["commit"], "dirty": False}
    monkeypatch.setattr(X, "code_commit", lambda: commit)
    monkeypatch.setattr(B, "code_commit", lambda: commit)
    monkeypatch.setattr(X, "code_change", lambda *a: None)


def run(tree, out, fit_ids=("primary",), bands=(100,), **kw):
    kw = {"workers": 0, "allow_dirty": True, "replicates": range(6), "batch_size": 2} | kw
    return X.run(tree, fit_ids, bands, out=out, **kw)


def files(out) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in Path(out).rglob("*")
            if p.is_file() and p.name != ".lock"}


def test_committed_band_0_replicates_reproduced(tmp_path):
    s = X.run(REPO, ["primary"], [0], out=tmp_path, workers=1, allow_dirty=True,
              replicates=range(2))
    assert s["errors"] == [] and s["written"] == 2 and s["not_started"] == 0
    d, ref = (o / MONTH / "primary" for o in (tmp_path, COMMITTED))
    assert (d / "seeds.json").read_bytes() == (ref / "seeds.json").read_bytes()
    ours, main = (json.loads((x / "point-band0.json").read_text()) for x in (d, ref))
    # Fitted numbers agree to rounding, not bit for bit: the last digits depend on the processor.
    fitted = ("params", "derived")
    assert {k: v for k, v in ours.items() if k not in (*fitted, "code")} == {
        k: v for k, v in main.items() if k not in (*fitted, "code")}
    assert ours["params"] == pytest.approx(main["params"], rel=1e-9, abs=1e-12)
    assert ours["derived"] == pytest.approx(main["derived"], rel=1e-9, abs=1e-12)
    got = B.read_replicates(tmp_path, MONTH, "primary", 0, n_expected=2, strict=True)
    want = B.read_replicates(COMMITTED, MONTH, "primary", 0, n_expected=1000, strict=True)
    assert got.names == want.names
    np.testing.assert_allclose(got.params, want.params[:2], rtol=1e-6, atol=1e-9)
    for c in B.STATUS_COLUMNS:
        assert list(got.status[c]) == list(want.status[c][:2]), c


def test_resume_gives_identical_files(tree, tmp_path, gate):
    both = dict(fit_ids=("primary", "S7"), bands=(100, 101))
    s = run(tree, tmp_path / "a", **both)
    assert s["written"] == s["planned"] == 4 + 4 * 3 and not s["errors"]
    whole = files(tmp_path / "a")
    B._CACHE.update(key=None, prep=None)
    run(tree, tmp_path / "b", **both, replicates=range(2))
    (tmp_path / "b" / MONTH / "S7" / f".x{B.TMP_MARK}1").write_text("partial")
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "b").rglob("*.*") if p.is_file()
              and p.name != ".lock" and B.TMP_MARK not in p.name}
    B._CACHE.update(key=None, prep=None)
    s = run(tree, tmp_path / "b", **both)
    assert s["temporaries_removed"] == 1 and s["written"] == 8
    assert files(tmp_path / "b") == whole
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())
    assert run(tree, tmp_path / "b", **both)["planned"] == 0
    reps = {(f, b): B.read_replicates(tmp_path / "b", MONTH, f, b, 6, strict=True).params
            for f in both["fit_ids"] for b in both["bands"]}
    assert len({p.tobytes() for p in reps.values()}) == 4
    assert all(np.isfinite(p).any() for p in reps.values())


def test_player_batch_refits_with_hand_drawn_player_weights(tree, tmp_path, gate):
    """Stored S7 replicates equal refits with weights drawn here from the seed scheme."""
    s = run(tree, tmp_path, ("S7",), (101,), replicates=range(3), batch_size=3)
    assert not s["errors"]
    stored = B.read_replicates(tmp_path, MONTH, "S7", 101, 3, strict=True)
    point = json.loads((tmp_path / MONTH / "S7" / "point-band101.json").read_text())
    start = np.array([0.0 if v is None else v for v in point["params"]])
    games, _ = raw_rows(tree, 101)
    players = sorted(set(games["white_player"]) | set(games["black_player"]))
    prep = fits.prepare(tree, "S7", MONTH, 101)
    for r in range(3):
        rng = np.random.default_rng(np.random.SeedSequence(
            202612206404, spawn_key=(202509, 8, 101, r)))
        count = dict.fromkeys(players, 0)
        for i in rng.integers(0, len(players), size=len(players)):
            count[players[i]] += 1
        weights = np.array([count[w] * count[b] for w, b in zip(
            games["white_player"], games["black_player"])], dtype=float)
        want = fits.fit(prep, weights, start_params=start)
        assert np.isfinite(want.params).any()
        np.testing.assert_array_equal(stored.params[r], want.params.astype(np.float32))
        assert stored.status["iterations"][r] == want.iterations
        assert stored.status["n_games_exchange"][r] == want.sparse["exchange"].n_games


def test_point_only_fits_and_supported_pairs(tree, tmp_path, gate):
    s = run(tree, tmp_path, ("S2", "S3"), (100, 101))
    assert not s["errors"] and s["planned"] == 3
    assert set(files(tmp_path)) == {f"{MONTH}/{f}" for f in (
        "S2/seeds.json", "S2/point-band101.json", "S3/seeds.json", "S3/point-band100.json",
        "S3/point-band101.json")}
    with pytest.raises(ValueError, match="no fit of"):
        run(tree, tmp_path, ("S2",), (100,))
    with pytest.raises(ValueError, match="not part of the extension"):
        run(tree, tmp_path, ("S1",), (100,))


def test_default_plan_is_batches_of_200(tree, tmp_path, gate):
    s = X.run(tree, out=tmp_path, allow_dirty=True, max_minutes=0)
    assert (s["planned"], s["not_started"], s["written"]) == (7 + 10 + 2, 19, 0)
    plan = B.plan_batches(tmp_path, MONTH, "primary", 100, range(1000), X.BATCH_SIZE)
    assert [b.name for b in plan][::4] == ["band100-r0000-0199.parquet", "band100-r0800-0999.parquet"]


def test_default_directory_holds_results_only(tree, gate, clean):
    s = run(tree, None, ("S3",), allow_dirty=False)
    out = X.default_out(tree)
    assert not s["errors"] and s["out"] == str(out) and gate == [tree.resolve()]
    assert {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()} == {
        f"{MONTH}/S3/seeds.json", f"{MONTH}/S3/point-band100.json"}
    with B.run_lock(common.scratch_dir(tree) / "bootstrap"):
        with pytest.raises(RuntimeError, match="another bootstrap run"):
            run(tree, None, ("S3",))


def test_ignored_paths():
    ignored = ["scratch/low-ratings/bootstrap/.lock", "extension/low-ratings/replicates/.lock",
               f"extension/low-ratings/replicates/{MONTH}/S7/.band100-r0000-0199.parquet.tmp-12"]
    kept = f"extension/low-ratings/replicates/{MONTH}/S7/band100-r0000-0199.parquet"
    r = subprocess.run(["git", "check-ignore", *ignored, kept], cwd=REPO, capture_output=True,
                       text=True)
    assert r.stdout.split() == ignored


def test_gate_refuses_the_new_bands(tree, tmp_path, gate, monkeypatch, capsys):
    def closed(root):
        raise RuntimeError("checks 1 to 4 have not passed")

    monkeypatch.setattr(sys.modules["piecevalue_ext.modelcheck"], "require_passed", closed)
    monkeypatch.setattr(fits, "prepare", lambda *a: pytest.fail("prepared"))
    with pytest.raises(RuntimeError, match="have not passed"):
        run(tree, tmp_path / "o", ("primary",), (0, 101))
    assert X.main(["run", "--root", str(tree), "--out", str(tmp_path / "o"), "--allow-dirty"]) == 1
    assert "have not passed" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_dirty_tree_and_wrong_directories_refused(tree, tmp_path, gate, monkeypatch):
    for dirty in (True, None):
        monkeypatch.setattr(X, "code_commit", lambda: {"commit": "x", "dirty": dirty})
        for out, allow in ((None, False), (None, True), (tmp_path, False)):
            with pytest.raises(RuntimeError, match="dirty or unknown"):
                run(tree, out, allow_dirty=allow)
    monkeypatch.setattr(X, "code_commit", lambda: {"commit": "x", "dirty": False})
    for out in ("data/replicates", "extension/low-ratings", "extension/low-ratings/replicates/x"):
        with pytest.raises(RuntimeError, match="outside data/ and extension/"):
            run(tree, tree / out)
    with pytest.raises(RuntimeError, match="holds bands"):
        run(tree, None, bands=(0,))


def test_tree_turning_dirty_writes_no_point(tree, gate, clean, monkeypatch):
    monkeypatch.setattr(B, "code_commit", lambda: {"commit": "x", "dirty": True})
    s = run(tree, None, bands=(101,))
    assert "became dirty" in s["errors"][0]["error"] and s["written"] == 0
    assert s["not_started"] == 3
    assert not (X.default_out(tree) / MONTH / "primary" / "point-band101.json").exists()


def test_changed_data_refused_on_resume(tree, tmp_path, gate):
    run(tree, tmp_path, replicates=range(2))
    path = tmp_path / MONTH / "primary" / "point-band100.json"
    point = json.loads(path.read_text())
    point["fingerprint"]["y_sha256"] = "0"
    path.write_text(json.dumps(point))
    s = run(tree, tmp_path)
    assert "fingerprint differs" in s["errors"][0]["error"]
    assert (s["written"], s["not_started"]) == (0, 1)  # the first error stops the run


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("name, refused", [
    *((f"src/piecevalue_ext/{n}.py", True) for n in ("fits", "load", "common", "bootstrap")),
    *((f, True) for f in ("src/piecevalue/model.py", "src/piecevalue/sensitivity.py",
                          "src/piecevalue/bootstrap.py", "src/piecevalue/counts.py",
                          "src/piecevalue/extract.py", "pyproject.toml", "uv.lock")),
    ("src/piecevalue_ext/report.py", False)])
def test_code_change_since_the_point_fit(tmp_path, tree, monkeypatch, name, refused):
    for f in (*X.CODE_FILES, "src/piecevalue_ext/report.py"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("v1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "a")
    first = _git(tmp_path, "rev-parse", "HEAD")
    assert X.code_change(first, tmp_path) is None
    (tmp_path / name).write_text("v2\n")
    _git(tmp_path, "commit", "-qam", "b")
    why = X.code_change(first, tmp_path)
    assert (name in why) if refused else why is None
    assert "unknown" in X.code_change("unknown", tmp_path)
    assert X.code_change(_git(tmp_path, "rev-parse", "HEAD"), tmp_path) is None


def test_resume_after_a_code_change_refused(tree, tmp_path, gate, monkeypatch):
    run(tree, tmp_path, replicates=range(2))
    monkeypatch.setattr(X, "code_change", lambda commit: "code changed: src/piecevalue_ext/fits.py")
    s = run(tree, tmp_path)
    assert "refusing to resume: code changed" in s["errors"][0]["error"] and s["written"] == 0


def test_raising_replicates(tree, tmp_path, gate, monkeypatch):
    real, calls = fits.fit, []

    def fit(prep, game_weight=None, start_params=None, bad=(3,)):
        calls.append(1)
        if len(calls) - 1 in bad:  # call 0 is the point fit
            raise ValueError("boom")
        return real(prep, game_weight, start_params)

    monkeypatch.setattr(fits, "fit", fit)
    s = run(tree, tmp_path / "a", replicates=range(10), batch_size=10)
    assert not s["errors"] and s["tasks"][-1]["raised"] == 1
    reps = B.read_replicates(tmp_path / "a", MONTH, "primary", 100, 10, strict=True)
    assert reps.status["error"][2] == "exception: ValueError: boom" and not reps.converged[2]
    assert np.isnan(reps.params[2]).all()
    calls.clear()
    monkeypatch.setattr(fits, "fit", lambda *a, **k: fit(*a, **k, bad=(3, 4)))
    s = run(tree, tmp_path / "b", replicates=range(20), batch_size=10)
    assert "BatchAborted: 2 of 10" in s["errors"][0]["error"] and s["not_started"] == 1
    assert not list((tmp_path / "b").rglob("*.parquet"))


def test_logs_hold_no_estimate(tree, tmp_path, gate, capsys):
    s = run(tree, tmp_path, replicates=range(2))
    keys = {"fit_id", "band", "file", "written", "prepare_seconds", "fit_seconds", "not_converged",
            "peak_rss_mb"}
    assert set(s["tasks"][0]) == keys
    assert set(s["tasks"][1]) == keys | {"seconds_per_fit", "replicates", "raised"}
    out, err = capsys.readouterr()
    assert out == "" and len(err.splitlines()) == 2


def test_spawned_workers_and_status(tree, tmp_path, gate, capsys):
    s = run(tree, tmp_path, bands=(100, 101), workers=2)
    assert not s["errors"] and s["written"] == 8
    assert X.main(["status", "--root", str(tree), "--out", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7
    assert lines[0].startswith("primary  band 100: point yes, 6/1000 replicates")
    assert "missing 6-999" in lines[0] and "point no, 0/0" in lines[2]


def test_dead_worker_stops_the_run():
    logs, errors = [], []
    tasks = [("primary", 100, os._exit, (3,))] + [("primary", 101, dict, ())] * 3
    assert X._run_tasks(tasks, 1, None, logs, errors) == 3
    assert not logs and len(errors) == 1 and "BrokenProcessPool" in errors[0]["error"]

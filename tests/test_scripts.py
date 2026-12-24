"""Tests for scripts/check_month.py and scripts/measure_chunk.py on synthetic months."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import counts as counts_mod
from piecevalue.extract import GAMES_SCHEMA, POSITIONS_SCHEMA, output_paths

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_month = _load("check_month")
measure_chunk = _load("measure_chunk")

MONTH = "2025-09"
REV = "r" * 40
PERM = [5, 2, 7, 1]
QUOTA = 4


def _games(shard: int, n: int) -> pa.Table:
    cols = {
        "game": [shard * 1000 + i for i in range(n)], "band": [i % 8 for i in range(n)],
        "cls": [0] * n, "rating_diff": [0] * n, "result": [1.0] * n, "n_plies": [40] * n,
        "white_player": [None] * n, "black_player": [None] * n,
    }
    return pa.table({k: pa.array(v, GAMES_SCHEMA.field(k).type) for k, v in cols.items()},
                    schema=GAMES_SCHEMA)


def _positions(games: pa.Table, per_game: int) -> pa.Table:
    ids = games.column("game").to_pylist()
    n = len(ids) * per_game
    cols = {f.name: [0] * n for f in POSITIONS_SCHEMA}
    cols["game"] = [g for g in ids for _ in range(per_game)]
    cols["promoted"] = [False] * n
    cols["anchor"] = [False] * n
    cols["clock"] = [None] * n
    return pa.table({k: pa.array(v, POSITIONS_SCHEMA.field(k).type) for k, v in cols.items()},
                    schema=POSITIONS_SCHEMA)


def _write(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def _line(root: Path, month: str, shard: int, per_band: int, *, s5: bool) -> dict:
    op = output_paths(root, month, shard)
    games = _games(shard, 8 * per_band)
    pos = _positions(games, 2)
    _write(op["games"], games)
    _write(op["positions"], pos)
    cnt = counts_mod.build_counts(op["games"], op["positions"])
    _write(op["counts"], cnt)
    rows_path = {"games": op["games"], "positions": op["positions"], "counts": op["counts"]}
    rows_written = {"games": games.num_rows, "positions": pos.num_rows, "counts": cnt.num_rows}
    if s5:
        g5 = games.slice(0, 8)
        p5 = _positions(g5, 1)
        _write(op["s5_games"], g5)
        _write(op["s5_positions"], p5)
        rows_path |= {"s5_games": op["s5_games"], "s5_positions": op["s5_positions"]}
        rows_written |= {"s5_games": g5.num_rows, "s5_positions": p5.num_rows}
    return {
        "shard": shard, "month": month, "revision": REV, "study_settings": True,
        "allow_dirty": False, "code_commit": {"commit": "abc", "dirty": False}, "s5": s5,
        "games_per_band": {str(b): per_band for b in range(8)},
        "rows_path": {k: v.relative_to(root).as_posix() for k, v in rows_path.items()},
        "rows_written": rows_written,
    }


def make_month(root: Path, month: str = MONTH, *, per_shard=(2, 2), shards=(5, 2)) -> list[dict]:
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    plan = {"month": month, "revision": REV, "permutation": PERM, "quota": QUOTA, "s5_shards": PERM[:2]}
    (root / "manifests" / f"{month}-plan.json").write_text(json.dumps(plan))
    lines = [_line(root, month, s, n, s5=s in PERM[:2]) for s, n in zip(shards, per_shard)]
    write_manifest(root, month, lines)
    return lines


def write_manifest(root: Path, month: str, lines: list[dict]) -> None:
    (root / "manifests" / f"{month}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def run_check(root: Path, *extra: str):
    out = root / "out.json"
    args = list(extra) if "--git" in extra else [*extra, "--no-git"]
    rc = check_month.main([MONTH, "--out", str(out), *[a for a in args if a != "--git"]], repo=root)
    return rc, json.loads(out.read_text())


@pytest.fixture
def root(tmp_path):
    make_month(tmp_path)
    return tmp_path


def test_check_passes_consistent_month(root):
    rc, rep = run_check(root)
    assert rc == 0 and rep["ok"], rep
    assert rep["checks"]["quota"]["bands"]["3"] == {"taken": 4, "remaining": 0, "at_quota": True}
    assert rep["checks"]["provenance"]["s5_shards_done"] == [2, 5]
    assert rep["checks"]["files"]["total_games"] == 32
    assert rep["checks"]["combined_counts"]["status"] == "missing"
    assert rep["checks"]["reference_mix"]["present"] is False
    assert rep["checks"]["size"]["working_tree_bytes"] > 0


def test_check_quota_short(tmp_path):
    make_month(tmp_path, per_shard=(2, 1))
    rc, rep = run_check(tmp_path)
    assert rc == 1 and not rep["checks"]["quota"]["ok"]
    assert rep["checks"]["quota"]["bands"]["0"]["remaining"] == 1
    assert rep["checks"]["files"]["ok"]


def test_check_row_count_mismatch(root):
    lines = [json.loads(x) for x in (root / "manifests" / f"{MONTH}.jsonl").read_text().splitlines()]
    lines[0]["rows_written"]["positions"] += 1
    write_manifest(root, MONTH, lines)
    rc, rep = run_check(root)
    assert rc == 1 and not rep["checks"]["files"]["ok"]


def test_check_file_without_manifest_line(root):
    src = root / "data" / "games" / MONTH / "shard-00002.parquet"
    shutil.copy(src, src.with_name("shard-00009.parquet"))
    rc, rep = run_check(root)
    assert rc == 1 and any("shard-00009" in p for p in rep["checks"]["files"]["problems"])


def test_check_manifest_line_without_file(root):
    (root / "data" / "counts" / MONTH / "shard-00002.parquet").unlink()
    rc, rep = run_check(root)
    assert rc == 1 and any("missing" in p for p in rep["checks"]["files"]["problems"])


@pytest.mark.parametrize("edit", [
    lambda ln: ln.update(study_settings=False),
    lambda ln: ln.update(allow_dirty=True),
    lambda ln: ln.update(code_commit={"commit": "abc", "dirty": True}),
    lambda ln: ln.update(revision="x" * 40),
])
def test_check_provenance_violations(root, edit):
    lines = [json.loads(x) for x in (root / "manifests" / f"{MONTH}.jsonl").read_text().splitlines()]
    edit(lines[1])
    write_manifest(root, MONTH, lines)
    rc, rep = run_check(root)
    assert rc == 1 and not rep["checks"]["provenance"]["ok"]


def test_check_s5_wrong_shard(root):
    lines = [json.loads(x) for x in (root / "manifests" / f"{MONTH}.jsonl").read_text().splitlines()]
    lines[0]["s5"] = False
    write_manifest(root, MONTH, lines)
    rc, rep = run_check(root)
    assert rc == 1 and not rep["checks"]["provenance"]["ok"]


def test_check_size_over_budget(root, monkeypatch):
    monkeypatch.setattr(check_month, "BUDGET_BYTES", 10)
    rc, rep = run_check(root)
    assert rc == 1 and not rep["checks"]["size"]["ok"]
    assert MONTH in rep["checks"]["size"]["per_month_bytes"]


def test_check_size_ignores_local(root):
    base = run_check(root)[1]["checks"]["size"]["working_tree_bytes"]
    (root / "data" / "local").mkdir()
    (root / "data" / "local" / "big.bin").write_bytes(b"x" * 1000)
    assert run_check(root)[1]["checks"]["size"]["working_tree_bytes"] == base


def test_check_combined_counts(root):
    files = sorted((root / "data" / "counts" / MONTH).glob("shard-*.parquet"))
    counts_mod.combine_counts(files, root / "data" / "counts" / f"{MONTH}.parquet")
    rc, rep = run_check(root)
    assert rc == 0 and rep["checks"]["combined_counts"]["sum_n"] == rep["checks"]["files"]["total_positions"]
    # a wrong combined table fails
    t = pq.read_table(root / "data" / "counts" / f"{MONTH}.parquet")
    bad = t.set_column(t.schema.get_field_index("n"), "n", pa.array([v + 1 for v in t["n"].to_pylist()], pa.int64()))
    pq.write_table(bad, root / "data" / "counts" / f"{MONTH}.parquet")
    rc, rep = run_check(root)
    assert rc == 1 and not rep["checks"]["combined_counts"]["ok"]


def test_check_require_combined(root):
    assert run_check(root)[0] == 0
    rc, rep = run_check(root, "--require-combined")
    assert rc == 1 and not rep["checks"]["combined_counts"]["ok"]


def test_check_reference_mix_reported(root):
    (root / "manifests" / f"{MONTH}-reference-mix.json").write_text("{}")
    assert run_check(root)[1]["checks"]["reference_mix"]["present"] is True


# ---------------------------------------------------------------------------
# measure_chunk

MAIN_M, HOLD_M = "2025-09", "2024-09"


def make_holdout(root: Path, *, main_per_shard=(2, 2), s5_first=True) -> None:
    make_month(root, MAIN_M, per_shard=main_per_shard)
    (root / "manifests" / f"{HOLD_M}-plan.json").write_text(
        json.dumps({"month": HOLD_M, "permutation": [3, 8, 1], "quota": QUOTA}))
    write_manifest(root, HOLD_M, [_line(root, HOLD_M, 3, 2, s5=True), _line(root, HOLD_M, 1, 2, s5=False)])
    (root / "data" / "counts" / f"{MAIN_M}.parquet").write_bytes(b"c" * 100)


def run_measure(root: Path, shard: int, *extra: str) -> dict:
    return measure_chunk.main([HOLD_M, str(shard), "--main-month", MAIN_M, "--no-glm",
                               "--out", str(root / "m.json"), *extra], repo=root)["budget"]


def test_measure_holdout_projection(tmp_path):
    make_holdout(tmp_path, main_per_shard=(2, 1))  # 3 of 4 games per band: not complete
    res = measure_chunk.main([HOLD_M, "3", "--main-month", MAIN_M, "--no-glm", "--no-git",
                              "--out", str(tmp_path / "m.json")], repo=tmp_path)
    assert json.loads((tmp_path / "m.json").read_text()) == res and "glm" not in res
    b = res["budget"]
    op = output_paths(tmp_path, HOLD_M, 3)
    n_games = 16
    q8 = 8 * measure_chunk.QUOTA
    main_bytes = sum(f.stat().st_size for k in ("games", "positions", "counts")
                     for f in (tmp_path / "data" / k / MAIN_M).rglob("*") if f.is_file()) + 100
    assert b["main_actual_bytes"]["total"] == main_bytes
    assert b["main_actual_is_final"] is False
    chunk_counts = op["counts"].stat().st_size / n_games * q8 / 1e6
    assert b["holdout_rows_mb_projected"] == pytest.approx(
        (op["games"].stat().st_size + op["positions"].stat().st_size) / n_games * q8 / 1e6)
    assert b["holdout_chunk_counts_mb_upper"] == pytest.approx(chunk_counts)
    assert b["holdout_combined_counts_mb_upper"] == pytest.approx(chunk_counts)
    assert b["holdout_counts_mb_upper"] == pytest.approx(2 * chunk_counts)
    s5 = op["s5_games"].stat().st_size + op["s5_positions"].stat().st_size
    assert b["holdout_s5_mb_projected"] == pytest.approx(2 * s5 / 1e6)
    assert b["git_history_only"] is None
    assert b["projected_total_mb"] == pytest.approx(
        main_bytes / 1e6 + b["holdout_rows_mb_projected"] + 2 * chunk_counts
        + b["holdout_s5_mb_projected"])
    assert b["threshold_mb"] == 90 and b["budget_mb"] == 100
    # main month incomplete: no rule from partial bytes
    assert b["rule"] is None and any("not at quota" in n for n in b["notes"])


def test_measure_holdout_non_s5_shard(tmp_path):
    make_holdout(tmp_path)
    b = run_measure(tmp_path, 1, "--no-git")
    assert b["holdout_s5_mb_projected"] is None and b["s5_note"]
    assert b["rule"] is None and any("leaves out S5" in n for n in b["notes"])
    assert b["main_actual_is_final"] is True


def test_measure_rule_null_with_no_git(tmp_path):
    make_holdout(tmp_path)
    b = run_measure(tmp_path, 3, "--no-git")
    assert b["rule"] is None and any("git history" in n for n in b["notes"])


def test_measure_rule_branches(tmp_path, monkeypatch):
    make_holdout(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-f", "data")
    _git(tmp_path, "commit", "-q", "-m", "one")
    monkeypatch.setattr(measure_chunk, "QUOTA", QUOTA)  # synthetic scale: a few KB per month
    assert run_measure(tmp_path, 3)["rule"] == "full"  # a few KB against 90 MB
    monkeypatch.setattr(measure_chunk, "HOLDOUT_SPLIT_MB", 0.0)
    assert run_measure(tmp_path, 3)["rule"] == "holdout as counts"  # 100 MB budget
    monkeypatch.setattr(measure_chunk, "BUDGET_MB", 0.0)
    assert run_measure(tmp_path, 3)["rule"] == "counts only"


def test_measure_git_failure_fails_closed(tmp_path):
    make_holdout(tmp_path)  # not a git repository
    b = run_measure(tmp_path, 3)
    assert b["git_history_only"] is None and b["rule"] is None


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_git_history_bytes_and_budget(tmp_path):
    make_holdout(tmp_path)
    _git(tmp_path, "init", "-q")
    old = tmp_path / "data" / "games" / MAIN_M / "old.bin"
    old.write_bytes(b"o" * 1234)
    (tmp_path / "data" / "local").mkdir()
    (tmp_path / "data" / "local" / "x.bin").write_bytes(b"l" * 999)
    _git(tmp_path, "add", "-f", "data")
    _git(tmp_path, "commit", "-q", "-m", "one")
    old.unlink()
    _git(tmp_path, "add", "-A", "data")
    _git(tmp_path, "commit", "-q", "-m", "two")
    for mod in (measure_chunk, check_month):
        h = mod.git_history_bytes(tmp_path)
        assert h["bytes"] == 1234  # old.bin only: HEAD blobs and data/local excluded
    b = run_measure(tmp_path, 3)
    assert b["git_history_only"]["bytes"] == 1234
    base = run_measure(tmp_path, 3, "--no-git")["projected_total_mb"]
    assert b["projected_total_mb"] == pytest.approx(base + 1234 / 1e6)
    (tmp_path / "data" / "counts" / f"{MAIN_M}.parquet").unlink()
    rc, rep = run_check(tmp_path, "--git")
    size = rep["checks"]["size"]
    assert size["git_history_only_bytes"] == 1234
    assert size["repository_bytes"] == size["working_tree_bytes"] + 1234
    assert size["gated_on"] == "repository"


def test_check_size_gates_on_repository_total(tmp_path, monkeypatch):
    make_month(tmp_path)
    _git(tmp_path, "init", "-q")
    big = tmp_path / "data" / "games" / MONTH / "old.bin"
    big.write_bytes(b"o" * 5000)
    _git(tmp_path, "add", "-f", "data")
    _git(tmp_path, "commit", "-q", "-m", "one")
    big.unlink()
    _git(tmp_path, "add", "-A", "data")
    _git(tmp_path, "commit", "-q", "-m", "two")
    work = check_month.check_size(tmp_path, MONTH, no_git=True)["working_tree_bytes"]
    monkeypatch.setattr(check_month, "BUDGET_BYTES", work + 100)  # fits the tree, not the history
    assert check_month.check_size(tmp_path, MONTH, no_git=True)["ok"] is True
    assert check_month.check_size(tmp_path, MONTH)["ok"] is False


def test_check_size_git_failure_fails_closed(root):
    s = check_month.check_size(root, MONTH)  # not a git repository
    assert s["ok"] is False and s["repository_bytes"] is None
    assert check_month.check_size(root, MONTH, no_git=True)["ok"] is True


def test_measure_default_mode_unchanged_keys(tmp_path):
    make_month(tmp_path)
    res = measure_chunk.main([MONTH, "5", "--no-glm", "--out", str(tmp_path / "m.json")], repo=tmp_path)
    assert {"main_month_rows_mb", "main_plus_holdout_rows_counts_s5_mb", "rule"} <= set(res["budget"])


def test_measure_missing_shard_clear_error(tmp_path):
    make_month(tmp_path)
    with pytest.raises(SystemExit, match="no manifest line for shard 99"):
        measure_chunk.main([MONTH, "99", "--no-glm", "--out", str(tmp_path / "m.json")], repo=tmp_path)


# ---------------------------------------------------------------------------
# reference mix


def write_ref(root: Path, **edit) -> dict:
    ref = counts_mod.reference_mix(root, MONTH, allow_dirty=True)
    ref["code_commit"] = {"commit": "abc", "dirty": False}
    ref.update(edit)
    (root / "manifests" / f"{MONTH}-reference-mix.json").write_text(json.dumps(ref))
    return ref


def test_reference_mix_passes(root):
    write_ref(root)
    rc, rep = run_check(root, "--require-reference-mix")
    rm = rep["checks"]["reference_mix"]
    assert rc == 0 and rm["all_subchecks_pass"] and all(rm["subchecks"].values()), rm


@pytest.mark.parametrize("edit,bad", [
    ({"allow_incomplete": True}, "allow_incomplete_false"),
    ({"code_commit": {"commit": "a", "dirty": True}}, "code_commit_clean"),
    ({"shards": [2]}, "shards_match_manifest"),
    ({"n_positions": 1}, "n_positions_match"),
    ({"wR": 0.5}, "shares_recomputed_equal"),
])
def test_reference_mix_violations(root, edit, bad):
    write_ref(root, **edit)
    rc, rep = run_check(root, "--require-reference-mix")
    rm = rep["checks"]["reference_mix"]
    assert rc == 1 and rm["subchecks"][bad] is False
    # a present file that fails a sub-check fails even without the flag
    rc2, rep2 = run_check(root)
    assert rc2 == 1 and rep2["checks"]["reference_mix"]["subchecks"][bad] is False


def test_reference_mix_sha_mismatch(root):
    ref = write_ref(root)
    name = next(iter(ref["sha256"]["games"]))
    ref["sha256"]["games"][name] = "0" * 64
    write_ref(root, sha256=ref["sha256"])
    rc, rep = run_check(root, "--require-reference-mix")
    assert rc == 1 and rep["checks"]["reference_mix"]["subchecks"]["sha256_match"] is False


def test_reference_mix_required_but_missing(root):
    rc, rep = run_check(root, "--require-reference-mix")
    assert rc == 1 and rep["checks"]["reference_mix"]["present"] is False


def test_bootstrap_batch_script_argument_handling():
    script = str(SCRIPTS / "run_bootstrap_batch.sh")
    r = subprocess.run(["bash", script], capture_output=True, text=True)
    assert r.returncode == 64 and "MONTHS FITS BANDS" in r.stderr
    r = subprocess.run(["bash", script, "2025-09", "primary", "0", "soon"],
                       capture_output=True, text=True)
    assert r.returncode == 64 and "MINUTES must be a number" in r.stderr
    r = subprocess.run(["bash", script, "--bogus"], capture_output=True, text=True)
    assert r.returncode == 64 and "unknown option" in r.stderr
    r = subprocess.run(["bash", script, "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "does NOT commit" in r.stdout


FAKE_UV = r"""#!/usr/bin/env bash
# fake uv: bootstrap and check_month are stubbed, other python is real
shift  # run
shift  # python
case "$*" in
  -m\ piecevalue.bootstrap\ run*) exit "${FAKE_BOOT_RC:-0}" ;;
  -m\ piecevalue.bootstrap\ status*) echo "status ok"; exit 0 ;;
  *check_month.py*)
    out=""; while [ $# -gt 0 ]; do [ "$1" = "--out" ] && out="$2"; shift; done
    case "${FAKE_CHECK:-ok}" in
      crash) exit 5 ;;
      stale) exit 0 ;;
      *) printf '%s' "$FAKE_CHECK_JSON" > "$out"; exit "${FAKE_CHECK_RC:-0}" ;;
    esac ;;
  *) exec python3 "$@" ;;
esac
"""


def _check_json(size_ok=True, other_ok=True):
    return json.dumps({"month": "2025-09", "ok": size_ok and other_ok, "checks": {
        "size": {"ok": size_ok, "working_tree_mb": 1.0, "repository_mb": 2.0,
                 "budget_bytes": 100_000_000, "gated_on": "repository"},
        "quota": {"ok": other_ok}}})


def _run_batch(tmp_path, **env):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    uv = bindir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(0o755)
    import os
    e = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", **env)
    chk = tmp_path / "chk"
    r = subprocess.run(["bash", str(SCRIPTS / "run_bootstrap_batch.sh"), "2025-09", "primary", "0",
                        "1", "--check-dir", str(chk)], capture_output=True, text=True, env=e)
    return r, chk


def test_batch_ok_and_bootstrap_rc_propagates(tmp_path):
    r, _ = _run_batch(tmp_path, FAKE_CHECK_JSON=_check_json())
    assert r.returncode == 0 and "status ok" in r.stdout
    r, _ = _run_batch(tmp_path, FAKE_CHECK_JSON=_check_json(), FAKE_BOOT_RC="1")
    assert r.returncode == 1
    # an argparse-style exit 2 from the bootstrap must not read as the size gate's code
    r, _ = _run_batch(tmp_path, FAKE_CHECK_JSON=_check_json(), FAKE_BOOT_RC="2")
    assert r.returncode == 1 and "bootstrap run exit code 2" in r.stdout


def test_batch_size_gate_failure(tmp_path):
    r, _ = _run_batch(tmp_path, FAKE_CHECK_JSON=_check_json(size_ok=False), FAKE_CHECK_RC="1")
    assert r.returncode == 2 and "SIZE GATE FAILED" in r.stderr


def test_batch_other_check_failure(tmp_path):
    r, _ = _run_batch(tmp_path, FAKE_CHECK_JSON=_check_json(other_ok=False), FAKE_CHECK_RC="1")
    assert r.returncode == 3 and "failed checks: quota" in r.stderr


def test_batch_check_month_crash_and_stale_json(tmp_path):
    r, _ = _run_batch(tmp_path, FAKE_CHECK="crash")
    assert r.returncode == 3 and "no JSON" in r.stderr
    # a stale passing JSON must not mask a check_month that wrote nothing
    (tmp_path / "chk").mkdir(exist_ok=True)
    (tmp_path / "chk" / "phase3-check-2025-09.json").write_text(_check_json())
    r, _ = _run_batch(tmp_path, FAKE_CHECK="stale")
    assert r.returncode == 3 and "no JSON" in r.stderr

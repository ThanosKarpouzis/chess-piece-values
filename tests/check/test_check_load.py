"""Loaders on a synthetic repository tree, reference-mix refusals, import isolation."""

import ast
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue_check import load
from piecevalue_check.choices import SHARED_CHOICES

PKG = Path(load.__file__).resolve().parent

GOOD_MIX = {
    "allow_dirty": False, "allow_incomplete": False, "force": False,
    "code_commit": {"commit": "abc", "dirty": False}, "month": "2025-09", "role": "main",
    "quota": 10, "games_per_band": {str(b): 10 for b in range(8)},
    "wR": 0.3, "wM": 0.25, "wL": 0.2, "sha256": {},
}


def _write_mix(tmp_path, d):
    p = tmp_path / "manifests" / "2025-09-reference-mix.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return p


def test_reference_mix_accepts_good(tmp_path):
    _write_mix(tmp_path, GOOD_MIX)
    m = load.load_reference_mix(root=tmp_path)
    assert (m["wR"], m["wM"], m["wL"]) == (0.3, 0.25, 0.2)
    assert len(m["sha256"]) == 64


@pytest.mark.parametrize("change", [
    {"month": "2024-09"},
    {"role": "holdout"},
    {"allow_dirty": True},
    {"code_commit": {"commit": "abc", "dirty": True}},
    {"code_commit": {"commit": "abc"}},
    {"allow_incomplete": True},
    {"games_per_band": {**{str(b): 10 for b in range(7)}, "7": 9}},
    {"games_per_band": {str(b): 10 for b in range(7)}},
    {"wR": 1.5},
    {"wM": 0.7, "wL": 0.5},
    {"wL": None},
    {"quota": None},
    {"games_per_band": None},
])
def test_reference_mix_refusals(tmp_path, change):
    d = copy.deepcopy(GOOD_MIX)
    d.update(change)
    d = {k: v for k, v in d.items() if v is not None}
    _write_mix(tmp_path, d)
    with pytest.raises(load.RefusalError):
        load.load_reference_mix(root=tmp_path)


def test_reference_mix_missing_and_dropped_keys(tmp_path):
    with pytest.raises(load.RefusalError):
        load.load_reference_mix(root=tmp_path)
    for key in ("allow_dirty", "allow_incomplete", "role"):
        d = {k: v for k, v in GOOD_MIX.items() if k != key}
        _write_mix(tmp_path, d)
        with pytest.raises(load.RefusalError):
            load.load_reference_mix(root=tmp_path)


def _tree(tmp_path, month="2025-09"):
    for kind in ("games", "positions"):
        (tmp_path / "data" / kind / month).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for prefix, shard in (("", 3), ("", 7), ("s5-", 3)):
        base = shard * 10_000_000 + (5000 if prefix else 0)
        games = pa.table({
            "game": pa.array(base + np.arange(4), pa.int64()),
            "band": pa.array([7, 7, 0, 1], pa.int8()),
            "cls": pa.array([0, 1, 0, 1], pa.int8()),
            "rating_diff": pa.array([10, -20, 30, 0], pa.int32()),
            "result": pa.array([1.0, 0.5, 0.0, 1.0], pa.float32()),
            "n_plies": pa.array([60, 70, 80, 90], pa.int16()),
            "white_player": pa.array([-(2**62) - 3, 2**62 + 1, None, None], pa.int64()),
            "black_player": pa.array([5, 6, None, None], pa.int64()),
        })
        pos = pa.table({
            "game": pa.array(base + np.array([0, 0, 1, 3]), pa.int64()),
            "ply": pa.array([20, 40, 30, 50], pa.int16()),
            "dP": pa.array(rng.integers(-1, 2, 4), pa.int8()),
            "phase": pa.array([0, 1, 2, 1], pa.int8()),
            "clock": pa.array([0.0, None, 0.5, -0.25], pa.float32()),
        })
        pq.write_table(games, tmp_path / "data" / "games" / month / f"{prefix}shard-{shard:05d}.parquet")
        pq.write_table(pos, tmp_path / "data" / "positions" / month / f"{prefix}shard-{shard:05d}.parquet")
    return tmp_path


def test_rows_join_and_s5(tmp_path):
    root = _tree(tmp_path)
    rows = load.load_rows("2025-09", root=root)
    assert len(rows) == 8 and set(rows["sample"]) == {"main"}
    assert rows["band"].notna().all()
    # Exact int64 player indices survive the nulls
    assert rows["white_player"].dtype == pd.Int64Dtype()
    assert (rows["white_player"] == -(2**62) - 3).sum() == 4
    both = load.load_rows("2025-09", root=root, include_s5=True)
    assert len(both) == 12 and (both["sample"] == "s5").sum() == 4
    only = load.load_rows("2025-09", root=root, s5_only=True)
    assert set(only["sample"]) == {"s5"}
    assert len(load.load_rows("2025-09", root=root, bands=[7])) == 6
    assert len(load.load_games("2025-09", root=root)) == 8
    assert len(load.load_positions("2025-09", root=root, include_s5=True)) == 12


def test_rows_refuse_orphan_positions(tmp_path):
    root = _tree(tmp_path)
    p = root / "data" / "positions" / "2025-09" / "shard-00007.parquet"
    t = pq.read_table(p)
    t = t.set_column(0, "game", pa.array([1, 2, 3, 4], pa.int64()))
    pq.write_table(t, p)
    with pytest.raises(load.RefusalError):
        load.load_rows("2025-09", root=root)


def _repl(path, reps):
    pq.write_table(pa.table({"replicate": pa.array(reps, pa.int32()),
                             "dP": pa.array(np.zeros(len(reps)), pa.float32()),
                             "converged": pa.array([True] * len(reps))}), path)


def test_replicates_concat_sorted(tmp_path):
    d = tmp_path / "data" / "replicates" / "2025-09" / "S2"
    d.mkdir(parents=True)
    _repl(d / "band2-r0200-0399.parquet", list(range(399, 199, -1)))
    _repl(d / "band2-r0000-0199.parquet", list(range(200)))
    _repl(d / "band3-r0000-0199.parquet", list(range(200)))
    (d / "point-band2.json").write_text(json.dumps({"names": ["dP"]}))
    (d / "seeds.json").write_text(json.dumps({"fit_id": "S2"}))
    r = load.load_replicates("2025-09", "S2", 2, root=tmp_path)
    assert r["replicate"].tolist() == list(range(400))
    assert load.coefficient_columns(r) == ["dP"]
    assert load.load_point("2025-09", "S2", 2, root=tmp_path) == {"names": ["dP"]}
    assert load.load_seeds("2025-09", "S2", root=tmp_path)["fit_id"] == "S2"
    _repl(d / "band3-r0200-0399.parquet", [5])
    with pytest.raises(load.RefusalError):
        load.load_replicates("2025-09", "S2", 3, root=tmp_path)


def test_replicates_gap_missing_batch_expected_n(tmp_path):
    d = tmp_path / "data" / "replicates" / "2025-09" / "S3"
    d.mkdir(parents=True)
    _repl(d / "band0-r0000-0199.parquet", list(range(200)))
    _repl(d / "band0-r0400-0599.parquet", list(range(400, 600)))   # batch 200-399 missing
    with pytest.raises(load.RefusalError):
        load.load_replicates("2025-09", "S3", 0, root=tmp_path)
    _repl(d / "band1-r0000-0199.parquet", [r for r in range(200) if r != 17])  # gap
    with pytest.raises(load.RefusalError):
        load.load_replicates("2025-09", "S3", 1, root=tmp_path)
    _repl(d / "band2-r0000-0199.parquet", list(range(200)))
    r = load.load_replicates("2025-09", "S3", 2, root=tmp_path, expected_n=200)
    assert r.attrs["n_replicates"] == 200 == len(r)
    with pytest.raises(load.RefusalError):                          # final batch missing
        load.load_replicates("2025-09", "S3", 2, root=tmp_path, expected_n=400)


def _verify_tree(tmp_path):
    root = _tree(tmp_path)
    (root / "manifests").mkdir(exist_ok=True)
    for m in ("2025-09.jsonl", "2025-09-plan.json"):
        (root / "manifests" / m).write_text("{}\n")
    rec = {kind: {p.name: load.sha256_file(p)
                  for p in load.shard_files(kind, "2025-09", root).values()}
           for kind in ("games", "positions")}
    _write_mix(root, {**GOOD_MIX, "sha256": rec})
    for kind in ("games", "positions"):
        (root / "data" / kind / "2024-09").mkdir(parents=True)
    rd = root / "data" / "replicates" / "2025-09" / "primary"
    rd.mkdir(parents=True)
    _repl(rd / "band0-r0000-0199.parquet", list(range(200)))
    (rd / "seeds.json").write_text("{}")
    inputs = {"manifests": {m: load.sha256_file(root / "manifests" / m)
                            for m in ("2025-09.jsonl", "2025-09-plan.json",
                                      "2025-09-reference-mix.json")},
              "replicates": {"files": 2, "sha256": "0" * 64}}
    return root, inputs


def test_verify_inputs(tmp_path):
    root, inputs = _verify_tree(tmp_path)
    out = load.verify_inputs(inputs, root=root)
    assert set(out["manifests"]) == set(inputs["manifests"])
    assert len(out["replicates"]) == 2
    assert out["replicates_aggregate_sha256_reported"] == "0" * 64
    assert len(out["rows"]["2025-09"]) == 6 and out["rows"]["2024-09"] == {}
    # Manifest hash mismatch
    bad = copy.deepcopy(inputs)
    bad["manifests"]["2025-09.jsonl"] = "f" * 64
    with pytest.raises(load.RefusalError):
        load.verify_inputs(bad, root=root)
    # Replicate file count mismatch
    bad = copy.deepcopy(inputs)
    bad["replicates"]["files"] = 3
    with pytest.raises(load.RefusalError):
        load.verify_inputs(bad, root=root)


def test_verify_inputs_row_files(tmp_path):
    root, inputs = _verify_tree(tmp_path)
    # A committed main file not recorded in the reference mix
    src = root / "data" / "games" / "2025-09" / "shard-00007.parquet"
    (root / "data" / "games" / "2025-09" / "shard-00009.parquet").write_bytes(src.read_bytes())
    with pytest.raises(load.RefusalError):
        load.verify_inputs(inputs, root=root)
    (root / "data" / "games" / "2025-09" / "shard-00009.parquet").unlink()
    # A recorded file whose bytes changed
    p = root / "data" / "positions" / "2025-09" / "shard-00003.parquet"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(load.RefusalError):
        load.verify_inputs(inputs, root=root)


def test_recompute_reference_mix():
    rows = pd.DataFrame({"cls": [1, 0, 0, 1], "phase": [0, 1, 2, 1],
                         "sample": ["main"] * 4})
    m = load.recompute_reference_mix(rows)
    assert (m["wR"], m["wM"], m["wL"], m["n_positions"]) == (0.5, 0.5, 0.25, 4)
    rows.loc[0, "sample"] = "s5"
    with pytest.raises(load.RefusalError):
        load.recompute_reference_mix(rows)


def test_sha256(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert load.sha256_file(p) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_shared_choices_shape():
    ids = [c["id"] for c in SHARED_CHOICES]
    assert len(ids) == len(set(ids))
    for c in SHARED_CHOICES:
        assert set(c) == {"id", "choice", "source"} and all(c.values())
    for need in ("percentile_method", "bootstrap_p_denominator", "missing_clock", "n_count",
                 "cluster_robust", "dispersion", "sparse_rule", "irls_start"):
        assert need in ids
    assert any(c["source"].startswith("storage encoding, read from") for c in SHARED_CHOICES)


def test_no_import_of_piecevalue():
    files = sorted(PKG.rglob("*.py"))
    assert files
    for f in files:
        tree = ast.parse(f.read_text(), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] if node.level == 0 else []
            elif isinstance(node, ast.Call) and (
                    getattr(node.func, "id", None) in ("__import__", "import_module")
                    or getattr(node.func, "attr", None) == "import_module"):
                mods = [a.value for a in node.args if isinstance(a, ast.Constant)]
            else:
                continue
            for m in mods:
                assert m != "piecevalue" and not m.startswith("piecevalue."), (f, m)

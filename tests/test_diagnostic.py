import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import stats

from piecevalue import diagnostic as D
from piecevalue import model as M

ROOT = Path(__file__).resolve().parents[1]
MIX = {"wR": 0.5, "wM": 0.25, "wL": 0.125}


# --------------------------------------------------------------------------- grouping


def test_grouping_closes_at_threshold_and_merges_short_tail():
    sizes = [(5, 3000), (9, 2000), (1, 4999), (7, 1), (2, 5000), (4, 100)]
    # 3000+2000 closes; 4999+1 closes; 5000 closes; tail 100 merges into the last group
    assert D.group_shards(sizes) == [[5, 9], [1, 7], [2, 4]]


def test_grouping_zero_game_shards_and_edge_cases():
    sizes = [(3, 0), (8, 6000), (4, 0), (6, 2500), (2, 0), (1, 2500), (0, 10)]
    assert D.group_shards(sizes) == [[8], [6, 1, 0]]
    assert D.group_shards([(1, 10), (2, 20)]) == [[1, 2]]  # single short group is kept
    assert D.group_shards([(1, 0)]) == [] and D.group_shards([]) == []
    assert D.group_shards([(1, 4), (2, 4)], min_games=8) == [[1, 2]]


# --------------------------------------------------------------------------- statistics


def test_slope_and_se_hand_computed():
    names = M.PRIMARY_COLUMNS
    params = np.zeros(len(names))
    cov = np.zeros((len(names), len(names)))
    ix = [names.index(t) for t in D.SLOPE_TERMS]
    params[ix] = [0.5, 0.2, -0.4, 0.8]
    c4 = np.array([[4, 1, 0, 0], [1, 9, 2, 0], [0, 2, 16, 3], [0, 0, 3, 25]], float) * 1e-4
    cov[np.ix_(ix, ix)] = c4
    cov[0, 0] = 99.0  # unrelated terms must not matter
    b, se = D.slope_and_se(params, cov, names, MIX)
    w = np.array([1, 0.5, 0.25, 0.125])
    assert b == pytest.approx(0.5 + 0.1 - 0.1 + 0.1)
    assert se == pytest.approx(math.sqrt(w @ c4 @ w))
    # hand expansion of the quadratic form
    var = (4 + 0.25 * 9 + 0.0625 * 16 + 0.015625 * 25
           + 2 * (0.5 * 1 + 0.5 * 0.25 * 2 + 0.25 * 0.125 * 3)) * 1e-4
    assert se == pytest.approx(math.sqrt(var))
    assert b == pytest.approx(M.reference_slopes(params, names, MIX)["B_P"])


def test_cochran_hand_computed():
    b, se = [1.0, 2.0, 4.0], [1.0, 1.0, 2.0]
    r = D.cochran(b, se)
    # weights 1, 1, 0.25; pooled = (1+2+1)/2.25 = 16/9
    pooled = 16 / 9
    q = (1 - pooled) ** 2 + (2 - pooled) ** 2 + 0.25 * (4 - pooled) ** 2
    assert r["pooled_B_P"] == pytest.approx(pooled)
    assert r["Q"] == pytest.approx(q) and r["df"] == 2
    assert r["p"] == pytest.approx(math.exp(-q / 2))  # chi-square(2) upper tail
    assert r["I2"] == pytest.approx((q - 2) / q if q > 2 else 0.0)
    assert r["flag"] == (r["p"] < 0.01)
    # strongly heterogeneous: flagged, I2 = (Q-df)/Q
    r = D.cochran([0.0, 10.0], [1.0, 1.0])
    assert r["Q"] == pytest.approx(50.0) and r["df"] == 1
    assert r["p"] == pytest.approx(stats.chi2.sf(50.0, 1)) and r["flag"] is True
    assert r["I2"] == pytest.approx(0.98)
    # Q below df: I2 floored at 0; identical estimates: Q = 0
    r = D.cochran([1.0, 1.1, 0.9], [1.0, 1.0, 1.0])
    assert r["I2"] == 0.0 and r["flag"] is False
    assert D.cochran([1.0, 1.0], [1.0, 2.0])["Q"] == 0.0
    assert D.cochran([1.0, 1.0], [1.0, 2.0])["I2"] == 0.0


def test_cochran_fewer_than_two_groups():
    r = D.cochran([1.5], [0.5])
    assert r["Q"] is None and r["p"] is None and r["I2"] is None and r["df"] == 0
    assert r["flag"] is False and r["pooled_B_P"] == 1.5
    assert D.cochran([], [])["groups_used"] == 0


def grp(shards, b, se, status="ok"):
    return {"shards": shards, "B_P": b, "se": se, "status": status}


def test_failed_group_excluded_from_q():
    groups = [grp([1], 1.0, 1.0), grp([2], 2.0, 1.0), grp([3], None, None, "failed")]
    used = [g for g in groups if g["status"] == "ok"]
    r = D.cochran([g["B_P"] for g in used], [g["se"] for g in used])
    assert r["groups_used"] == 2 and r["df"] == 1
    assert r["Q"] == pytest.approx(0.5)


def test_holdout_split_first_16_and_straddle():
    perm = list(range(100, 140))  # shard 100+i has permutation rank i
    groups = [
        grp([100, 101], 1.0, 1.0),          # early
        grp([114, 115, 116, 117], 3.0, 1.0),  # first shard rank 14: straddles 16, goes early
        grp([116, 117], 9.0, 1.0),          # first shard rank 16: later
        grp([130], 5.0, 1.0),               # later
        grp([103], 0.0, 1.0, "failed"),     # in neither set
    ]
    r = D.holdout_split(groups, perm)
    assert r["early"]["groups"] == 2 and r["early"]["B_P"] == pytest.approx(2.0)
    assert r["early"]["se"] == pytest.approx(math.sqrt(0.5))
    assert r["later"]["groups"] == 2 and r["later"]["B_P"] == pytest.approx(7.0)
    assert r["difference"] == pytest.approx(-5.0)
    assert r["se"] == pytest.approx(1.0)  # sqrt(0.5 + 0.5)
    assert r["z"] == pytest.approx(-5.0)
    none_late = D.holdout_split([grp([100], 1.0, 1.0)], perm)
    assert none_late["later"] is None and none_late["z"] is None
    assert none_late["reason"].startswith("no later groups: band filled within the first 16")
    no_early = D.holdout_split([grp([130], 1.0, 1.0)], perm)
    assert no_early["early"] is None and no_early["reason"].startswith("no early groups")
    assert r["reason"] is None


# --------------------------------------------------------------------------- end to end

S = M.GAME_INDEX_STRIDE
GAME_SCHEMA = pa.schema([
    ("game", pa.int64()), ("band", pa.int8()), ("cls", pa.int8()),
    ("rating_diff", pa.int32()), ("result", pa.float32()), ("n_plies", pa.int16()),
    ("white_player", pa.int64()), ("black_player", pa.int64()),
])
POS_SCHEMA = pa.schema([
    ("game", pa.int64()), ("ply", pa.int16()), ("plies_to_end", pa.int16()),
    ("dP", pa.int8()), ("dN", pa.int8()), ("dB", pa.int8()), ("dR", pa.int8()),
    ("dQ", pa.int8()), ("BP", pa.int8()), ("phase", pa.int8()), ("stm", pa.int8()),
    ("clock", pa.float32()), ("promoted", pa.bool_()), ("anchor", pa.bool_()),
])


def write_synth_shard(root, month, shard, n_games, rng, band=0, per_game=3):
    g_rows, p_rows = [], []
    for i in range(n_games):
        game = shard * S + i
        cls = int(rng.integers(0, 2))
        rd = int(rng.integers(-100, 100))
        dp = rng.integers(-3, 4, per_game)
        p_win = 1 / (1 + np.exp(-(0.5 * dp.mean() + 0.003 * rd)))
        res = float(rng.random() < p_win)
        g_rows.append((game, band, cls, rd, res, 40, 1000 + i, 2000 + i))
        for k in range(per_game):
            p_rows.append((game, 10 + 6 * k, 30, int(dp[k]), int(rng.integers(-1, 2)),
                           int(rng.integers(-1, 2)), int(rng.integers(-1, 2)),
                           int(rng.integers(-1, 2)), int(rng.integers(-1, 2)),
                           int(rng.integers(0, 3)), k % 2,
                           float(np.round(rng.uniform(-2, 2) / 0.025) * 0.025), False, False))
    for kind, rows, schema in (("games", g_rows, GAME_SCHEMA), ("positions", p_rows, POS_SCHEMA)):
        d = root / "data" / kind / month
        d.mkdir(parents=True, exist_ok=True)
        cols = {f.name: [r[i] for r in rows] for i, f in enumerate(schema)}
        pq.write_table(pa.table(cols, schema=schema), d / f"shard-{shard:05d}.parquet")


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "manifests").mkdir()
    src = (ROOT / "manifests" / "2025-09-reference-mix.json").read_text()
    (tmp_path / "manifests" / "2025-09-reference-mix.json").write_text(src)
    return tmp_path


def write_manifest(root, month, permutation, extracted):
    (root / "manifests" / f"{month}-plan.json").write_text(
        json.dumps({"month": month, "permutation": permutation}))
    lines = [json.dumps({"month": month, "shard": s, "utc_first": f"{month}-{10 + i:02d}T01:00:00+00:00",
                         "utc_last": f"{month}-{10 + i:02d}T02:00:00+00:00"})
             for i, s in enumerate(extracted)]
    (root / "manifests" / f"{month}.jsonl").write_text("\n".join(lines) + "\n")


def test_end_to_end_synthetic_tree(tree, monkeypatch, tmp_path):
    monkeypatch.setattr(D, "GROUP_MIN_GAMES", 400)
    rng = np.random.default_rng(5)
    perm = [4, 2, 6, 0, 3, 1, 5]
    extracted = [4, 2, 6, 3]  # shard 3 gets no band-0 game; 6 is short
    sizes = {4: 300, 2: 150, 6: 120, 3: 0}
    for s, n in sizes.items():
        write_synth_shard(tree, "2025-09", s, n, rng)
    write_manifest(tree, "2025-09", perm, extracted)
    res = D.diagnose("2025-09", tree, bands=[0], allow_dirty=True)
    b = res["bands"][0]
    # order 4 (300) + 2 (150) = 450 closes; 6 (120) is short and merges into it
    assert [g["shards"] for g in b["groups"]] == [[4, 2, 6]]
    g = b["groups"][0]
    assert g["status"] == "ok" and g["games"] == 570 and g["games_in_files"] == 570
    assert g["date_first"] == "2025-09-10T01:00:00+00:00"
    assert g["date_last"] == "2025-09-12T02:00:00+00:00"
    assert g["B_P"] is not None and g["se"] > 0
    assert b["Q"] is None and b["groups_used"] == 1 and "holdout_split" not in b
    assert res["reference_mix"]["sha256"] == M.load_reference_mix(tree)["sha256"]
    assert res["flagged_bands"] == []
    json.dumps(res)


def test_end_to_end_two_groups_cli_and_holdout(tree, monkeypatch, tmp_path):
    monkeypatch.setattr(D, "GROUP_MIN_GAMES", 200)
    rng = np.random.default_rng(6)
    perm = list(range(40))
    for s in (0, 1, 2, 30):
        write_synth_shard(tree, "2024-09", s, 260, rng)
    write_manifest(tree, "2024-09", perm, [0, 1, 2, 30])
    out = tmp_path / "out" / "d.json"
    assert D.main(["run", "--month", "2024-09", "--root", str(tree), "--out", str(out),
                   "--band", "0", "--allow-dirty"]) == 0
    res = json.loads(out.read_text())
    b = res["bands"][0]
    assert [g["shards"] for g in b["groups"]] == [[0], [1], [2], [30]]
    assert b["groups_used"] == 4 and b["df"] == 3 and 0 <= b["p"] <= 1
    h = b["holdout_split"]
    assert h["early"]["groups"] == 3 and h["later"]["groups"] == 1
    assert h["difference"] == pytest.approx(h["early"]["B_P"] - h["later"]["B_P"])
    assert h["z"] == pytest.approx(h["difference"] / h["se"])
    assert set(res["library_versions"]) >= {"scipy", "statsmodels", "numpy"}
    assert not (tree / "reports").exists()


def test_failed_fit_group_reported(tree):
    rng = np.random.default_rng(7)
    write_synth_shard(tree, "2025-09", 1, 3, rng)  # 9 rows, 31 columns: rank deficient
    mix = M.load_reference_mix(tree)
    e = D.fit_group(tree, "2025-09", 0, [1], mix)
    assert e["status"] == "failed" and e["B_P"] is None and e["error"]


def test_nan_in_unrelated_covariance_entries_does_not_leak():
    names = M.PRIMARY_COLUMNS
    params = np.full(len(names), np.nan)
    cov = np.full((len(names), len(names)), np.nan)
    ix = [names.index(t) for t in D.SLOPE_TERMS]
    params[ix] = [1.0, 0.0, 0.0, 0.0]
    cov[np.ix_(ix, ix)] = np.eye(4) * 4
    b, se = D.slope_and_se(params, cov, names, MIX)
    assert b == 1.0 and se == pytest.approx(2.0 * math.sqrt(1 + 0.25 + 0.0625 + 0.015625))
    cov[ix[1], ix[1]] = np.nan  # NaN inside the four-term block does propagate
    assert math.isnan(D.slope_and_se(params, cov, names, MIX)[1])


def test_dirty_tree_refused_unless_allowed(tree, monkeypatch, tmp_path):
    rng = np.random.default_rng(8)
    write_synth_shard(tree, "2025-09", 1, 300, rng)
    write_manifest(tree, "2025-09", [1], [1])
    for state in (True, None):
        monkeypatch.setattr(D, "code_commit", lambda s=state: {"commit": "x", "dirty": s})
        with pytest.raises(D.DirtyTreeError):
            D.diagnose("2025-09", tree, bands=[0])
    out = tmp_path / "o.json"
    assert D.main(["run", "--month", "2025-09", "--root", str(tree), "--out", str(out),
                   "--band", "0"]) == 1 and not out.exists()
    assert D.main(["run", "--month", "2025-09", "--root", str(tree), "--out", str(out),
                   "--band", "0", "--allow-dirty"]) == 0
    assert json.loads(out.read_text())["allow_dirty"] is True
    monkeypatch.setattr(D, "code_commit", lambda: {"commit": "x", "dirty": False})
    res = D.diagnose("2025-09", tree, bands=[0])
    assert res["allow_dirty"] is False

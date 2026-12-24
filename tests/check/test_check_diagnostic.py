"""Shard grouping, heterogeneity statistics, holdout split and an end-to-end run on
synthetic files. No committed data is read."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from piecevalue_check.design import build_design
from piecevalue_check.diagnostic import (assemble_month, fit_group_rows, form_groups,
                                         heterogeneity, holdout_split, pool, run_diagnostic,
                                         summary)
from piecevalue_check.glm import fit_glm
from piecevalue_check.quantities import linear_map

from conftest import fractional_outcome, simulate_rows


# ---- grouping ---------------------------------------------------------------

def test_exact_close():
    assert form_groups([(5, 5000), (9, 5000)]) == [[5], [9]]


def test_group_closes_when_it_reaches_the_threshold():
    assert form_groups([(1, 2500), (2, 2500), (3, 9000)]) == [[1, 2], [3]]


def test_short_last_group_is_merged_into_the_previous():
    assert form_groups([(1, 6000), (2, 1000)]) == [[1, 2]]
    # [1, 2] closes at 6000; [3, 4] reaches 4000 < 5000, so it is merged back
    assert form_groups([(1, 3000), (2, 3000), (3, 2000), (4, 2000)]) == [[1, 2, 3, 4]]


def test_last_group_exactly_at_threshold_is_not_merged():
    assert form_groups([(1, 5000), (2, 4999), (3, 1)]) == [[1], [2, 3]]
    assert form_groups([(1, 5000), (2, 4999)]) == [[1, 2]]


def test_single_short_group_stays():
    assert form_groups([(1, 100)]) == [[1]]
    assert form_groups([(1, 100), (2, 200)]) == [[1, 2]]
    assert form_groups([]) == [] and form_groups([(1, 0), (2, 0)]) == []


def test_bands_with_different_yields_group_differently():
    shards = [7, 3, 9, 1]
    rich = form_groups([(s, 15625) for s in shards])
    poor = form_groups([(s, g) for s, g in zip(shards, (2000, 2000, 2000, 9000))])
    sparse = form_groups([(s, g) for s, g in zip(shards, (0, 0, 6000, 100))])
    assert rich == [[7], [3], [9], [1]]
    assert poor == [[7, 3, 9], [1]]
    assert sparse == [[9, 1]]


def test_zero_game_shards_are_not_in_any_group():
    assert form_groups([(1, 0), (2, 5000), (3, 0), (4, 5000)]) == [[2], [4]]      # interior
    assert form_groups([(1, 5000), (2, 5000), (3, 0), (4, 0)]) == [[1], [2]]      # trailing
    assert form_groups([(1, 3000), (2, 0), (3, 3000), (4, 0)]) == [[1, 3]]


def test_holdout_all_games_in_first_16_shards_has_no_later_group():
    perm = list(range(100, 140))
    pos = {s: i for i, s in enumerate(perm)}
    sg = [(s, 15625 if i < 16 else 0) for i, s in enumerate(perm)]
    groups = form_groups(sg)
    assert len(groups) == 16 and groups[-1] == [perm[15]]
    recs = [_g(g, 1.0 + 0.1 * k, 0.5) for k, g in enumerate(groups)]
    r = holdout_split(recs, pos)
    assert r["early"]["groups"] == 16 and r["later"] is None and r["z"] is None


# ---- statistics ---------------------------------------------------------------

def test_pool_and_q_by_hand_equal_errors():
    assert pool(np.array([1.0, 2, 3]), np.array([1.0, 1, 1])) == pytest.approx((2.0, 3 ** -0.5))
    h = heterogeneity([1.0, 2, 3], [1.0, 1, 1])
    assert h["Q"] == pytest.approx(2.0) and h["df"] == 2
    assert h["p"] == pytest.approx(math.exp(-1))          # chi2 sf(2, 2) = exp(-Q/2)
    assert h["I2"] == 0.0 and h["flag"] is False
    assert h["pooled_B_P"] == pytest.approx(2.0)
    assert h["pooled_se"] == pytest.approx(3 ** -0.5)


def test_q_by_hand_two_groups():
    h = heterogeneity([0.0, 2.0], [1.0, 1.0])           # B-bar 1, Q 2, df 1
    assert h["Q"] == pytest.approx(2.0) and h["df"] == 1
    assert h["p"] == pytest.approx(math.erfc(1.0))      # chi2 sf(2, 1) = erfc(sqrt(Q/2))
    assert h["I2"] == pytest.approx(0.5)


def test_q_by_hand_unequal_errors():
    h = heterogeneity([0.0, 3.0], [1.0, 2.0])
    # w = (1, 0.25); B-bar = 0.75 / 1.25 = 0.6; Q = 0.36 + 2.4**2 / 4 = 1.8
    assert h["pooled_B_P"] == pytest.approx(0.6)
    assert h["Q"] == pytest.approx(1.8)
    assert h["pooled_se"] == pytest.approx(1.25 ** -0.5)
    assert h["p"] == pytest.approx(stats.chi2.sf(1.8, 1))
    assert h["I2"] == pytest.approx((1.8 - 1) / 1.8)


def test_flag_threshold_and_zero_q():
    big = heterogeneity([0.0, 10.0, 0.0, 10.0], [1.0] * 4)
    assert big["p"] < 0.01 and big["flag"] is True
    same = heterogeneity([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])
    assert same["Q"] == 0.0 and same["I2"] == 0.0 and same["p"] == pytest.approx(1.0)
    assert same["flag"] is False


def test_i2_floor_at_zero():
    h = heterogeneity([0.0, 0.1, 0.2, 0.3], [1.0] * 4)   # Q far below df
    assert h["I2"] == 0.0


def test_one_and_no_group():
    one = heterogeneity([1.5], [0.2])
    assert one["df"] == 0 and one["Q"] == 0.0 and one["p"] == 1.0 and one["flag"] is False
    assert one["pooled_B_P"] == 1.5 and one["pooled_se"] == pytest.approx(0.2)
    none = heterogeneity([], [])
    assert none["Q"] is None and none["p"] is None and none["groups_used"] == 0


# ---- assembling, failed groups, holdout ----------------------------------------------

def _g(shards, b, se, status="ok"):
    return {"shards": shards, "B_P": b, "se": se, "status": status}


def test_failed_group_is_left_out_of_q():
    plan = {"groups": {b: ([[1], [2], [3]] if b == 0 else []) for b in range(8)},
            "lines": {s: {"games_per_band": {"0": 10}, "utc_first": f"2025-09-0{s}T00:00:00",
                          "utc_last": f"2025-09-0{s}T23:00:00"} for s in (1, 2, 3)},
            "perm_position": {1: 0, 2: 1, 3: 2}}
    base = {"games_in_files": 10, "positions": 20, "converged": True, "error": None}
    fits = {(0, 0): {**base, "B_P": 1.0, "se": 1.0, "status": "ok"},
            (0, 1): {**base, "B_P": 100.0, "se": 0.1, "status": "failed", "converged": False,
                     "error": "not converged"},
            (0, 2): {**base, "B_P": 3.0, "se": 1.0, "status": "ok"}}
    out = assemble_month("2025-09", plan, fits)
    b0 = out["bands"][0]
    assert b0["groups_used"] == 2 and b0["groups_failed"] == 1 and b0["df"] == 1
    assert b0["Q"] == pytest.approx(2.0) and b0["pooled_B_P"] == pytest.approx(2.0)
    assert b0["groups"][1]["status"] == "failed"
    assert b0["groups"][0]["date_first"] == "2025-09-01T00:00:00"
    assert b0["groups"][2]["date_last"] == "2025-09-03T23:00:00"
    assert out["bands"][1]["Q"] is None and out["bands"][1]["groups"] == []
    assert out["flagged_bands"] == [] and out["p_flag"] == 0.01
    assert "holdout_split" not in b0                      # main month has none


def test_holdout_split_z_by_hand():
    pos = {s: i for i, s in enumerate(range(100, 120))}   # shard 100 + i at position i
    groups = [_g([100], 1.0, 1.0), _g([101, 102], 3.0, 1.0),     # early: mean 2, se 1/sqrt 2
              _g([116], 0.5, 0.5), _g([117], 99.0, 1.0, "failed")]
    r = holdout_split(groups, pos)
    assert r["early"]["groups"] == 2 and r["later"]["groups"] == 1
    assert r["early"]["B_P"] == pytest.approx(2.0)
    assert r["early"]["se"] == pytest.approx(0.5 ** 0.5)
    assert r["later"]["B_P"] == pytest.approx(0.5) and r["later"]["se"] == pytest.approx(0.5)
    assert r["difference"] == pytest.approx(1.5)
    assert r["se"] == pytest.approx(math.sqrt(0.5 + 0.25))
    assert r["z"] == pytest.approx(1.5 / math.sqrt(0.75))
    assert r["first_shards"] == 16


def test_holdout_split_straddling_group():
    pos = {s: i for i, s in enumerate(range(100, 120))}
    groups = [_g([100, 101], 1.0, 1.0), _g([114, 115, 116], 5.0, 1.0), _g([117], 3.0, 1.0)]
    later = holdout_split(groups, pos)                      # straddling -> later (default)
    assert later["early"]["groups"] == 1 and later["later"]["groups"] == 2
    assert later["later"]["B_P"] == pytest.approx(4.0)
    early = holdout_split(groups, pos, straddle="early")
    assert early["early"]["groups"] == 2 and early["later"]["groups"] == 1
    assert early["early"]["B_P"] == pytest.approx(3.0)
    assert early["z"] == pytest.approx((3.0 - 3.0) / math.sqrt(1 / 2 + 1))
    assert "straddling" in later["rule"] and "later" in later["rule"]


def test_holdout_split_without_later_groups():
    pos = {s: s for s in range(20)}
    r = holdout_split([_g([0], 1.0, 1.0), _g([15], 2.0, 1.0)], pos)
    assert r["later"] is None and r["difference"] is None and r["se"] is None and r["z"] is None
    assert r["early"]["groups"] == 2


# ---- one group's fit -----------------------------------------------------------------

def _rows(n_games=700, seed=3):
    rows = simulate_rows(n_games, seed=seed, max_pos=3)
    rows["band"] = np.int8(2)
    d = build_design(rows)
    mu = 1 / (1 + np.exp(-(0.25 * d.frame()["dP"].to_numpy() + 0.1 * d.frame()["dN"].to_numpy())))
    rows["result"] = fractional_outcome(mu, np.random.default_rng(seed)).astype(np.float32)
    return rows


def test_fit_group_rows_matches_a_direct_fit():
    rows = _rows()
    w = (0.3, 0.25, 0.2)
    rec = fit_group_rows(rows, *w)
    d = build_design(rows)
    fit = fit_glm(d.X, d.y, d.names, groups=d.game, mode="tight")
    c = dict(zip(d.names, fit.params))
    b = c["dP"] + w[0] * c["dP_R"] + w[1] * c["dP_M"] + w[2] * c["dP_L"]
    i = {n: k for k, n in enumerate(d.names)}
    v = np.zeros(len(d.names))
    v[i["dP"]], v[i["dP_R"]], v[i["dP_M"]], v[i["dP_L"]] = 1, w[0], w[1], w[2]
    se = math.sqrt(v @ fit.cov_cluster @ v)
    assert rec["status"] == "ok" and rec["converged"] is True
    assert rec["B_P"] == pytest.approx(b, rel=1e-10) and rec["se"] == pytest.approx(se, rel=1e-10)
    assert rec["positions"] == len(rows)
    L = linear_map(d.names, *w)[0]
    assert float(L @ fit.params) == pytest.approx(b)


def test_fit_group_rows_failure_is_reported():
    rows = _rows(50)
    rows["dP"] = np.int8(0)                       # B_P column all zero: removed, NaN slope
    rec = fit_group_rows(rows, 0.3, 0.25, 0.2)
    assert rec["status"] == "failed" and rec["B_P"] is None


# ---- end to end on synthetic files ----------------------------------------------------

def _write_root(tmp_path, month="2024-09", shards=(40, 7, 23, 11), n_games=600, perm_n=50):
    root = tmp_path
    for kind in ("games", "positions"):
        (root / "data" / kind / month).mkdir(parents=True)
    (root / "manifests").mkdir()
    rng = np.random.default_rng(0)
    perm = list(shards) + [s for s in rng.permutation(perm_n).tolist() if s not in shards]
    (root / "manifests" / f"{month}-plan.json").write_text(json.dumps({"permutation": perm}))
    lines = []
    for k, s in enumerate(shards):
        rows = _rows(n_games, seed=20 + k)
        rows["game"] = rows["game"] + s * 10_000_000
        games = rows[["game", "band", "cls", "rating_diff", "result"]].drop_duplicates("game")
        pos = rows[["game", "dP", "dN", "dB", "dR", "dQ", "BP", "phase", "stm", "clock"]]
        games.to_parquet(root / "data" / "games" / month / f"shard-{s:05d}.parquet")
        pos.to_parquet(root / "data" / "positions" / month / f"shard-{s:05d}.parquet")
        lines.append({"shard": s, "utc_first": f"2024-09-{k + 1:02d}T00:00:00+00:00",
                      "utc_last": f"2024-09-{k + 1:02d}T23:00:00+00:00",
                      "games_per_band": {"2": len(games)}})
    (root / "manifests" / f"{month}.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n")
    mix = {"month": "2025-09", "role": "main", "allow_dirty": False,
           "code_commit": {"dirty": False}, "allow_incomplete": False, "quota": 10,
           "games_per_band": {str(b): 10 for b in range(8)},
           "wR": 0.3, "wM": 0.25, "wL": 0.2}
    (root / "manifests" / "2025-09-reference-mix.json").write_text(json.dumps(mix))
    return root


@pytest.mark.parametrize("processes", [1, 2])
def test_run_diagnostic_end_to_end(tmp_path, processes):
    root = _write_root(tmp_path)
    out = run_diagnostic(months=("2024-09",), root=root, processes=processes, min_games=1000)
    m = out["2024-09"]
    b2 = m["bands"][2]
    # 600 games per shard, close at >= 1000: groups [40, 7], [23, 11]
    assert [g["shards"] for g in b2["groups"]] == [[40, 7], [23, 11]]
    assert [g["games"] for g in b2["groups"]] == [1200, 1200]
    assert [g["games_in_files"] for g in b2["groups"]] == [1200, 1200]
    assert b2["groups"][0]["date_first"] == "2024-09-01T00:00:00+00:00"
    assert b2["groups"][1]["date_last"] == "2024-09-04T23:00:00+00:00"
    assert b2["groups_used"] == 2 and b2["groups_failed"] == 0 and b2["df"] == 1
    assert all(m["bands"][b]["groups"] == [] for b in range(8) if b != 2)
    # the 16-shard split: all four shards are within the first 16, so nothing is later
    assert b2["holdout_split"]["later"] is None and b2["holdout_split"]["early"]["groups"] == 2
    # Q from the recorded group values
    g = b2["groups"]
    bb, se = np.array([x["B_P"] for x in g]), np.array([x["se"] for x in g])
    assert b2["Q"] == pytest.approx(float(np.sum((bb - pool(bb, se)[0]) ** 2 / se ** 2)))
    assert summary(out)["2024-09"]["converged"] == 2

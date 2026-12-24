"""Point refits, spot refits, the distributional check and the draw-units
check, on synthetic data. Replicates to reproduce are generated here with a
separately written weight draw following the seeds.json documentation."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from test_check_fits import MONTH, manifest_for, synth

from piecevalue_check import fits as F
from piecevalue_check import refit as R
from piecevalue_check.glm import fit_glm
from piecevalue_check.ordered import CUT_NAMES, _terms, fit_ordered, outcome_codes

ENTROPY = 202612206404
MIX = {"wR": 0.3, "wM": 0.25, "wL": 0.2}


def seeds_doc(fit_id, unit="game"):
    f = F.FITS[fit_id]
    return {
        "seed_sequence": {"entropy": ENTROPY,
                          "spawn_key": "(month_int, fit_index, band, replicate)"},
        "month": MONTH, "month_int": 202509, "fit_id": fit_id, "fit_index": f.fit_index,
        "fit_ids": list(F.FIT_IDS), "resample_unit": unit,
        "draw": "counts = bincount(rng.integers(0, K, size=K), minlength=K): multinomial "
                "with K draws over K units, equal probabilities",
        "units": ("K = G games, in the order of PreparedFit.game_ids" if unit == "game"
                  else "K = N distinct players of white_player and black_player, sorted by id"),
        "game_weight": ("counts[game] * base_weight[game]" if unit == "game"
                        else "counts[white] * counts[black] * base_weight[game]"),
        "start_params": "point estimate params from point-band<b>.json (NaN entries set to 0)",
    }


def independent_counts(band, rep, K, fit_index, month_int=202509):
    """Weight draw written from the documentation alone, without refit.py."""
    seq = np.random.SeedSequence(entropy=ENTROPY, spawn_key=[month_int, fit_index, band, rep])
    gen = np.random.Generator(np.random.PCG64(seq))
    c = np.zeros(K, dtype=np.int64)
    np.add.at(c, gen.integers(K, size=K), 1)
    return c


@pytest.fixture(scope="module")
def bd():
    games, rows = synth(n_games=6000, seed=11)
    return R.BandData(month=MONTH, band=7, games=games[games.band == 7].reset_index(drop=True),
                      rows=rows[rows.band == 7].reset_index(drop=True),
                      manifest=manifest_for(games), s5_shards=[5, 9], reference_mix=MIX)


def make_replicate(bd, sel, fid, rep, unit="game"):
    """A stored replicate row (float32) made with the independent draw; S7 players
    are taken from the games table directly."""
    d = sel.design
    fi = F.FITS[fid].fit_index
    if unit == "game":
        order = np.sort(sel.game_ids)
        bw = dict(zip(sel.game_ids, sel.base_weight))
        c = independent_counts(sel.band, rep, len(order), fi)
        gw = {g: c[i] * bw[g] for i, g in enumerate(order)}
    else:
        g = bd.games[(bd.games["sample"] == "main") & (bd.games.band == sel.band)]
        wp = g.white_player.to_numpy(np.int64)
        bp = g.black_player.to_numpy(np.int64)
        players = sorted(set(wp.tolist()) | set(bp.tolist()))
        c = dict(zip(players, independent_counts(sel.band, rep, len(players), fi)))
        gw = {gid: float(c[a] * c[b]) for gid, a, b in zip(g.game, wp, bp)}
    rw = np.array([gw[x] for x in d.game], dtype=float)
    if sel.fit.model == "ordered":
        start = fit_ordered(d.X, d.y, d.names, mode="tight").params
        res = fit_ordered(d.X, d.y, d.names, weights=rw, mode="pipeline", start_params=start)
    else:
        start = fit_glm(d.X, d.y, d.names, mode="tight").params
        res = fit_glm(d.X, d.y, d.names, weights=rw, mode="pipeline", start_params=start)
    names = list(res.names)
    row = {n: np.float32(v) for n, v in zip(names, res.params)}
    row.update(replicate=rep, converged=bool(res.converged), error=None)
    point = {"names": names, "params": [float(x) for x in start]}
    return pd.Series(row), point


def test_unit_counts_match_independent_draw():
    s = seeds_doc("primary")
    for band, rep, K in ((0, 0, 1000), (3, 17, 25_000), (7, 999, 7)):
        a = R.unit_counts(s, band, rep, K)
        assert np.array_equal(a, independent_counts(band, rep, K, 0))
        assert a.sum() == K
    s2 = seeds_doc("S3")
    assert not np.array_equal(R.unit_counts(s2, 0, 0, 1000), R.unit_counts(s, 0, 0, 1000))


@pytest.mark.parametrize("fid", ["primary", "S5-with", "S2", "S1"])
def test_spot_refit_reproduces_synthetic_replicate(bd, fid):
    sel = R.selection(bd, fid)
    stored, point = make_replicate(bd, sel, fid, rep=5)
    seeds = seeds_doc(fid)
    assert all(R.check_seeds_doc(seeds, F.FITS[fid]).values())
    out = R.spot_refit(sel, seeds, point, 5, stored)
    assert out["match"] and out["coef_match"] and out["converged_match"], out
    assert out["max_ratio"] <= 1.0
    # another replicate number does not reproduce it
    bad = R.spot_refit(sel, seeds, point, 6, stored)
    assert not bad["coef_match"]
    # a planted coefficient error is caught
    s2 = stored.copy()
    s2[point["names"][1]] = np.float32(s2[point["names"][1]] + 1e-4)
    assert not R.spot_refit(sel, seeds, point, 5, s2)["match"]
    # a converged-flag mismatch is caught
    s3 = stored.copy()
    s3["converged"] = False
    r3 = R.spot_refit(sel, seeds, point, 5, s3)
    assert r3["coef_match"] and not r3["converged_match"] and not r3["match"]


def test_spot_refit_s7_product_weights(bd):
    sel = R.selection(bd, "S7")
    seeds = seeds_doc("S7", unit="player")
    assert all(R.check_seeds_doc(seeds, F.FITS["S7"]).values())
    stored, point = make_replicate(bd, sel, "S7", rep=3, unit="player")
    out = R.spot_refit(sel, seeds, point, 3, stored)
    assert out["match"], out
    assert out["n_units"] == len(sel.players)
    # resampling games instead of players does not reproduce it
    sel_g = R.selection(bd, "primary")
    assert not R.spot_refit(sel_g, seeds_doc("primary"), point, 3, stored)["coef_match"]


def test_seeds_doc_check_flags_changes():
    s = seeds_doc("primary")
    s["game_weight"] = "counts[game]"
    assert not R.check_seeds_doc(s, F.FITS["primary"])["game_weight"]
    s = seeds_doc("S2")
    assert not R.check_seeds_doc(s, F.FITS["S3"])["fit_index"]


def test_compare_coefs_tolerance_and_nan():
    stored = np.array([1.0, 0.0, -1000.0, np.nan])
    ok = R.compare_coefs(stored + np.array([1.9e-6, 9e-7, -1.9e-3, 0]), stored)
    assert ok["match"] and ok["n_mismatch"] == 0
    bad = R.compare_coefs(stored + np.array([2.1e-6, 0, 0, 0]), stored)
    assert not bad["match"] and bad["n_mismatch"] == 1 and bad["max_ratio"] > 1
    nan = R.compare_coefs(np.array([1.0, 0.0, -1000.0, 0.5]), stored)
    assert not nan["match"] and nan["max_ratio"] == np.inf


def test_select_replicates_covers_every_file():
    files = [("2025-09", "primary", b, lo, lo + 199, f"p{b}{lo}") for b in range(2)
             for lo in (0, 200, 400)] + [("2025-09", "S2", 0, 0, 199, "s")]
    a = R.select_replicates(files)
    assert len(a) == len(files)
    for (m, f, b, lo, hi, p), (m2, f2, b2, r, p2) in zip(files, a):
        assert (m, f, b, p) == (m2, f2, b2, p2) and lo <= r <= hi
    assert a == R.select_replicates(files)
    t = R.select_replicates(files, total=17)
    assert len(t) == 17 and {x[4] for x in t} == {f[5] for f in files}
    assert len(set(t)) == 17


def test_failed_mask():
    df = pd.DataFrame({"converged": [True, False, True, True],
                       "error": [None, None, "rank deficient", ""]})
    assert R.failed_mask(df).tolist() == [False, True, True, False]


def test_distributional_check_flags_planted_discrepancy():
    rng = np.random.default_rng(0)
    n = 600
    names = ["a", "b", "c"]
    point = {"month": MONTH, "fit": "primary", "band": 2, "names": names,
             "params": {"a": 1.0, "b": -0.5, "c": 0.2}, "se": {"a": 0.1, "b": 0.1, "c": 0.1},
             "se_kind": "cluster-robust (games)"}
    rep = pd.DataFrame({"a": rng.normal(1.0, 0.1, n), "b": rng.normal(-0.5, 0.2, n),
                        "c": rng.normal(0.25, 0.1, n), "converged": True, "error": None})
    rep.loc[:4, ["a", "b", "c"]] = 1e6          # failed replicates must be left out
    rep.loc[:4, "converged"] = False
    out = R.distributional_check(point, rep)
    kinds = {(w["coef"], w["kind"]) for w in out["warnings"]}
    assert kinds == {("b", "sd_ratio"), ("c", "median_offset_se")}
    assert out["n_failed"] == 5 and out["n_ok"] == n - 5 and out["n_coefs"] == 3
    s7 = R.distributional_check({**point, "fit": "S7"}, rep)
    assert "skipped" in s7 and not s7["warnings"]
    nose = R.distributional_check({**point, "se_kind": "unavailable"}, rep)
    assert "skipped" in nose


def test_ordered_cluster_cov_matches_numerical_scores():
    rng = np.random.default_rng(4)
    n, k = 800, 3
    X = rng.normal(size=(n, k))
    lat = X @ np.array([0.5, -0.3, 0.2]) + rng.logistic(size=n)
    y = np.where(lat < -0.4, 0.0, np.where(lat < 0.3, 0.5, 1.0))
    w = rng.integers(1, 3, n).astype(float)
    groups = np.arange(n) // 3
    names = ["x1", "x2", "x3"]
    res = fit_ordered(X, y, names, weights=w, mode="tight")
    assert res.converged
    cov = R.ordered_cluster_cov(X, y, res.params, names, w, groups)
    cat = outcome_codes(y)

    def rowll(theta):
        return _terms(theta[:k], theta[k:], X, cat)[0]

    th = res.params
    h = 1e-6
    S = np.empty((n, k + 2))
    for j in range(k + 2):
        e = np.zeros(k + 2); e[j] = h
        S[:, j] = (rowll(th + e) - rowll(th - e)) / (2 * h)
    S *= w[:, None]
    assert np.allclose(S.sum(axis=0), 0, atol=1e-5)          # score zero at the optimum
    Hn = np.empty((k + 2, k + 2))
    for j in range(k + 2):
        e = np.zeros(k + 2); e[j] = 1e-5
        Sp = np.empty(k + 2); Sm = np.empty(k + 2)
        for m in range(k + 2):
            f = np.zeros(k + 2); f[m] = h
            Sp[m] = np.sum(w * (rowll(th + e + f) - rowll(th + e - f))) / (2 * h)
            Sm[m] = np.sum(w * (rowll(th - e + f) - rowll(th - e - f))) / (2 * h)
        Hn[:, j] = (Sp - Sm) / 2e-5
    Sg = np.vstack([S[groups == g].sum(axis=0) for g in np.unique(groups)])
    G = len(Sg)
    fac = G / (G - 1) * (n - 1) / (n - (k + 2))
    Hi = np.linalg.inv(-Hn)
    want = fac * Hi @ (Sg.T @ Sg) @ Hi
    assert np.allclose(cov, want, rtol=2e-3, atol=1e-8)


def test_point_refit_end_to_end(bd, tmp_path):
    p = R.point_refit(MONTH, "primary", 7, root=tmp_path, bd=bd)
    assert p["converged"] and p["se_kind"] == "cluster-robust (games)"
    assert p["fingerprint_match"] is None                 # no point file in tmp_path
    assert set(p["sparse"]) == {"bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks"}
    assert np.all(np.isfinite(list(p["se"].values())))
    assert np.isfinite(p["quantities"]["v_N"]) and np.isfinite(p["quantities_se"]["v_N"])
    sel = R.selection(bd, "primary")
    assert p["counts"] == sel.counts() and p["counts"]["games"] == len(sel.game_ids)
    s1 = R.point_refit(MONTH, "S1", 7, root=tmp_path, bd=bd)
    assert s1["converged"] and s1["names"][-2:] == CUT_NAMES
    assert s1["se_kind"] == "cluster-robust (games)" and np.isfinite(s1["quantities_se"]["v_R"])
    s2 = R.point_refit(MONTH, "S8-blitz", 7, root=tmp_path, bd=bd)
    assert s2["fitted_as"] == "S2" and "Class" not in s2["names"]
    s5 = R.point_refit(MONTH, "S5-with", 7, root=tmp_path, bd=bd)
    assert s5["counts"]["base_weight_sum"] > s5["counts"]["games"]


def test_fingerprint_construction(bd):
    sel = R.selection(bd, "primary")
    names = sel.design.names
    fp = R.fingerprint(sel, names)
    assert fp["game_ids_sha256"] == hashlib.sha256(
        np.sort(sel.game_ids).astype("<i8").tobytes()).hexdigest()
    assert fp["names_sha256"] == hashlib.sha256(json.dumps(names).encode()).hexdigest()
    cmp = R.compare_fingerprint(fp, dict(fp))
    assert cmp["all_match"] and cmp["not_compared"] == ["X_sha256"]
    other = dict(fp, rows=fp["rows"] + 1)
    assert not R.compare_fingerprint(fp, other)["all_match"]


def test_draw_units_include_games_without_positions(bd, tmp_path):
    out = {r["fit"]: r for r in R.draw_units(bd, root=tmp_path)}
    p = out["primary"]
    assert p["K"] == p["band_selected_games"] > p["band_games_with_positions"]
    assert p["K_includes_games_without_positions"] and p["games_without_positions"] > 0
    assert out["S3"]["games_without_positions"] == 0
    assert out["S7"]["unit"] == "player" and out["S7"]["K"] < out["S7"]["games"]
    assert "S8-blitz" not in out
    # band 7 of the synthetic data has fewer than 50,000 rapid games: no S8-rapid
    assert "S8-rapid" not in out


def test_point_refit_falls_back_when_tight_rule_stalls(bd, tmp_path, monkeypatch):
    from piecevalue_check import ordered
    monkeypatch.setitem(ordered.MODES, "tight", {"criterion": "params_rel", "tol": 0.0,
                                                 "maxiter": 5})
    p = R.point_refit(MONTH, "S1", 7, root=tmp_path, bd=bd)
    assert p["tight_converged"] is False and p["converged"]
    assert p["mode"] == "pipeline (tight not reached)"
    q = R.point_refit(MONTH, "primary", 7, root=tmp_path, bd=bd)
    assert q["tight_converged"] is True and q["mode"] == "tight"


def test_ordered_tight_rule_stops_at_rounding_floor():
    """Started at, or within 1e-11 of, its own optimum on a large problem, the
    step is at rounding level and the tight rule stops at once."""
    from piecevalue_check import ordered
    rng = np.random.default_rng(9)
    n = 300_000
    X = np.column_stack([rng.normal(size=n), rng.integers(-3, 4, n), rng.random(n) < 0.3])
    lat = X @ np.array([0.7, -0.4, 0.3]) + rng.logistic(size=n)
    y = np.where(lat < -0.5, 0.0, np.where(lat < 0.2, 0.5, 1.0))
    names = ["a", "b", "c"]
    first = fit_ordered(X, y, names, mode="tight")
    assert first.converged and first.iterations < 30
    again = fit_ordered(X, y, names, mode="tight", start_params=first.params)
    assert again.converged and again.iterations <= 2
    assert np.allclose(again.params, first.params, rtol=1e-9, atol=1e-11)
    near = fit_ordered(X, y, names, mode="tight", start_params=first.params * (1 + 1e-11))
    assert near.converged and near.iterations <= 3
    assert ordered.MODES["tight"]["criterion"] == "decrement_or_rel"


def test_sparse_match():
    mine = {p: {"sufficient": s} for p, s in
            zip(["bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks"],
                [True, True, False, True])}
    stored = {p: {"n_games": 1, "sufficient": v["sufficient"]} for p, v in mine.items()}
    assert R.sparse_match(mine, stored)["all_match"]
    stored["queen_vs_rooks"]["sufficient"] = False
    m = R.sparse_match(mine, stored)
    assert not m["all_match"] and not m["queen_vs_rooks"] and m["exchange"]
    assert R.sparse_match(mine, None) is None


def test_median_false_alarm_rate():
    from math import erfc, pi, sqrt
    assert R.median_false_alarm_rate(200) == pytest.approx(
        erfc(0.25 * sqrt(200) / sqrt(pi / 2) / sqrt(2)))
    assert 0.002 < R.median_false_alarm_rate(200) < 0.01
    assert R.median_false_alarm_rate(1000) < 1e-6
    rng = np.random.default_rng(1)
    names = ["a", "b"]
    point = {"month": MONTH, "fit": "primary", "band": 0, "names": names,
             "params": {"a": 0.0, "b": 0.0}, "se": {"a": 1.0, "b": 1.0},
             "se_kind": "cluster-robust (games)"}
    rep = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200),
                        "converged": True, "error": None})
    out = R.distributional_check(point, rep)
    assert out["median_offset_expected"] == pytest.approx(2 * R.median_false_alarm_rate(200))
    s = R.distributional_summary([out, {"skipped": "x", "warnings": []}])
    assert s["n_checked_fits"] == 1 and s["n_skipped"] == 1 and s["n_coefs"] == 2

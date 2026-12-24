"""Tests of the report (spec sections 6.2, 7, 8; Changes items 7, 8, 9) on synthetic data only."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import report as R
from piecevalue import sensitivity as SN

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "0" * 40, "dirty": False}
RATINGS = {b: 900 + 200 * b for b in range(7)} | {7: 2350}
MV = {b: (r - 1500) / 1000 for b, r in RATINGS.items()}


# --------------------------------------------------------------------------- helpers


def bq(mean, sd=0.02, n=1000, seed=0, fail=0, insufficient=False, complete=True, point=None):
    rng = np.random.default_rng(seed)
    reps = mean + sd * rng.standard_normal(n)
    failed = np.zeros(n, dtype=bool)
    failed[:fail] = True
    return R.BandQ(point=mean if point is None else point, reps=reps, failed=failed,
                   complete=complete, insufficient=insufficient)


def bands_linear(intercept, slope, sd=0.02, n=1000, seed=0, **over):
    out = {b: bq(intercept + slope * MV[b], sd, n, seed + 17 * b) for b in range(8)}
    out.update(over)
    return out


def make_fit(spec: dict, n=1000, seed=0):
    """{band: namespace with .q} for every derived quantity; ``spec`` maps quantity ->
    {band: BandQ}; unspecified quantities are flat at 1 with small noise."""
    fit = {}
    for b in range(8):
        q = {}
        for i, name in enumerate(M.DERIVED_NAMES):
            q[name] = spec[name][b] if name in spec else bq(1.0, 0.02, n, seed + 100 * i + b)
        fit[b] = SimpleNamespace(q=q)
    return fit


# --------------------------------------------------------------------------- band rating, WLS


def test_band_rating_from_manifest_lines():
    lines = [
        {"filters_band_class": [{"band": 0, "cls": 0, "rating_sum": 2 * 900 * 10, "rating_n": 10},
                                {"band": 0, "cls": 1, "rating_sum": 2 * 920 * 30, "rating_n": 30},
                                {"band": 7, "cls": 0, "rating_sum": 2 * 2400 * 5, "rating_n": 5}],
         "games_per_band": {"0": 40, "7": 5}},
        {"filters_band_class": [{"band": 0, "cls": 0, "rating_sum": 2 * 880 * 10, "rating_n": 10}],
         "games_per_band": {"0": 10}},
    ]
    r = R.band_ratings(lines)
    assert r[0]["rating"] == pytest.approx((900 * 10 + 920 * 30 + 880 * 10) / 50)
    assert r[0]["m"] == pytest.approx((r[0]["rating"] - 1500) / 1000)
    assert r[7]["rating"] == 2400
    assert R.games_per_band(lines) == {0: 50, 7: 5}


def test_band_rating_real_manifest_band0_about_900():
    lines = R.load_manifest_lines(ROOT, "2025-09")
    r = R.band_ratings(lines)
    assert 850 < r[0]["rating"] < 950
    assert all(r[b]["rating"] < r[b + 1]["rating"] for b in range(7))


def test_wls_matches_polyfit_with_sqrt_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=8)
    y = 2 + 0.7 * x + rng.normal(size=8)
    var = rng.uniform(0.1, 2.0, size=8)
    slope = R.wls_slope(x, y, 1 / var)
    assert slope == pytest.approx(np.polyfit(x, y, 1, w=np.sqrt(1 / var))[0], rel=1e-12)
    Y = rng.normal(size=(5, 8))
    rows = R.wls_slope(x, Y, 1 / var)
    for i in range(5):
        assert rows[i] == pytest.approx(np.polyfit(x, Y[i], 1, w=np.sqrt(1 / var))[0], rel=1e-12)


def test_holm():
    adj = R.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj == pytest.approx({"a": 0.04, "b": 0.09, "c": 0.09, "d": 1.0})


# --------------------------------------------------------------------------- intervals


def test_interval_available_at_1_0_percent_unavailable_at_1_1():
    ok = bq(1.0, fail=10)
    iv = R.interval(ok.reps, ok.failed, True)
    assert iv["available"] and iv["failed"] == 10 and iv["lo"] is not None
    assert iv["lo"] == pytest.approx(np.percentile(ok.reps[10:], 2.5))
    bad = bq(1.0, fail=11)
    iv = R.interval(bad.reps, bad.failed, True)
    assert not iv["available"] and iv["lo"] is None and iv["hi"] is None


def test_interval_unavailable_when_incomplete():
    b = bq(1.0)
    assert not R.interval(b.reps, b.failed, complete=False)["available"]


def test_nan_counts_as_failed():
    b = bq(1.0)
    b.reps[:11] = np.nan
    assert not R.interval(b.reps, b.failed)["available"]


def test_bootstrap_p():
    reps = np.r_[-np.ones(20), np.ones(980)]
    assert R.bootstrap_p(reps, np.zeros(1000, bool)) == pytest.approx(0.04)
    failed = np.zeros(1000, bool)
    failed[:20] = True
    assert R.bootstrap_p(reps, failed) == 0.0


# --------------------------------------------------------------------------- trend


def test_trend_recovers_slope_and_replicate_rule():
    bands = bands_linear(3.0, 0.5)
    tr = R.trend(MV, bands)
    assert tr["status"] == "computed" and tr["bands_used"] == list(range(8))
    assert tr["point"] == pytest.approx(0.5, abs=1e-12)
    w = np.array([1 / R.band_variance(bands[b]) for b in range(8)])
    x = np.array([MV[b] for b in range(8)])
    r5 = np.polyfit(x, [bands[b].reps[5] for b in range(8)], 1, w=np.sqrt(w))[0]
    assert tr["reps"][5] == pytest.approx(r5, rel=1e-10)
    assert tr["interval"]["excludes_zero"]


def test_trend_failed_band_replicate_fails_slope_replicate():
    bands = bands_linear(3.0, 0.5)
    bands[3].failed[7] = True
    bands[5].failed[8] = True
    tr = R.trend(MV, bands)
    assert tr["failed"][7] and tr["failed"][8] and tr["interval"]["failed"] == 2
    assert tr["interval"]["available"]


def test_trend_drops_insufficient_and_nonfinite_bands_only():
    """Item 10: insufficient or non-finite bands leave the trend; an unavailable interval
    does not."""
    bands = bands_linear(3.0, 0.5)
    bands[0] = bq(99.0, insufficient=True)
    bands[2] = bq(99.0, point=math.nan)
    bands[7] = bq(3.0 + 0.5 * MV[7], fail=50)  # 5% failed: interval unavailable, stays in
    assert not R.interval(bands[7].reps, bands[7].failed)["available"]
    tr = R.trend(MV, bands)
    assert tr["bands_used"] == [1, 3, 4, 5, 6, 7]
    assert tr["bands_dropped"] == {"0": "insufficient data", "2": "point value not finite"}
    assert tr["point"] == pytest.approx(0.5, abs=1e-12)
    # union rule: band 7's failed replicates fail the slope replicates -> 1% rule
    assert tr["interval"]["failed"] == 50 and not tr["available"]
    bands[7] = bq(3.0 + 0.5 * MV[7], fail=10)  # 1.0%: still available
    assert R.trend(MV, bands)["available"]


def test_unweightable_band_makes_trend_unavailable():
    """Item 10 (review example): band 3 finite but every replicate failed -> kept, trend
    unavailable, test A cannot pass, robustness slope not computable."""
    bands = bands_linear(3.0, 0.5)
    bands[3].failed[:] = True
    tr = R.trend(MV, bands)
    assert 3 in tr["bands_used"] and "3" not in tr["bands_dropped"]
    assert tr["status"] == "unavailable" and not tr["available"] and tr["point"] is None
    assert tr["reason"] == "band 3 cannot be weighted (bootstrap variance zero or not finite)"
    a = R.test_a(tr, 0.0)
    assert not a["passed"] and a["p_holm_input"] == 1.0
    assert R.robustness_statistic(bands, MV, "A") is None
    flat = {b: bq(1.0, sd=0.0) for b in range(8)}  # zero variance everywhere
    assert R.trend(MV, flat)["reason"].startswith("band 0, 1, 2, 3, 4, 5, 6, 7 cannot be weighted")
    fit = make_fit({"v_N": bands})
    res = R.month_tests(fit, MV)["H1b"]["quantities"]["v_N"]
    assert not res["A"]["passed"] and res["A"]["note"].startswith("slope unavailable")


def test_b_runs_with_unavailable_band_interval():
    hi, lo = bq(3.6, fail=6), bq(3.0, seed=3)  # 0.6% failed each, at different replicates
    lo.failed[500:506] = True
    d = R.band_difference(hi, lo)
    assert d["run"] and d["interval"]["failed"] == 12 and not d["interval"]["available"]
    b = R.test_b(d)
    assert b["run"] and not b["passed"]
    hi2 = bq(3.6, fail=20)  # band interval unavailable, difference still runs
    d2 = R.band_difference(hi2, bq(3.0, seed=4))
    assert d2["run"] and not d2["interval"]["available"]


def test_trend_fewer_than_three_bands_not_computed():
    bands = {b: bq(1.0, insufficient=True) for b in range(8)}
    bands[2], bands[4] = bq(1.0), bq(1.2)
    tr = R.trend(MV, bands)
    assert tr["status"] == "not computed" and tr["point"] is None and not tr["available"]
    a = R.test_a(tr, 1.0)
    assert not a["passed"] and a["p_holm_input"] == 1.0


# --------------------------------------------------------------------------- section 7 branches


def _test_q(fit, q, hyp, b_allowed=True):
    return R.month_tests(fit, MV, b_allowed, None if b_allowed else "short")[hyp]["quantities"][q]


def test_a_passes_b_fails():
    # slope 0.2 per 1000 points: band 6 - band 1 = 0.2 < 0.25
    fit = make_fit({"v_N": bands_linear(3.0, 0.2)})
    r = _test_q(fit, "v_N", "H1b")
    assert r["A"]["passed"] and not r["B"]["passed"] and r["B"]["run"]
    assert not r["B"]["material"]
    assert r["effect"] and r["sign"] == 1 and r["label"] == R.LABEL_STAT and not r["conflict"]


def test_b_passes_a_fails():
    # bands 1 and 6 apart, others flat with small variance: slope interval spans zero
    bands = {b: bq(3.0, 0.02, seed=b) for b in range(8)}
    bands[1] = bq(2.7, 0.1, seed=41)
    bands[6] = bq(3.3, 0.1, seed=46)
    fit = make_fit({"v_B": bands})
    r = _test_q(fit, "v_B", "H1b")
    assert not r["A"]["passed"]
    assert r["B"]["passed"] and r["B"]["difference"] == pytest.approx(0.6)
    assert r["effect"] and r["sign"] == 1 and r["label"] == R.LABEL_MATERIAL
    assert not r["conflict"]


def test_both_pass_same_sign():
    fit = make_fit({"v_R": bands_linear(5.0, -0.8)})
    r = _test_q(fit, "v_R", "H1b")
    assert r["A"]["passed"] and r["B"]["passed"]
    assert r["A"]["sign"] == r["B"]["sign"] == -1
    assert r["sign"] == -1 and r["label"] == R.LABEL_MATERIAL and not r["conflict"]


def test_both_pass_conflicting_signs():
    # overall decreasing trend driven by tight outer bands, but band 6 well above band 1
    bands = bands_linear(5.0, -1.0, sd=0.01)
    bands[1] = bq(4.0, 0.05, seed=91)
    bands[6] = bq(4.6, 0.05, seed=96)
    fit = make_fit({"v_Q": bands})
    r = _test_q(fit, "v_Q", "H1b")
    assert r["A"]["passed"] and r["A"]["sign"] == -1
    assert r["B"]["passed"] and r["B"]["sign"] == 1
    assert r["conflict"] and r["sign"] == -1 and r["label"] == R.LABEL_MATERIAL


def _slope_trend(n_neg, n=1000):
    reps = np.r_[-0.01 * np.ones(n_neg), np.linspace(0.05, 0.2, n - n_neg)]
    failed = np.zeros(n, bool)
    iv = R.interval(reps, failed)
    return {"point": 0.1, "interval": iv, "available": iv["available"],
            "p": R.bootstrap_p(reps, failed), "status": "computed"}


def test_holm_turns_pass_into_fail():
    trends = {q: _slope_trend(20) for q in R.HYPOTHESES["H1b"]}  # p = 0.04 each
    assert all(t["interval"]["excludes_zero"] for t in trends.values())
    unadj = R.test_a(trends["v_N"], trends["v_N"]["p"])
    assert unadj["passed"]
    adj = R.holm({q: t["p"] for q, t in trends.items()})
    res = R.test_a(trends["v_N"], adj["v_N"])
    assert adj["v_N"] == pytest.approx(0.16) and not res["passed"]


def test_a_needs_both_interval_and_adjusted_p():
    t = _slope_trend(30)  # 3% negative: interval includes zero, p = 0.06
    assert not t["interval"]["excludes_zero"]
    assert not R.test_a(t, 0.01)["passed"]


def test_unavailable_slope_enters_holm_as_one():
    fit = make_fit({"imb_exchange": {b: bq(1.0, fail=20, seed=b) for b in range(8)}})
    res = R.month_tests(fit, MV)["H2"]["quantities"]["imb_exchange"]
    assert res["A"]["p_holm_input"] == 1.0 and not res["A"]["passed"]
    assert res["A"]["note"].startswith("slope unavailable")


def test_b_not_run_for_insufficient_band():
    bands = bands_linear(1.0, 1.0)
    bands[6] = bq(2.0, insufficient=True)
    fit = make_fit({"imb_bishop_pair": bands})
    r = _test_q(fit, "imb_bishop_pair", "H2")
    assert not r["B"]["run"] and "insufficient" in r["B"]["reason"]
    assert r["A"]["passed"]  # band 6 dropped from the trend, the rest carries it


def test_hypothesis_status_and_headlines():
    assert R.hypothesis_status({"a": False, "b": True}) == "supported"
    assert R.hypothesis_status({"a": False}) == "not supported"
    assert R.headline({"a": True}, {"a": True}) == "supported and replicated"
    assert R.headline({"a": True}, {"a": False}) == "supported in the main month, not replicated"
    assert R.headline({"a": False}, {"a": False}) == "not supported"


# --------------------------------------------------------------------------- replication


def _t(passed, sign, run=True, reason=None):
    return {"passed": passed, "sign": sign if passed else 0, "run": run, "reason": reason}


def test_replication_same_sign():
    r = R.replicate_effect({"A": _t(True, 1), "B": _t(False, 0)},
                           {"A": _t(True, 1), "B": _t(False, 0)})
    assert r["replicated"] and r["tests"] == ["A"]


def test_replication_opposite_sign():
    r = R.replicate_effect({"A": _t(True, 1), "B": _t(False, 0)},
                           {"A": _t(True, -1), "B": _t(False, 0)})
    assert not r["replicated"] and "opposite signs" in r["notes"][0]


def test_replication_different_test_does_not_count():
    r = R.replicate_effect({"A": _t(True, 1), "B": _t(False, 0)},
                           {"A": _t(False, 0), "B": _t(True, 1)})
    assert not r["replicated"]


def test_holdout_half_quota_rule():
    ok, reason = R.holdout_b_rule({b: 250_000 for b in range(8)})
    assert ok and reason is None
    ok, reason = R.holdout_b_rule({**{b: 250_000 for b in range(8)}, 6: 124_999})
    assert not ok and "[6]" in reason
    ok, _ = R.holdout_b_rule({**{b: 250_000 for b in range(8)}, 1: 125_000})
    assert ok
    # with B blocked in the holdout, a main-month B effect cannot replicate
    fit = make_fit({"v_R": bands_linear(5.0, -0.8)})
    main = R.month_tests(fit, MV)["H1b"]["quantities"]["v_R"]
    hold = R.month_tests(fit, MV, False, reason)["H1b"]["quantities"]["v_R"]
    assert not hold["B"]["run"] and not hold["B"]["passed"] and hold["A"]["passed"]
    r = R.replicate_effect(main, hold)
    assert r["tests"] == ["A"]
    assert any("only test A can replicate" in n for n in r["notes"])


# --------------------------------------------------------------------------- robustness


def test_robustness_labels():
    assert R.robustness(0.3, {"S2": 0.1, "S3": 0.5})["label"] == R.ROBUST
    nr = R.robustness(0.3, {"S2": -0.1, "S3": 0.5})
    assert nr["label"] == R.NOT_ROBUST and nr["sensitivities"] == ["S2"]
    z = R.robustness(0.3, {"S2": 0.1, "S3": 0.0})
    assert z["label"] == R.NOT_ROBUST and z["detail"]["S3"] == "removes (zero)"
    # item 10: a reversal wins over "cannot be computed"
    nr2 = R.robustness(0.3, {"S2": -0.1, "S3": None})
    assert nr2["label"] == R.NOT_ROBUST and nr2["sensitivities"] == ["S2"]
    assert nr2["detail"]["S3"] == "cannot be computed"
    na = R.robustness(0.3, {"S2": 0.1, "S3": None})
    assert na["label"] == R.NOT_ASSESSABLE and na["sensitivities"] == ["S3"]
    assert R.combine_robustness([R.ROBUST, R.NOT_ASSESSABLE]) == R.NOT_ASSESSABLE
    assert R.combine_robustness([R.NOT_ASSESSABLE, R.NOT_ROBUST]) == R.NOT_ROBUST


def test_sensitivity_statistic():
    fit = make_fit({"v_N": bands_linear(3.0, 0.4, n=200)}, n=200)
    assert R.sensitivity_statistic(fit, MV, "v_N", "A") == pytest.approx(0.4)
    assert R.sensitivity_statistic(fit, MV, "v_N", "B") == pytest.approx(0.4 * (MV[6] - MV[1]))
    partial = {b: v for b, v in fit.items() if b != 3}  # a band without a fit: missing point
    assert R.sensitivity_statistic(partial, MV, "v_N", "A") is None
    assert R.sensitivity_statistic(None, MV, "v_N", "B") is None
    fit[1].q["imb_exchange"] = bq(1.0, n=200, insufficient=True)
    assert R.sensitivity_statistic(fit, MV, "imb_exchange", "B") is None


# --------------------------------------------------------------------------- item 8, S7


def _ratio_inputs(spec):
    return ({q: R.trend(MV, b) for q, b in spec.items()},
            {q: R.band_difference(b[6], b[1]) for q, b in spec.items()})


def test_ratio_movement_test_a_with_holm():
    moving = bands_linear(1.0, 0.3)
    flat = {b: bq(1.0, seed=b) for b in range(8)}
    out = R.ratio_movement(*_ratio_inputs({"ratio_B_N": moving, "ratio_R_N": flat,
                                           "ratio_Q_N": flat}))
    assert out["ratio_B_N"]["moves"] and out["ratio_B_N"]["test_a"]["passed"]
    assert not out["ratio_R_N"]["moves"]
    # the difference is descriptive only: an interval excluding zero does not make it move
    jump = {b: bq(1.0, seed=b) for b in range(8)}
    jump[6] = bq(1.5, 0.05, seed=66)
    out = R.ratio_movement(*_ratio_inputs({"ratio_B_N": jump, "ratio_R_N": flat,
                                           "ratio_Q_N": flat}))
    r = out["ratio_B_N"]
    assert r["difference_interval"]["excludes_zero"] and r["difference_note"] == "descriptive only"
    assert r["moves"] is r["test_a"]["passed"]


def test_ratio_movement_holm_turns_pass_into_fail():
    trends = {q: _slope_trend(20) for q in R.RATIOS}  # p = 0.04 each: Holm 0.12
    diffs = {q: {"point": None, "interval": None, "reason": "x", "run": False} for q in R.RATIOS}
    out = R.ratio_movement(trends, diffs)
    assert all(not v["moves"] for v in out.values())
    assert out["ratio_B_N"]["test_a"]["p_holm"] == pytest.approx(0.12)


def test_s7_swap_uses_s7_replicates_and_primary_weights():
    spec = {"v_N": bands_linear(3.0, 0.5, sd=0.02)}
    primary = make_fit(spec)
    s7_vals = bq(3.0 + 0.5 * MV[7], sd=0.2, n=200, seed=777)
    s7 = {7: SimpleNamespace(q={**{q: bq(1.0, n=200) for q in M.DERIVED_NAMES}, "v_N": s7_vals})}
    out = R.s7_swap(primary, s7, MV, quantities=("v_N",))["v_N"]
    assert out["status"] == "computed" and out["interval"]["replicates"] == 200
    x = np.array([MV[b] for b in range(8)])
    w = np.array([1 / R.band_variance(primary[b].q["v_N"]) for b in range(8)])  # full 1000
    Y = np.column_stack([primary[b].q["v_N"].reps[:200] for b in range(7)] + [s7_vals.reps])
    expected = R.wls_slope(x, Y, w)
    assert out["interval"]["lo"] == pytest.approx(np.percentile(expected, 2.5))
    assert out["point"] == pytest.approx(R.trend(MV, spec["v_N"])["point"])
    # the swap changes the interval relative to the primary's first 200 replicates
    plain = R.wls_slope(x, np.column_stack([primary[b].q["v_N"].reps[:200] for b in range(8)]), w)
    assert np.percentile(plain, 2.5) != pytest.approx(out["interval"]["lo"])
    assert R.s7_swap(primary, {}, MV, ("v_N",))["v_N"]["status"] == "not computed"


# --------------------------------------------------------------------------- synthetic tree


BASE = {"dP": 1.0, "dN": 3.0, "dB": 3.2, "dR": 5.0, "dQ": 9.0,
        "BP": 0.4, "EXCH": 0.1, "MvR": 0.2, "QvRR": 0.3}


def _params(names, band, month, slope_main):
    """Coefficients giving v_N = 3 + slope * m (main month) and flat elsewhere."""
    m = MV[band]
    vals = dict(BASE)
    vals["dN"] = 3.0 + slope_main * m
    vals["dR"] = 5.0 - (0.9 if month == R.MAIN_MONTH else -0.9) * m  # v_R: opposite signs
    return np.array([vals.get(n, 0.0) for n in names], dtype=np.float64)


def _sparse(sufficient=True):
    return {p: M.PatternCheck(n_games=400 if sufficient else 10, n_games_weighted=400.0,
                              white_win=True, black_win=True,
                              sufficient=sufficient) for p in M.PATTERNS}


def _names(fit_id):
    spec = SN.get_spec(fit_id)
    names = M.design_columns(spec.class_terms, spec.clock)
    if spec.estimator == "ordered_logit":
        names = names[1:] + SN.THRESHOLD_NAMES
    return tuple(names)


def _write_fit(out, month, fit_id, band, n, rng, slope_main=0.6, sd=0.02, insufficient=(),
               point_converged=True):
    names = _names(fit_id)
    p = _params(names, band, month, slope_main)
    sparse = _sparse()
    for pat in insufficient:
        sparse[pat] = _sparse(False)[pat]
    prep = SimpleNamespace(
        month=month, fit_id=fit_id, band=band, names=names, row_game=np.arange(10),
        game_result=np.array([1.0, 0.5, 0.0] * 3 + [1.0]), game_ids=np.arange(10),
        y=np.zeros(10), X=np.zeros((10, len(names))), base_weight=np.ones(10),
        n_excluded_null_clock=0,
        describe={"games": 10, "positions": 10, "draw_rate": 0.3 + 0.01 * band,
                  "draw_rate_games_with_positions": 0.32 + 0.01 * band,
                  "games_by_class": {"blitz": 6, "rapid": 4},
                  "positions_by_class": {"blitz": 6, "rapid": 4},
                  "positions_by_phase": {"heavy": 5, "mid": 3, "light": 2},
                  "positions_by_pattern": {pp: 1 for pp in M.PATTERNS},
                  "games_by_pattern": {pp: 1 for pp in M.PATTERNS}})
    res = SimpleNamespace(params=p, converged=point_converged, iterations=5, error=None, zero_columns=(),
                          separation=False, sparse=sparse,
                          derived=M.mask_insufficient(M.derived_quantities(p, names,
                                                                           MIX), sparse))
    BS.write_once(BS.fit_dir(out, month, fit_id) / BS.point_name(band),
                  BS._dumps(BS.point_record(prep, res)))
    BS.ensure_seeds(SN, out, month, fit_id, SN.get_spec(fit_id).resample_unit)
    reps = []
    for r in range(n):
        noise = p + sd * rng.standard_normal(p.size)
        reps.append(SimpleNamespace(params=noise, converged=bool(r % 400 != 399), iterations=5,
                                    error=None, zero_columns=(), separation=False,
                                    sparse=sparse))
    for start in range(0, n, 500):
        end = min(start + 500, n) - 1
        tbl = BS.batch_table(names, list(range(start, end + 1)), reps[start:end + 1])
        BS.write_once(BS.fit_dir(out, month, fit_id) / BS.batch_name(band, start, end),
                      BS.table_bytes(tbl))


MIX = M.load_reference_mix(ROOT)


def _manifest(month, games6=250_000):
    lines = []
    for half in range(2):
        fbc, gpb = [], {}
        for b in range(8):
            n = (games6 if b == 6 else 250_000) // 2
            fbc.append({"band": b, "cls": 0, "rating_sum": 2 * RATINGS[b] * n, "rating_n": n})
            gpb[str(b)] = n
        lines.append({"shard": half, "filters_band_class": fbc, "games_per_band": gpb})
    return "".join(json.dumps(x) + "\n" for x in lines)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:  # point files record a clean code commit
        mp.setattr(BS, "code_commit", lambda: dict(CLEAN))
        return _make_tree(tmp_path_factory)


def _make_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    (root / "manifests").mkdir()
    shutil.copy(ROOT / M.REFERENCE_MIX_PATH, root / M.REFERENCE_MIX_PATH)
    for month in R.MONTHS:
        (root / "manifests" / f"{month}.jsonl").write_text(_manifest(month))
    out = root / "data" / "replicates"
    rng = np.random.default_rng(2026)
    for month in R.MONTHS:
        for b in range(8):
            _write_fit(out, month, "primary", b, 1000, rng,
                       insufficient=("queen_vs_rooks",) if b == 0 else (),
                       point_converged=not (month == R.HOLDOUT_MONTH and b == 3))
            _write_fit(out, month, "S2", b, 200, rng)
            if b != 4:  # S3 band 4 missing: the S3 slope cannot be computed
                _write_fit(out, month, "S3", b, 200, rng)
        _write_fit(out, month, "S7", 7, 200, rng, sd=0.05)
        for b in (0, 1, 2, 7):  # eligible rapid bands are 0-3 (see _class_games): 3 missing,
            _write_fit(out, month, "S8-rapid", b, 200, rng)  # 7 not eligible
    for fid in ("S5-without", "S5-with"):
        for b in range(8):
            _write_fit(out, R.MAIN_MONTH, fid, b, 200, rng)
    diag = root / "reports" / "diagnostics"
    diag.mkdir(parents=True)
    (diag / f"pawn-slope-{R.MAIN_MONTH}.json").write_text(json.dumps(
        {"flagged_bands": [3], "p_flag": 0.01,
         "bands": [{"band": 3, "Q": 40.0, "df": 15, "p": 0.001, "I2": 0.6, "flag": True,
                    "groups_used": 16, "groups_failed": 0, "pooled_B_P": 1.05,
                    "pooled_se": 0.01,
                    "groups": [{"shards": [44], "B_P": 1.1, "se": 0.05, "status": "ok",
                                "date_first": "2025-09-22T11:20:11+00:00",
                                "date_last": "2025-09-22T19:37:14+00:00", "games": 15625,
                                "games_in_files": 15625, "positions": 20000, "error": None,
                                "iterations": 9, "seconds": 2.0}]}]}))
    return root


def _class_games(root, month, cls):
    # blitz eligible everywhere; rapid eligible in bands 0-3 only
    return {b: 200_000 for b in range(8)} if cls == 0 else \
        {b: (60_000 if b <= 3 else 10_000) for b in range(8)}


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(R, "code_commit", lambda: dict(CLEAN))
    monkeypatch.setattr(SN, "class_games_per_band", _class_games)


def test_band_quantities_from_bootstrap_files(tree):
    out = tree / "data" / "replicates"
    point = R.load_point(out, R.MAIN_MONTH, "primary", 0)
    reps = R.load_reps(out, R.MAIN_MONTH, "primary", 0, 1000)
    bs = R.band_quantities(point, reps, MIX, 1000)
    assert bs.complete and bs.replicates_found
    # point values from params, insufficient pattern masked
    assert bs.q["v_N"].point == pytest.approx(3.0 + 0.6 * MV[0])
    assert math.isnan(bs.q["imb_queen_vs_rooks"].point) and bs.q["imb_queen_vs_rooks"].insufficient
    assert bs.q["imb_queen_vs_rooks"].failed.all()  # point status applies to every replicate
    # failure accounting agrees with bootstrap.failure_counts on a complete set
    der = M.mask_insufficient(M.derived_quantities(reps.params, reps.names, MIX), bs.sparse)
    fc = BS.failure_counts(reps, der)
    rec = R.failure_record(bs.q["v_N"], bs.present, bs.conv)
    assert rec["failed"] == fc["v_N"]["failed"] == 2 and rec["missing"] == 0
    assert rec["not_converged"] == 2
    # coefficients: every name of the point file
    assert tuple(bs.coef) == tuple(point["names"])
    assert bs.coef["dP"].point == pytest.approx(1.0)


def test_failures_count_missing_replicates_like_the_interval(tree, tmp_path):
    out = tmp_path / "reps"
    shutil.copytree(tree / "data" / "replicates", out)
    (BS.fit_dir(out, R.MAIN_MONTH, "primary") / BS.batch_name(2, 500, 999)).unlink()
    point = R.load_point(out, R.MAIN_MONTH, "primary", 2)
    bs = R.band_quantities(point, R.load_reps(out, R.MAIN_MONTH, "primary", 2, 1000), MIX, 1000)
    rec = R._band_record(bs)["quantities"]["v_N"]
    assert rec["failures"]["missing"] == 500 and rec["failures"]["failed"] == 501
    assert rec["interval"]["failed"] == rec["failures"]["failed"]
    assert rec["interval"]["unavailable_reason"] == "replicate set incomplete"


def test_null_point_shows_interval_unavailable():
    b = bq(1.0, point=math.nan)
    bs = SimpleNamespace(present=np.ones(1000, bool), conv=np.ones(1000, bool))
    rec = R._value_record(b, bs, False)
    assert rec["fit_failed"] and not rec["interval"]["available"] and rec["interval"]["lo"] is None
    assert rec["interval"]["unavailable_reason"].startswith("fit failed")
    ins = R._value_record(bq(1.0, insufficient=True), bs, True)
    assert ins["interval"]["unavailable_reason"] == "insufficient data" and not ins["fit_failed"]


# --------------------------------------------------------------------------- robustness inputs


def test_robustness_statistic_ignores_interval_availability():
    """Item 7: an unavailable interval does not make the statistic "not computable"."""
    bands = bands_linear(3.0, 0.4, n=200)
    for b in range(8):
        bands[b].failed[:10] = True  # 5% failed: every interval unavailable
    assert not R.interval(bands[1].reps, bands[1].failed)["available"]
    tr = R.trend(MV, bands)
    assert tr["status"] == "computed" and not tr["available"]
    assert R.robustness_statistic(bands, MV, "A") == pytest.approx(0.4)
    assert R.robustness_statistic(bands, MV, "A") == pytest.approx(tr["point"])
    assert R.robustness_statistic(bands, MV, "B") == pytest.approx(0.4 * (MV[6] - MV[1]))
    assert R.band_difference(bands[6], bands[1])["run"] is True


def test_robustness_statistic_not_computable_cases():
    bands = bands_linear(3.0, 0.4, n=200)
    bands[6] = bq(9.0, n=200, insufficient=True)
    assert R.robustness_statistic(bands, MV, "B") is None
    bands[6] = bq(9.0, n=200, point=math.nan)
    assert R.robustness_statistic(bands, MV, "B") is None
    bands[6] = None
    assert R.robustness_statistic(bands, MV, "B") is None
    # A: the insufficient / non-finite / zero-variance / missing bands are left out
    a = bands_linear(3.0, 0.4, n=200)
    a[0] = bq(99.0, n=200, insufficient=True)
    a[7] = bq(99.0, n=200, point=math.nan)
    assert R.robustness_statistic(a, MV, "A") == pytest.approx(0.4)
    z = dict(a)
    z[3] = bq(99.0, sd=0.0, n=200)  # kept but cannot be weighted: not computable
    assert R.robustness_statistic(z, MV, "A") is None
    a[5] = None  # a band with no fit at all: not computable
    assert R.robustness_statistic(a, MV, "A") is None
    few = {b: bq(1.0, n=200, insufficient=True) for b in range(8)}
    few[2], few[4] = bq(1.0, n=200), bq(1.2, n=200)
    assert R.robustness_statistic(few, MV, "A") is None


def test_sensitivity_fit_with_unavailable_intervals_is_assessable():
    s2 = make_fit({"v_N": bands_linear(3.0, 0.4, n=200)}, n=200)
    for b in range(8):
        s2[b].q["v_N"].failed[:5] = True  # 2.5% failed
    stat = R.sensitivity_statistic(s2, MV, "v_N", "A")
    assert stat == pytest.approx(0.4)
    res = R.robustness(0.5, {"S2": stat, "S3": R.sensitivity_statistic(s2, MV, "v_N", "B")})
    assert res["label"] == R.ROBUST


# --------------------------------------------------------------------------- replication notes


def test_replication_notes_are_specific():
    a_ok = {"passed": True, "sign": 1, "available": True, "interval_excludes_zero": True}
    a_unavail = {"passed": False, "sign": 0, "available": False}
    a_zero = {"passed": False, "sign": 0, "available": True, "interval_excludes_zero": False}
    a_holm = {"passed": False, "sign": 0, "available": True, "interval_excludes_zero": True}
    b_ok = {"passed": True, "sign": 1, "run": True, "material": True}
    b_none = {"passed": False, "sign": 0, "run": True, "material": False}
    for hold_a, words in ((a_unavail, "slope is unavailable"), (a_zero, "includes zero"),
                          (a_holm, "Holm-adjusted")):
        r = R.replicate_effect({"A": a_ok, "B": b_none}, {"A": hold_a, "B": b_none})
        assert words in r["notes"][0]
    quota = {"passed": False, "sign": 0, "run": False,
             "reason": "holdout band(s) [6] have fewer than half the quota (125000) of games"}
    r = R.replicate_effect({"A": a_zero, "B": b_ok}, {"A": a_zero, "B": quota})
    assert "only test A can replicate (spec 7.5)" in r["notes"][0]
    insuf = {"passed": False, "sign": 0, "run": False, "reason": "high band: insufficient data"}
    r = R.replicate_effect({"A": a_zero, "B": b_ok}, {"A": a_zero, "B": insuf})
    assert "spec 7.5" in r["notes"][0]
    unavail = {"passed": False, "sign": 0, "run": False, "reason": "low band: interval unavailable"}
    r = R.replicate_effect({"A": a_zero, "B": b_ok}, {"A": a_zero, "B": unavail})
    assert "could not be computed" in r["notes"][0] and "7.5" not in r["notes"][0]
    small = {"passed": False, "sign": 0, "run": True, "material": False}
    r = R.replicate_effect({"A": a_zero, "B": b_ok}, {"A": a_zero, "B": small})
    assert "not above 0.25" in r["notes"][0]


# --------------------------------------------------------------------------- end to end


def _build(args, tree, out, *extra):
    return R.main(["build", "--root", str(tree), "--out", str(out), *args, *extra])


def test_cli_end_to_end_schema_and_determinism(tree, tmp_path, clean):
    out1, out2 = tmp_path / "r1", tmp_path / "r2"
    assert _build([], tree, out1) == 0
    assert _build([], tree, out2) == 0
    b1 = (out1 / "report.json").read_bytes()
    assert b1 == (out2 / "report.json").read_bytes()
    for name in ("piece-values-by-band", "imbalance-values-by-band", "draw-rate-by-band",
                 "main-vs-holdout"):
        for ext in ("png", "svg"):
            f1, f2 = out1 / "figures" / f"{name}.{ext}", out2 / "figures" / f"{name}.{ext}"
            assert f1.stat().st_size > 1000
            assert f1.read_bytes() == f2.read_bytes(), f"{name}.{ext} not deterministic"
    def no_constants(c):
        raise AssertionError(f"non-finite literal {c} in report.json")

    rep = json.loads(b1, parse_constant=no_constants)
    assert json.dumps(rep, indent=1, sort_keys=True) + "\n" == b1.decode()
    for key in ("created_utc", "term", "licence", "reference_mix", "settings", "seeds",
                "code_commit", "library_versions", "inputs", "descriptives", "diagnostics",
                "primary", "tests", "replication", "headlines", "robustness", "ratios_item8",
                "sensitivities", "s5_side_by_side", "s7", "band_ratings", "holdout_test_b",
                "figures", "complete", "allow_dirty", "allow_incomplete"):
        assert key in rep, key
    assert rep["created_utc"] == R.commit_time()  # default: the code commit's timestamp
    assert rep["allow_dirty"] is False and rep["code_commit"] == CLEAN
    assert rep["term"] == "practical conversion value" and "CC BY 4.0" in rep["licence"]
    assert rep["complete"] is True
    assert rep["reference_mix"]["sha256"] == MIX["sha256"]
    assert rep["settings"]["glm"]["tol"] == 1e-8
    assert rep["settings"]["ordered_logit"]["maxiter"] == 100
    assert rep["settings"]["rules"]["item10"]["source"] == R.SPEC_ITEM10
    assert rep["dirty_point_files"] == [] and rep["allow_dirty_points"] is False
    assert rep["seeds"]["seeds_json"][R.MAIN_MONTH]["primary"]["seed_sequence"]["entropy"] \
        == BS.FIXED_ENTROPY
    assert rep["band_ratings"][R.MAIN_MONTH]["0"]["rating"] == 900
    # v_N: rising trend in both months -> replicated by A (and B: 0.6 * 1.0 > 0.25)
    vn = rep["tests"][R.MAIN_MONTH]["H1b"]["quantities"]["v_N"]
    assert vn["A"]["passed"] and vn["B"]["passed"] and vn["label"] == "materially supported"
    assert rep["replication"]["H1b"]["quantities"]["v_N"]["tests"] == ["A", "B"]
    # v_R: opposite signs between months -> not replicated
    vr = rep["replication"]["H1b"]["quantities"]["v_R"]
    assert not vr["replicated"] and "opposite signs" in vr["notes"][0]
    assert rep["headlines"] == {"H1b": "supported and replicated",
                                "H2": "supported in the main month, not replicated"}
    # S3 band 4 missing: the S3 slope cannot be computed; the difference can
    rb = rep["robustness"]["v_N"]
    assert rb["by_test"]["A"]["label"] == R.NOT_ASSESSABLE
    assert rb["by_test"]["A"]["sensitivities"] == ["S3"]
    assert rb["by_test"]["B"]["label"] == R.ROBUST
    assert rb["label"] == R.NOT_ASSESSABLE
    # item 8: v_N moves through B_N, so ratios move
    assert rep["ratios_item8"][R.MAIN_MONTH]["v_N"]["any_ratio_moves"] is True
    # insufficient band 0 dropped from the queen-vs-rooks trend
    tr = rep["primary"][R.MAIN_MONTH]["trends"]["imb_queen_vs_rooks"]
    assert tr["bands_dropped"]["0"] == "insufficient data"
    # holdout band 3: point fit did not converge -> fit failed, dropped from trends
    hb3 = rep["primary"][R.HOLDOUT_MONTH]["bands"]["3"]
    assert hb3["point_converged"] is False and hb3["quantities"]["v_N"]["fit_failed"]
    assert rep["primary"][R.HOLDOUT_MONTH]["trends"]["v_N"]["bands_dropped"]["3"] == \
        "point value not finite"
    # coefficients block, S1-style names included where present
    co = rep["primary"][R.MAIN_MONTH]["bands"]["2"]["coefficients"]
    assert set(co) == set(M.PRIMARY_COLUMNS) and co["dP"]["interval"]["available"]
    assert rep["primary"][R.MAIN_MONTH]["bands"]["2"]["coefficient_names"] == \
        list(M.PRIMARY_COLUMNS)
    assert set(rep["sensitivities"]["S2"][R.MAIN_MONTH]["bands"]["0"]["coefficients"]) == \
        set(M.design_columns(class_terms=False))
    # missing fits reported as missing, labels for class-specific fits
    assert rep["sensitivities"]["S1"][R.MAIN_MONTH]["bands"]["0"]["status"] == "missing"
    assert rep["sensitivities"]["S6"][R.HOLDOUT_MONTH]["bands"]["7"]["status"] == "missing"
    assert rep["sensitivities"]["S2"][R.MAIN_MONTH]["label"] == \
        "at Class = blitz, reference phase mix"
    # S8: eligibility from sensitivity.get_spec(...).bands
    s8r = rep["sensitivities"]["S8-rapid"][R.MAIN_MONTH]
    assert s8r["s8_bands"]["eligible"] == [0, 1, 2, 3]
    assert s8r["s8_bands"]["missing"] == [3] and s8r["bands"]["3"]["status"] == "missing"
    assert s8r["s8_bands"]["ineligible_point_files"] == [7]
    assert s8r["bands"]["7"]["flag"].startswith("point file for a band that is not eligible")
    assert s8r["trends"] is None
    s8b = rep["sensitivities"]["S8-blitz"][R.MAIN_MONTH]
    assert s8b["source"] == "S2" and s8b["note"] == R.S8_SAME_AS_S2_NOTE
    assert s8b["bands"]["4"] == rep["sensitivities"]["S2"][R.MAIN_MONTH]["bands"]["4"]
    assert s8b["trends"] == rep["sensitivities"]["S2"][R.MAIN_MONTH]["trends"]
    assert R.HOLDOUT_MONTH not in rep["sensitivities"]["S5-with"]
    s5 = rep["s5_side_by_side"]["bands"]["3"]["v_N"]
    assert set(s5) == {"S5-without", "S5-with"}
    s7 = rep["s7"][R.MAIN_MONTH]
    assert s7["width_ratio_to_primary"]["v_N"] > 1.5
    assert s7["swapped_trends"]["v_N"]["interval"]["replicates"] == 200
    d = rep["descriptives"][R.MAIN_MONTH]["2"]
    assert d["draw_rate_all_selected_games"] == pytest.approx(0.32)
    assert d["draw_rate_games_with_positions"] == pytest.approx(0.34)
    dg = rep["diagnostics"][R.MAIN_MONTH]
    assert dg["flagged_bands"] == [3]
    g = dg["bands"]["3"]["groups"][0]
    assert g["B_P"] == 1.1 and g["se"] == 0.05 and g["shards"] == [44] and g["games"] == 15625
    assert g["date_first"].startswith("2025-09-22") and g["status"] == "ok"
    assert dg["bands"]["3"]["pooled_B_P"] == 1.05 and dg["bands"]["3"]["pooled_se"] == 0.01
    assert rep["diagnostics"][R.HOLDOUT_MONTH] is None
    assert rep["holdout_test_b"]["run"] is True


def test_cli_refuses_dirty_tree_unless_allowed(tree, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(SN, "class_games_per_band", _class_games)
    monkeypatch.setattr(R, "code_commit", lambda: {"commit": "1" * 40, "dirty": True})
    assert _build([], tree, tmp_path / "o") == 2
    assert "dirty" in capsys.readouterr().err
    assert not (tmp_path / "o" / "report.json").exists()
    assert _build(["--allow-dirty"], tree, tmp_path / "o") == 0
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["allow_dirty"] is True and rep["code_commit"]["dirty"] is True


def test_created_utc_fallbacks(monkeypatch):
    assert R.resolve_created_utc("2030-01-01T00:00:00+00:00") == "2030-01-01T00:00:00+00:00"
    monkeypatch.setattr(R, "commit_time", lambda: None)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    assert R.resolve_created_utc() == "1970-01-01T00:00:00+00:00"
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    with pytest.raises(RuntimeError, match="created_utc"):
        R.resolve_created_utc()


def test_cli_refuses_corrupt_batch(tree, tmp_path, clean, capsys):
    root = tmp_path / "repo"
    shutil.copytree(tree, root)
    bad = BS.fit_dir(root / "data" / "replicates", R.MAIN_MONTH, "S2") / BS.batch_name(3, 0, 199)
    bad.chmod(0o644)
    bad.write_bytes(b"not a parquet file")
    assert _build([], root, tmp_path / "o") == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "S2 band 3" in err


def test_cli_refuses_incomplete_primary(tree, tmp_path, clean):
    root = tmp_path / "repo"
    shutil.copytree(tree, root)
    fd = BS.fit_dir(root / "data" / "replicates", R.HOLDOUT_MONTH, "primary")
    (fd / BS.batch_name(5, 500, 999)).unlink()
    (fd / BS.point_name(2)).unlink()
    for p in fd.glob("band2-*.parquet"):
        p.unlink()
    assert _build([], root, tmp_path / "o") == 2
    assert not (tmp_path / "o" / "report.json").exists()
    assert _build(["--allow-incomplete"], root, tmp_path / "o") == 0
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["complete"] is False and rep["allow_incomplete"] is True
    assert sorted(x["band"] for x in rep["incomplete_primary_sets"]) == [2, 5]
    band = rep["primary"][R.HOLDOUT_MONTH]["bands"]["5"]
    assert band["quantities"]["v_N"]["interval"]["available"] is False
    assert rep["primary"][R.HOLDOUT_MONTH]["bands"]["2"]["status"] == "missing"
    # trends and tests both computed from the available bands, both flagged
    tr = rep["primary"][R.HOLDOUT_MONTH]["trends"]["v_N"]
    assert rep["primary"][R.HOLDOUT_MONTH]["bands_missing"] == [2]
    assert rep["tests"][R.HOLDOUT_MONTH]["bands_missing"] == [2]
    assert tr["bands_dropped"] == {"2": "missing", "3": "point value not finite"}
    assert 5 in tr["bands_used"] and not tr["available"]  # 500 missing replicates
    assert rep["tests"][R.HOLDOUT_MONTH]["H1b"]["quantities"]["v_N"]["A"]["slope"] == \
        pytest.approx(tr["point"])


def test_holdout_short_band_blocks_b(tree, tmp_path, clean):
    root = tmp_path / "repo"
    shutil.copytree(tree, root)
    (root / "manifests" / f"{R.HOLDOUT_MONTH}.jsonl").write_text(
        _manifest(R.HOLDOUT_MONTH, games6=100_000))
    rep, _ = R.build_report(root, created_utc="x")
    assert rep["holdout_test_b"]["run"] is False
    vn = rep["replication"]["H1b"]["quantities"]["v_N"]
    assert vn["tests"] == ["A"]
    assert any("only test A can replicate (spec 7.5)" in n for n in vn["notes"])


def test_cli_refuses_dirty_point_file_unless_allowed(tree, tmp_path, clean, capsys):
    root = tmp_path / "repo"
    shutil.copytree(tree, root)
    path = BS.fit_dir(root / "data" / "replicates", R.MAIN_MONTH, "S2") / BS.point_name(4)
    doc = json.loads(path.read_text())
    doc["code"] = {"commit": "2" * 40, "dirty": True}
    path.chmod(0o644)
    path.write_text(json.dumps(doc))
    path2 = BS.fit_dir(root / "data" / "replicates", R.HOLDOUT_MONTH, "S7") / BS.point_name(7)
    doc2 = json.loads(path2.read_text())
    del doc2["code"]  # unknown: not exactly false
    path2.chmod(0o644)
    path2.write_text(json.dumps(doc2))
    assert _build([], root, tmp_path / "o") == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "2025-09 S2 band 4" in err and "2024-09 S7 band 7" in err
    assert _build(["--allow-dirty"], root, tmp_path / "o") == 2  # the tree flag is not enough
    capsys.readouterr()
    assert _build(["--allow-dirty-points"], root, tmp_path / "o") == 0
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["allow_dirty_points"] is True and rep["allow_dirty"] is False
    got = {(d["month"], d["fit_id"], d["band"]) for d in rep["dirty_point_files"]}
    assert got == {(R.MAIN_MONTH, "S2", 4), (R.HOLDOUT_MONTH, "S7", 7)}

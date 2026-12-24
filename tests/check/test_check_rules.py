"""Decision rules of spec 6.2, 6.4 and 7 on synthetic replicate sets."""

import math

import numpy as np
import pytest

from piecevalue_check import rules as R
from piecevalue_check.quantities import QUANTITY_NAMES

RATINGS = {b: 900 + 200 * b for b in range(7)} | {7: 2350}
TESTED = [q for h in R.HYPOTHESES.values() for q in h]


def make_band(b, points, n=1000, sd=0.05, seed=0, failed=None, sparse=None, reps=None,
              expected=None):
    """A band input: replicates = point + N(0, sd), or given ``reps``."""
    rng = np.random.default_rng(seed * 100 + b)
    rp = {}
    for q, v in points.items():
        rp[q] = reps[q] if reps and q in reps else v + rng.normal(0, sd, n)
    nn = len(next(iter(rp.values())))
    band = {"point": dict(points), "replicates": rp,
            "failed": np.zeros(nn, bool) if failed is None else np.asarray(failed),
            "sparse": sparse or {}, "rating": RATINGS[b]}
    if expected is not None:
        band["expected"] = expected
    return band


def linear_fit(slopes=None, base=1.0, n=1000, sd=0.05, seed=0, sparse_by_band=None,
               bands=range(8)):
    """Every quantity q = base + slope_q * m_b in band b."""
    slopes = slopes or {}
    fit = {}
    for b in bands:
        m = R.m_of(RATINGS[b])
        pts = {q: base + slopes.get(q, 0.0) * m for q in QUANTITY_NAMES}
        fit[b] = make_band(b, pts, n=n, sd=sd, seed=seed,
                           sparse=(sparse_by_band or {}).get(b))
    return fit


# ---------------------------------------------------------------------------
# Intervals, p, Holm

def test_percentile_interval_linear_and_failures():
    v = np.arange(1000, dtype=float)
    iv = R.percentile_interval(v - 500, np.zeros(1000, bool))
    assert iv["lo"] == pytest.approx(np.percentile(v - 500, 2.5))
    iv = R.percentile_interval(v, np.zeros(1000, bool))
    assert iv["available"] and iv["lo"] == pytest.approx(np.percentile(v, 2.5))
    assert iv["hi"] == pytest.approx(np.percentile(v, 97.5)) and iv["excludes_zero"] is True
    assert R.percentile_interval(v - 500, np.zeros(1000, bool))["excludes_zero"] is False
    f = np.zeros(1000, bool)
    f[:10] = True                                    # exactly 1%: still available
    iv = R.percentile_interval(v + 1, f)
    assert iv["available"] and iv["failed"] == 10
    assert iv["lo"] == pytest.approx(np.percentile(v[10:] + 1, 2.5)) and iv["excludes_zero"]
    f[10] = True                                     # 1.1%: unavailable
    iv = R.percentile_interval(v + 1, f)
    assert not iv["available"] and math.isnan(iv["lo"]) and not iv["excludes_zero"]
    v2 = v + 1
    v2[:11] = np.nan                                 # non-finite values fail too
    assert not R.percentile_interval(v2, np.zeros(1000, bool))["available"]
    iv = R.percentile_interval(v[:995] + 1, np.zeros(995, bool), expected=1000)
    assert iv["available"] and not iv["complete"] and iv["failed"] == 5
    iv = R.percentile_interval(v[:980] + 1, np.zeros(980, bool), expected=1000)
    assert not iv["available"]


def test_bootstrap_p_with_exact_zeros():
    assert R.bootstrap_p(np.array([1.0, 2, 3, 4])) == 0.0
    assert R.bootstrap_p(np.array([-1.0, 1, 2, 3])) == pytest.approx(0.5)
    # a zero counts on both sides: min(2, 4) / 4 * 2 = 1
    assert R.bootstrap_p(np.array([0.0, -1, 1, 2])) == pytest.approx(1.0)
    assert R.bootstrap_p(np.array([0.0, 1, 2, 3])) == pytest.approx(0.5)
    assert R.bootstrap_p(np.array([0.0, 0.0])) == 1.0          # capped
    assert R.bootstrap_p(np.array([-1.0, 1, 2, 3]), np.array([1, 0, 0, 0], bool)) == 0.0
    assert math.isnan(R.bootstrap_p(np.array([1.0]), np.array([True])))


def test_holm_ordering_and_monotonicity():
    p = [0.04, 0.01, 0.03, 0.2]
    adj = R.holm(p)
    # sorted 0.01, 0.03, 0.04, 0.2 -> 0.04, 0.09, 0.09 (max with 0.08), 0.2
    assert adj == pytest.approx([0.09, 0.04, 0.09, 0.2])
    order = np.argsort(p)
    assert np.all(np.diff(np.array(adj)[order]) >= 0)
    assert R.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert R.holm([float("nan"), 0.01]) == pytest.approx([1.0, 0.02])


# ---------------------------------------------------------------------------
# Trend

def test_trend_recovers_slope_and_p():
    fit = linear_fit({"v_N": 0.5})
    t = R.trend(fit, "v_N")
    assert t["available"] and t["status"] == "ok"
    assert t["point"] == pytest.approx(0.5)
    assert t["interval"]["excludes_zero"] and t["p"] == 0.0
    assert t["bands_used"] == list(range(8)) and t["bands_dropped"] == {}
    # weights 1 / var ddof 1
    v, _f = R.replicate_values(fit[3], "v_N")
    assert t["weights"]["3"] == pytest.approx(1 / np.var(v, ddof=1))


def test_trend_wls_matches_numpy_and_replicate_pairing():
    fit = linear_fit({"v_N": 0.3}, n=50, sd=0.1, seed=3)
    for b in fit:
        fit[b]["point"]["v_N"] += 0.01 * b ** 2
    t = R.trend(fit, "v_N")
    x = np.array([R.m_of(RATINGS[b]) for b in range(8)])
    y = np.array([fit[b]["point"]["v_N"] for b in range(8)])
    w = np.array([1 / np.var(fit[b]["replicates"]["v_N"], ddof=1) for b in range(8)])
    X = np.column_stack([np.ones(8), x]) * np.sqrt(w)[:, None]
    beta = np.linalg.lstsq(X, y * np.sqrt(w), rcond=None)[0]
    assert t["point"] == pytest.approx(beta[1])
    r = 7                                                # replicate slope r
    yr = np.array([fit[b]["replicates"]["v_N"][r] for b in range(8)])
    br = np.linalg.lstsq(X, yr * np.sqrt(w), rcond=None)[0][1]
    slopes = []
    for k in range(50):
        yk = np.array([fit[b]["replicates"]["v_N"][k] for b in range(8)])
        slopes.append(np.linalg.lstsq(X, yk * np.sqrt(w), rcond=None)[0][1])
    assert br == pytest.approx(slopes[r])
    assert t["interval"]["lo"] == pytest.approx(np.percentile(slopes, 2.5))


def test_trend_drops_insufficient_and_nonfinite_but_keeps_unavailable_interval():
    sp = {2: {"bishop_pair": False}, 4: {"bishop_pair": {"sufficient": False}}}
    fit = linear_fit({"imb_bishop_pair": 0.2}, sparse_by_band=sp)
    fit[5]["point"]["imb_bishop_pair"] = float("nan")
    f = np.zeros(1000, bool)
    f[:50] = True                                       # band 6 interval unavailable
    fit[6]["failed"] = f
    t = R.trend(fit, "imb_bishop_pair")
    assert t["bands_used"] == [0, 1, 3, 6, 7]
    assert t["bands_dropped"] == {"2": "insufficient data", "4": "insufficient data",
                                  "5": "point not finite"}
    # the trend of a quantity without a pattern ignores the sparse status
    assert R.trend(fit, "v_N")["bands_used"] == [0, 1, 2, 3, 4, 5, 6, 7]
    # band 6 stays in, and its 5% failures make the slope interval unavailable
    assert not t["available"] and t["status"] == "interval unavailable"
    assert t["interval"]["failed"] == 50 and math.isfinite(t["point"])


def test_trend_too_few_bands_and_missing():
    fit = linear_fit({"v_N": 0.5}, bands=[0, 1])
    t = R.trend(fit, "v_N", expected_bands=range(8))
    assert not t["available"] and t["status"] == "too few bands"
    assert t["bands_dropped"]["5"] == "missing" and math.isnan(t["point"])
    fit3 = linear_fit({"v_N": 0.5}, bands=[0, 1, 2])
    assert R.trend(fit3, "v_N", range(8))["status"] == "ok"
    st = R.trend(fit3, "v_N", range(8), required_bands=[0, 1, 2, 5])
    assert st["status"] == "required band not usable" and math.isnan(st["point"])
    assert R.trend(fit3, "v_N", range(8), required_bands=[0, 1, 2])["status"] == "ok"


def test_trend_zero_variance_unavailable():
    fit = linear_fit({"v_N": 0.5})
    fit[3]["replicates"]["v_N"] = np.full(1000, fit[3]["point"]["v_N"])
    t = R.trend(fit, "v_N")
    assert not t["available"] and t["status"] == "variance zero or not finite"
    assert math.isnan(t["point"])


def test_slope_replicate_fails_if_any_band_fails():
    fit = linear_fit({"v_N": 0.5})
    for b in range(8):                     # 1 failure per band, disjoint: 8 slope failures
        f = np.zeros(1000, bool)
        f[b] = True
        fit[b]["failed"] = f
    t = R.trend(fit, "v_N")
    assert t["interval"]["failed"] == 8 and t["available"]
    fit[7]["failed"] = np.r_[np.zeros(995, bool), np.ones(5, bool)]   # 7 others + 5 = 12
    t = R.trend(fit, "v_N")
    assert t["interval"]["failed"] == 12 and not t["available"]


# ---------------------------------------------------------------------------
# Differences

def test_difference_paired_and_not_run():
    fit = linear_fit({"v_R": 0.5})
    d = R.difference(fit, "v_R")
    assert d["run"] and d["point"] == pytest.approx(0.5)
    v6 = fit[6]["replicates"]["v_R"]
    v1 = fit[1]["replicates"]["v_R"]
    assert d["interval"]["lo"] == pytest.approx(np.percentile(v6 - v1, 2.5))
    sp = linear_fit(sparse_by_band={6: {"exchange": False}})
    d = R.difference(sp, "imb_exchange")
    assert not d["run"] and "insufficient" in d["reason"]
    assert R.difference(sp, "dep_exchange")["run"] is False
    assert R.difference(sp, "v_R")["run"]
    fit[1]["point"]["v_R"] = float("inf")
    assert not R.difference(fit, "v_R")["run"]
    del fit[6]
    assert "missing" in R.difference(fit, "v_N")["reason"]


def test_difference_failures_rule():
    fit = linear_fit({"v_R": 0.5})
    f1 = np.zeros(1000, bool)
    f1[:6] = True
    f6 = np.zeros(1000, bool)
    f6[3:9] = True                              # union 9 -> available
    fit[1]["failed"], fit[6]["failed"] = f1, f6
    assert R.difference(fit, "v_R")["interval"]["available"]
    f6[3:12] = True                             # union 12 -> unavailable
    d = R.difference(fit, "v_R")
    assert d["run"] and not d["interval"]["available"] and d["interval"]["failed"] == 12


# ---------------------------------------------------------------------------
# Per-band summary

def test_band_summary_failures_and_insufficient():
    fit = linear_fit(sparse_by_band={0: {"queen_vs_rooks": False}})
    b = fit[0]
    b["replicates"]["v_N"] = b["replicates"]["v_N"].copy()
    b["replicates"]["v_N"][:3] = np.nan
    f = np.zeros(1000, bool)
    f[500:508] = True
    b["failed"] = f
    s = R.band_summary(b)
    q = s["quantities"]["v_N"]
    assert q["failures"]["nan"] == 3 and q["failures"]["replicate_failed"] == 8
    assert q["interval"]["failed"] == 11 and not q["interval"]["available"]
    assert s["quantities"]["B_P"]["interval"]["available"]
    assert s["quantities"]["imb_queen_vs_rooks"]["insufficient_data"]
    assert s["quantities"]["dep_queen_vs_rooks"]["insufficient_data"]
    assert not s["quantities"]["imb_exchange"]["insufficient_data"]
    assert s["sparse"]["queen_vs_rooks"] == {"sufficient": False}


# ---------------------------------------------------------------------------
# Tests A and B, labels, conflicts, hypothesis status

def _fake_trend(slope, lo, hi, p, available=True):
    iv = {"available": available, "lo": lo, "hi": hi,
          "excludes_zero": bool(available and (lo > 0 or hi < 0))}
    return {"available": available, "point": slope, "interval": iv, "p": p,
            "status": "ok" if available else "too few bands"}


def _fake_diff(d, lo, hi, run=True):
    iv = {"available": True, "lo": lo, "hi": hi, "excludes_zero": lo > 0 or hi < 0}
    return {"run": run, "reason": None if run else "band 1: insufficient data",
            "point": d, "interval": iv}


def test_test_a_holm_and_interval():
    names = ["a", "b", "c", "d"]
    trends = {"a": _fake_trend(0.1, 0.01, 0.2, 0.01),      # adj 0.04 -> pass
              "b": _fake_trend(0.1, 0.01, 0.2, 0.02),      # adj 0.06 -> fail by p
              "c": _fake_trend(0.1, -0.01, 0.2, 0.001),    # interval incl. 0 -> fail
              "d": _fake_trend(NaN := float("nan"), NaN, NaN, NaN, available=False)}
    a = R.test_a_block(trends, names)
    assert a["d"]["p_holm_input"] == 1.0 and not a["d"]["passed"] and a["d"]["note"]
    assert a["c"]["p_holm"] == pytest.approx(0.004)
    assert a["a"]["p_holm"] == pytest.approx(0.03) and a["a"]["passed"]
    assert a["b"]["p_holm"] == pytest.approx(0.04) and a["b"]["passed"]
    assert not a["c"]["passed"] and a["c"]["sign"] == 1
    trends["b"]["p"] = 0.03                                 # adj max(0.03, 0.06) -> fail
    a = R.test_a_block(trends, names)
    assert a["b"]["p_holm"] == pytest.approx(0.06) and not a["b"]["passed"]
    # an unavailable slope with a small p still enters Holm as 1
    trends["d"] = _fake_trend(0.5, NaN, NaN, 0.0, available=False)
    assert R.test_a_block(trends, names)["d"]["p_holm_input"] == 1.0


def test_test_b_threshold_interval_and_not_run():
    assert R.test_b(_fake_diff(0.3, 0.1, 0.5))["passed"]
    b = R.test_b(_fake_diff(0.25, 0.1, 0.4))                # not larger than 0.25
    assert not b["material"] and not b["passed"]
    b = R.test_b(_fake_diff(-0.4, -0.8, 0.02))              # interval includes zero
    assert b["material"] and not b["passed"] and b["sign"] == -1
    b = R.test_b(_fake_diff(0.4, 0.1, 0.6, run=False))
    assert not b["run"] and not b["passed"] and b["sign"] == 0 and b["reason"]
    b = R.test_b(_fake_diff(0.4, 0.1, 0.6), not_run_reason="holdout: short")
    assert not b["run"] and b["reason"] == "holdout: short"


def test_combine_labels_conflict_sign():
    a_pass = {"passed": True, "sign": 1}
    a_fail = {"passed": False, "sign": -1}
    b_pass_neg = {"passed": True, "sign": -1}
    b_fail = {"passed": False, "sign": 1}
    c = R.combine(a_pass, b_fail)
    assert c["effect"] and c["label"] == "statistically supported" and c["sign"] == 1
    c = R.combine(a_fail, b_pass_neg)
    assert c["label"] == "materially supported" and c["sign"] == -1 and not c["conflict"]
    c = R.combine(a_pass, b_pass_neg)
    assert c["conflict"] and c["sign"] == 1 and c["label"] == "materially supported"
    c = R.combine(a_fail, b_fail)
    assert not c["effect"] and c["label"] is None and c["sign"] == 0


def test_tests_for_month_status():
    fit = R.apply_fit(linear_fit({"v_N": 0.5}), quantities=QUANTITY_NAMES)
    t = R.tests_for_month(fit)
    assert t["H1b"]["status"] == "supported" and t["H2"]["status"] == "not supported"
    q = t["H1b"]["quantities"]["v_N"]
    assert q["A"]["passed"] and q["B"]["passed"] and q["label"] == "materially supported"
    assert not t["H1b"]["quantities"]["v_B"]["effect"]


# ---------------------------------------------------------------------------
# Replication, holdout rule, headlines

def _q(a_pass, a_sign, b_pass, b_sign, b_run=True, b_reason=None):
    return {"A": {"passed": a_pass, "sign": a_sign, "slope": 0.1 * a_sign},
            "B": {"passed": b_pass, "sign": b_sign, "run": b_run, "reason": b_reason,
                  "difference": 0.3 * b_sign},
            "effect": a_pass or b_pass}


def _tests(spec):
    out = {}
    for h, names in R.HYPOTHESES.items():
        out[h] = {"quantities": {q: spec.get(q, _q(False, 0, False, 0)) for q in names}}
    return out


def test_replication_same_sign_different_sign_different_test():
    main = _tests({"v_N": _q(True, 1, False, 0), "v_B": _q(True, 1, False, 0),
                   "v_R": _q(True, 1, False, 0), "v_Q": _q(True, 1, True, 1)})
    hold = _tests({"v_N": _q(True, 1, False, 0), "v_B": _q(True, -1, False, 0),
                   "v_R": _q(False, 1, True, 1), "v_Q": _q(True, 1, True, 1)})
    ok = {"run": True, "reason": None, "note": None}
    rep = R.replication(main, hold, ok)
    qs = rep["H1b"]["quantities"]
    assert qs["v_N"]["replicated"] and qs["v_N"]["tests"] == ["A"]
    assert not qs["v_B"]["replicated"]                       # different sign
    assert not qs["v_R"]["replicated"]                       # different test
    assert qs["v_Q"]["tests"] == ["A", "B"]
    assert rep["H1b"]["headline"] == "supported and replicated"
    assert rep["H2"]["headline"] == "not supported"
    main2 = _tests({"imb_exchange": _q(True, 1, False, 0)})
    rep2 = R.replication(main2, _tests({}), ok)
    assert rep2["H2"]["headline"] == "supported in the main month, not replicated"
    assert R.headlines(rep2) == {"H1b": "not supported",
                                 "H2": "supported in the main month, not replicated"}


def test_holdout_half_quota_rule():
    assert R.holdout_test_b({1: 125_000, 6: 250_000})["run"]
    blk = R.holdout_test_b({1: 124_999, 6: 250_000})
    assert not blk["run"] and "1000-1199" in blk["reason"] and blk["note"]
    assert not R.holdout_test_b({1: 250_000, 6: 100})["run"]
    # end to end: holdout B not run, so only A can replicate
    prim = {"2025-09": linear_fit({"v_N": 0.5}), "2024-09": linear_fit({"v_N": 0.5}, seed=1)}
    out = R.run_all(prim, "2025-09", "2024-09", {1: 100_000, 6: 250_000})
    tb = out["tests"]["2024-09"]["H1b"]["quantities"]["v_N"]["B"]
    assert not tb["run"] and not tb["passed"] and tb["reason"].startswith("holdout")
    assert out["tests"]["2025-09"]["H1b"]["quantities"]["v_N"]["B"]["passed"]
    rq = out["replication"]["H1b"]["quantities"]["v_N"]
    assert rq["tests"] == ["A"] and rq["notes"] and "only test A" in rq["notes"][0]
    assert out["holdout_test_b"]["run"] is False
    # per-quantity insufficient in the holdout
    sp = {6: {"exchange": False}}
    prim["2024-09"] = linear_fit({"imb_exchange": 0.5}, seed=1, sparse_by_band=sp)
    prim["2025-09"] = linear_fit({"imb_exchange": 0.5})
    out = R.run_all(prim, "2025-09", "2024-09", {1: 250_000, 6: 250_000})
    rq = out["replication"]["H2"]["quantities"]["imb_exchange"]
    assert rq["tests"] == ["A"] and "insufficient" in rq["notes"][0]


# ---------------------------------------------------------------------------
# Robustness

def _rep_for(q, tests):
    rep = {h: {"quantities": {n: {"replicated": False, "tests": []} for n in names}}
           for h, names in R.HYPOTHESES.items()}
    h = "H1b" if q.startswith("v_") else "H2"
    rep[h]["quantities"][q] = {"replicated": True, "tests": tests}
    return rep


def _main_tests(q, slope_sign=1, diff_sign=1):
    t = _tests({q: _q(True, slope_sign, True, diff_sign)})
    return t


def test_robust_same_sign():
    s2, s3 = linear_fit({"v_N": 0.5}), linear_fit({"v_N": 0.2}, seed=2)
    rb = R.robustness(_rep_for("v_N", ["A", "B"]), _main_tests("v_N"), s2, s3)
    assert rb["v_N"]["label"] == "robust"
    assert rb["v_N"]["by_test"]["A"]["statistics"]["S2"] == pytest.approx(0.5)
    assert rb["v_N"]["by_test"]["B"]["detail"] == {"S2": "same sign", "S3": "same sign"}
    assert list(rb) == ["v_N"]


def test_not_robust_reverse_and_remove():
    s2, s3 = linear_fit({"v_N": 0.5}), linear_fit({"v_N": -0.2})
    rb = R.robustness(_rep_for("v_N", ["A"]), _main_tests("v_N"), s2, s3)
    t = rb["v_N"]["by_test"]["A"]
    assert t["label"] == "not robust" and t["detail"]["S3"] == "reverses"
    assert t["sensitivities"] == ["S3"]
    # removes: the difference is exactly zero in S2; S3 cannot be computed
    s2 = linear_fit({})
    s3 = linear_fit({"v_N": 0.5}, sparse_by_band=None)
    s3[1]["point"]["v_N"] = float("nan")
    rb = R.robustness(_rep_for("v_N", ["B"]), _main_tests("v_N"), s2, s3)
    t = rb["v_N"]["by_test"]["B"]
    assert t["detail"] == {"S2": "removes", "S3": "not computable"}
    assert t["label"] == "not robust" and t["sensitivities"] == ["S2"]


def test_not_assessable_and_worse_label():
    sp = {6: {"bishop_pair": False}}
    s2 = linear_fit({"imb_bishop_pair": 0.5}, sparse_by_band=sp)
    s3 = linear_fit({"imb_bishop_pair": 0.5}, bands=[0, 1])  # slope: too few bands
    rb = R.robustness(_rep_for("imb_bishop_pair", ["A", "B"]),
                      _main_tests("imb_bishop_pair"), s2, s3)
    r = rb["imb_bishop_pair"]
    assert r["by_test"]["A"]["detail"] == {"S2": "same sign", "S3": "not computable"}
    assert r["by_test"]["A"]["label"] == "robustness not assessable"
    assert r["by_test"]["B"]["detail"]["S2"] == "not computable"     # band 6 insufficient
    assert r["label"] == "robustness not assessable"
    # A robust, B not robust -> not robust overall
    s2 = linear_fit({"v_N": 0.5})
    s3 = linear_fit({"v_N": 0.5})
    rb = R.robustness(_rep_for("v_N", ["A", "B"]), _main_tests("v_N", 1, -1), s2, s3)
    assert rb["v_N"]["by_test"]["A"]["label"] == "robust"
    assert rb["v_N"]["by_test"]["B"]["label"] == "not robust"
    assert rb["v_N"]["label"] == "not robust"
    # zero variance in a sensitivity band: the slope cannot be computed
    s3[2]["replicates"]["v_N"] = np.full(1000, 1.0)
    rb = R.robustness(_rep_for("v_N", ["A"]), _main_tests("v_N"), s2, s3)
    assert rb["v_N"]["label"] == "robustness not assessable"
    # an unavailable interval does not block
    s3 = linear_fit({"v_N": 0.5})
    s3[2]["failed"] = np.r_[np.ones(100, bool), np.zeros(900, bool)]
    rb = R.robustness(_rep_for("v_N", ["A"]), _main_tests("v_N"), s2, s3)
    assert rb["v_N"]["label"] == "robust"
    assert R.robustness(_rep_for("v_N", ["A"]), _main_tests("v_N"), s2, None)["v_N"][
        "label"] == "robustness not assessable"


# ---------------------------------------------------------------------------
# Ratios (7.8)

def test_ratios_trigger_and_holm():
    fit = R.apply_fit(linear_fit({"v_N": 0.5, "ratio_B_N": 0.3}))
    t = R.tests_for_month(fit)
    out = R.ratios_item8(fit, t)
    assert list(out) == ["v_N"]
    r = out["v_N"]
    assert r["ratios"]["ratio_B_N"]["moves"] and r["any_ratio_moves"]
    assert not r["pawn_value_only"] and not r["ratios"]["ratio_R_N"]["moves"]
    assert r["ratios"]["ratio_B_N"]["difference"] == pytest.approx(0.3)
    # Holm over three ratios
    ps = [fit["trends"][q]["p"] for q in R.RATIOS]
    assert [r["ratios"][q]["test_a"]["p_holm"] for q in R.RATIOS] == pytest.approx(R.holm(ps))
    # no H1b effect -> nothing produced
    fit0 = R.apply_fit(linear_fit({"ratio_B_N": 0.3}))
    assert R.ratios_item8(fit0, R.tests_for_month(fit0)) == {}
    # H1b effect, no ratio moves -> pawn's value only
    fit1 = R.apply_fit(linear_fit({"v_R": 0.5}))
    o1 = R.ratios_item8(fit1, R.tests_for_month(fit1))
    assert o1["v_R"]["pawn_value_only"] and not o1["v_R"]["any_ratio_moves"]


def test_ratio_holm_threshold():
    trends = {"ratio_B_N": _fake_trend(0.1, 0.01, 0.2, 0.02),
              "ratio_R_N": _fake_trend(0.1, 0.01, 0.2, 0.02),
              "ratio_Q_N": _fake_trend(0.1, 0.01, 0.2, 0.5)}
    a = R.test_a_block(trends, R.RATIOS)
    assert a["ratio_B_N"]["p_holm"] == pytest.approx(0.06) and not a["ratio_B_N"]["passed"]


# ---------------------------------------------------------------------------
# S7

def test_s7_swap_and_width_ratio():
    prim = linear_fit({"v_N": 0.5}, sd=0.05)
    s7 = make_band(7, prim[7]["point"], n=200, sd=0.1, seed=9)
    out = R.s7_block(prim, s7)
    assert out["band"] == 7
    wr = out["width_ratio_to_primary"]["v_N"]
    ps = prim[7]["replicates"]["v_N"]
    ss = s7["replicates"]["v_N"]
    w_p = np.subtract(*np.percentile(ps, [97.5, 2.5]))
    w_s = np.subtract(*np.percentile(ss, [97.5, 2.5]))
    assert wr == pytest.approx(w_s / w_p)
    st = out["swapped_trends"]["v_N"]
    assert set(out["swapped_trends"]) == set(TESTED)
    # by hand: primary weights from all 1000 replicates, replicates 0..199
    t_prim = R.trend(prim, "v_N")
    x = np.array([R.m_of(RATINGS[b]) for b in range(8)])
    w = np.array([t_prim["weights"][str(b)] for b in range(8)])
    assert st["weights"] == t_prim["weights"] and st["point"] == pytest.approx(t_prim["point"])
    xbar = (w * x).sum() / w.sum()
    cc = w * (x - xbar) / (w * (x - xbar) ** 2).sum()
    Y = np.column_stack([prim[b]["replicates"]["v_N"][:200] for b in range(7)] + [ss])
    slopes = Y @ cc
    assert st["interval"]["replicates"] == 200
    assert st["interval"]["lo"] == pytest.approx(np.percentile(slopes, 2.5))
    assert st["p"] == R.bootstrap_p(slopes)
    # S7 failures over 1% of 200 make the swapped interval unavailable
    s7["failed"] = np.r_[np.ones(3, bool), np.zeros(197, bool)]
    assert not R.s7_block(prim, s7)["swapped_trends"]["v_N"]["available"]
    # S7 interval unavailable -> width ratio NaN
    assert math.isnan(R.s7_block(prim, s7)["width_ratio_to_primary"]["v_N"])


# ---------------------------------------------------------------------------
# Generic application, settings, end to end

def test_generic_sensitivity_fit():
    s6 = {7: linear_fit(bands=[7])[7]}
    out = R.apply_fit(s6)
    assert list(out["bands"]) == ["7"] and out["bands_missing"] == []
    assert out["trends"]["v_N"]["status"] == "too few bands"
    assert not out["differences"]["v_N"]["run"]
    out8 = R.apply_fit(s6, expected_bands=range(8))
    assert out8["bands_missing"] == [0, 1, 2, 3, 4, 5, 6]


def test_compare_settings():
    rules = R.expected_rules() | {"item10": {"min_trend_bands": 3}, "test_a": "text"}
    assert R.compare_settings(rules) == []
    bad = dict(rules, alpha=0.1, percentiles=[5, 95], hypotheses={"H1b": ["v_N"]})
    bad["item10"] = {"min_trend_bands": 2}
    keys = {d["key"] for d in R.compare_settings(bad)}
    assert keys == {"alpha", "percentiles", "hypotheses", "item10.min_trend_bands"}
    del bad["quota"]
    assert "quota" in {d["key"] for d in R.compare_settings(bad)}


def test_run_all_structure():
    prim = {"2025-09": linear_fit({"v_N": 0.5, "imb_bishop_pair": 0.4}),
            "2024-09": linear_fit({"v_N": 0.5, "imb_bishop_pair": -0.4}, seed=1)}
    sens = {"S2": {"2025-09": linear_fit({"v_N": 0.3, "imb_bishop_pair": 0.3}, seed=2)},
            "S3": {"2025-09": linear_fit({"v_N": 0.3}, seed=3)}}
    s7 = {m: make_band(7, prim[m][7]["point"], n=200, seed=4) for m in prim}
    out = R.run_all(prim, "2025-09", "2024-09", {1: 250_000, 6: 250_000}, sens, s7)
    assert set(out) == {"primary", "tests", "replication", "headlines", "holdout_test_b",
                        "robustness", "ratios_item8", "s7", "sensitivities"}
    assert out["headlines"] == {"H1b": "supported and replicated",
                                "H2": "supported in the main month, not replicated"}
    assert list(out["robustness"]) == ["v_N"]
    assert out["robustness"]["v_N"]["label"] == "robust"
    assert set(out["ratios_item8"]) == {"2025-09", "2024-09"}
    assert set(out["s7"]) == {"2025-09", "2024-09"}
    assert set(out["primary"]["2025-09"]["bands"]) == {str(b) for b in range(8)}
    assert out["sensitivities"]["S2"]["2025-09"]["trends"]["v_N"]["point"] == \
        pytest.approx(0.3)
    assert out["tests"]["2024-09"]["H2"]["quantities"]["imb_bishop_pair"]["sign"] == -1


def test_robustness_insufficient_band_in_s3_both_readings():
    q = "imb_bishop_pair"
    main = R.apply_fit(linear_fit({q: 0.5}))
    s2 = linear_fit({q: 0.4}, seed=2)
    s3 = linear_fit({q: 0.4}, seed=3, sparse_by_band={4: {"bishop_pair": False}})
    rb = R.robustness(_rep_for(q, ["A"]), _main_tests(q), s2, s3,
                      main_trends=main["trends"])[q]
    t = rb["by_test"]["A"]
    assert t["label"] == "robust" and t["detail"]["S3"] == "same sign"
    assert t["statistics"]["S3"] == pytest.approx(0.4)
    assert t["label_strict"] == "robustness not assessable"
    assert t["detail_strict"] == {"S2": "same sign", "S3": "not computable"}
    assert t["sensitivities_strict"] == ["S3"] and t["readings_differ"]
    assert rb["label"] == "robust" and rb["label_strict"] == "robustness not assessable"
    assert rb["readings_differ"]
    # band 4 not used by the main-month slope either: the readings agree
    main4 = R.apply_fit(linear_fit({q: 0.5}, sparse_by_band={4: {"bishop_pair": False}}))
    rb = R.robustness(_rep_for(q, ["A"]), _main_tests(q), s2, s3,
                      main_trends=main4["trends"])[q]
    assert rb["label"] == rb["label_strict"] == "robust" and not rb["readings_differ"]
    # test B under both readings: band 1 insufficient in S3
    s3b = linear_fit({q: 0.4}, seed=3, sparse_by_band={1: {"bishop_pair": False}})
    rb = R.robustness(_rep_for(q, ["B"]), _main_tests(q), s2, s3b,
                      main_trends=main["trends"])[q]
    assert rb["label"] == rb["label_strict"] == "robustness not assessable"
    # end to end, run_all passes the main-month primary trends
    prim = {"2025-09": linear_fit({q: 0.5}), "2024-09": linear_fit({q: 0.5}, seed=1)}
    out = R.run_all(prim, "2025-09", "2024-09", {1: 250_000, 6: 250_000},
                    {"S2": {"2025-09": s2}, "S3": {"2025-09": s3}})
    assert out["robustness"][q]["by_test"]["A"]["readings_differ"]
    assert out["robustness"][q]["by_test"]["B"]["label_strict"] == "robust"


def test_robustness_flat_slope_removes():
    q = "v_N"
    s2 = linear_fit({}, seed=2)                    # flat: points all exactly 1.0
    s3 = linear_fit({q: 0.4}, seed=3)
    slope = R.trend(s2, q)["point"]
    assert abs(slope) < 1e-12
    rb = R.robustness(_rep_for(q, ["A"]), _main_tests(q), s2, s3)[q]
    assert rb["by_test"]["A"]["detail"]["S2"] == "removes"
    assert rb["label"] == "not robust" and rb["by_test"]["A"]["sensitivities"] == ["S2"]
    assert rb["label_strict"] == "not robust"
    assert R._compare(2e-12, 1) == "same sign" and R._compare(-5e-13, 1) == "removes"

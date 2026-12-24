"""The decision rules of spec 6.2, 6.4 and 7 (with Changes items 7, 8 and 10),
recomputed as pure functions on arrays. No file I/O.

Inputs
------
A *fit* for one month is a mapping ``band (int 0..7) -> band input``. A band
input is a mapping with:

- ``point``: mapping quantity name -> float (NaN allowed);
- ``replicates``: mapping quantity name -> 1-D array (a pandas DataFrame with
  quantity columns works), replicate r at position r;
- ``failed``: boolean array, one entry per replicate (not converged or error);
- ``sparse``: mapping pattern -> bool (sufficient) or -> {"sufficient": bool};
  a missing pattern counts as sufficient;
- ``rating``: the band rating (mean of both players' ratings, spec 3); the
  trend regressor is m = (rating - 1500) / 1000;
- optional ``expected``: the number of replicates expected (missing ones count
  as failed); optional ``point_converged`` (default True).

Outputs are nested dicts whose keys follow ``reports/report.json``
(``primary[month].trends / differences / bands``, ``tests``, ``replication``,
``headlines``, ``holdout_test_b``, ``robustness``, ``ratios_item8``, ``s7``,
``sensitivities``). Band keys in outputs are strings, as in JSON. Free-text
fields (notes, reasons, details) are the checker's wording and are not meant to
be compared as text.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from .design import PATTERNS
from .quantities import QUANTITY_NAMES

# ---------------------------------------------------------------------------
# Rule constants, hard-coded from the spec (not read from report.json).

ALPHA = 0.05                       # 7.1, Holm-adjusted
MATERIAL_THRESHOLD = 0.25          # 7.2, pawns
FAIL_SHARE_MAX = 0.01              # 6.4, "more than 1%" -> unavailable
MIN_TREND_BANDS = 3                # item 10
VARIANCE_DDOF = 1                  # item 10
TEST_B_BANDS = (1, 6)              # 1000-1199 and 2000-2199 (spec 3, 7.2)
QUOTA = 250_000                    # spec 3
HOLDOUT_HALF_QUOTA = QUOTA / 2     # 7.5: 125,000 games
PERCENTILES = (2.5, 97.5)          # 6.4
PERCENTILE_METHOD = "linear"       # numpy, Hyndman-Fan type 7
S7_SWAP_REPLICATES = 200           # item 8
S7_BAND = 7
HYPOTHESES = {
    "H1b": ("v_N", "v_B", "v_R", "v_Q"),
    "H2": ("imb_bishop_pair", "imb_exchange", "imb_minors_vs_rook", "imb_queen_vs_rooks"),
}
RATIOS = ("ratio_B_N", "ratio_R_N", "ratio_Q_N")
BAND_NAMES = {0: "800-999", 1: "1000-1199", 2: "1200-1399", 3: "1400-1599",
              4: "1600-1799", 5: "1800-1999", 6: "2000-2199", 7: "2200+"}

# Frozen wording (spec 7.3, 7.4, 7.6, items 7 and 10).
LABEL_MATERIAL = "materially supported"
LABEL_STATISTICAL = "statistically supported"
STATUS_SUPPORTED = "supported"
STATUS_NOT_SUPPORTED = "not supported"
HEADLINE_REPLICATED = "supported and replicated"
HEADLINE_NOT_REPLICATED = "supported in the main month, not replicated"
HEADLINE_NOT_SUPPORTED = "not supported"
ROBUST = "robust"
NOT_ROBUST = "not robust"
NOT_ASSESSABLE = "robustness not assessable"
_ROBUST_ORDER = {ROBUST: 0, NOT_ASSESSABLE: 1, NOT_ROBUST: 2}

# Pattern of each imbalance quantity (spec 6.1 sparse rule; item 7 inside sensitivities).
QUANTITY_PATTERN = {f"{pre}_{p}": p for p in PATTERNS for pre in ("imb", "dep")}

NAN = float("nan")


# ---------------------------------------------------------------------------
# Small helpers

def _sign(x: float) -> int:
    if x is None or not math.isfinite(x):
        return 0
    return int(np.sign(x))


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def m_of(rating: float) -> float:
    """Trend regressor of spec 6.2."""
    return (float(rating) - 1500.0) / 1000.0


def sufficient(band: Mapping, q: str) -> bool:
    """False if q is an imbalance quantity (imb_*, dep_*) whose pattern is
    insufficient in this band; every other quantity is always sufficient."""
    pat = QUANTITY_PATTERN.get(q)
    if pat is None:
        return True
    s = band.get("sparse", {}).get(pat, True)
    if isinstance(s, Mapping):
        s = s.get("sufficient", True)
    return bool(s)


def _point(band: Mapping, q: str) -> float:
    v = band.get("point", {}).get(q, NAN)
    return NAN if v is None else float(v)


def _n_total(band: Mapping, n: int | None = None) -> int:
    reps = len(np.asarray(band["failed"]))
    exp = band.get("expected")
    total = max(reps, int(exp)) if exp is not None else reps
    return total if n is None else n


def replicate_values(band: Mapping, q: str, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Replicate values of q and the per-quantity failed mask, length ``n``
    (default: the band's expected count, else its replicate count). A replicate
    fails for q if it failed (not converged / error), if its value is not
    finite, or if it is missing (beyond the replicates given)."""
    vals = np.asarray(band["replicates"][q], dtype=np.float64)
    fail = np.asarray(band["failed"], dtype=bool)
    if len(vals) != len(fail):
        raise ValueError("replicate values and failed mask differ in length")
    total = _n_total(band, n)
    out = np.full(total, np.nan)
    f = np.ones(total, dtype=bool)
    k = min(total, len(vals))
    out[:k] = vals[:k]
    f[:k] = fail[:k] | ~np.isfinite(vals[:k])
    return out, f


# ---------------------------------------------------------------------------
# Intervals and p-values

def percentile_interval(values, failed, expected: int | None = None) -> dict:
    """95% percentile interval over non-failed replicates (spec 6.4), keys as
    report.json intervals. ``failed`` includes non-finite values; ``expected``
    replicates beyond ``len(values)`` count as failed (missing). Unavailable if
    more than 1% failed or none is left."""
    values = np.asarray(values, dtype=np.float64)
    failed = np.asarray(failed, dtype=bool) | ~np.isfinite(values)
    n = len(values)
    total = max(n, int(expected)) if expected is not None else n
    missing = total - n
    ok = values[~failed]
    n_failed = int(failed.sum()) + missing
    share = n_failed / total if total else 1.0
    reason = None
    if total == 0 or len(ok) == 0:
        reason = "no replicates"
    elif share > FAIL_SHARE_MAX:
        reason = "more than 1% of replicates failed"
    if reason is None:
        lo, hi = (float(v) for v in np.percentile(ok, PERCENTILES, method=PERCENTILE_METHOD))
    else:
        lo = hi = NAN
    available = reason is None
    return {"available": available, "complete": missing == 0,
            "excludes_zero": bool(available and (lo > 0 or hi < 0)),
            "failed": n_failed, "hi": hi, "lo": lo, "replicates": total,
            "share_failed": float(share), "unavailable_reason": reason}


def bootstrap_p(values, failed=None) -> float:
    """Two-sided bootstrap p (spec 7.1): 2 x the smaller share of non-failed
    replicates on either side of zero, a replicate at exactly zero counted on
    both sides, capped at 1. NaN if no replicate is left."""
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values)
    if failed is not None:
        ok &= ~np.asarray(failed, dtype=bool)
    v = values[ok]
    if len(v) == 0:
        return NAN
    side = min(int((v <= 0).sum()), int((v >= 0).sum()))
    return float(min(1.0, 2.0 * side / len(v)))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values; NaN counts as 1."""
    p = np.array([1.0 if not _finite(x) else float(x) for x in pvalues])
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[idx]))
        adj[idx] = running
    return [float(x) for x in adj]


# ---------------------------------------------------------------------------
# Per-band summary (6.4)

def band_quantity(band: Mapping, q: str) -> dict:
    vals, f = replicate_values(band, q)
    rep_failed = np.asarray(band["failed"], dtype=bool)
    n = len(rep_failed)
    total = _n_total(band)
    vq = np.asarray(band["replicates"][q], dtype=np.float64)
    nan_count = int((~rep_failed & ~np.isfinite(vq)).sum())
    iv = percentile_interval(vals, f)
    return {
        "point": _point(band, q),
        "insufficient_data": not sufficient(band, q),
        "fit_failed": not bool(band.get("point_converged", True)),
        "interval": iv,
        "failures": {"failed": iv["failed"], "missing": total - n, "nan": nan_count,
                     "replicate_failed": int(rep_failed.sum()),
                     "replicates_expected": total, "share_failed": iv["share_failed"]},
    }


def band_summary(band: Mapping, quantities: Sequence[str] = QUANTITY_NAMES) -> dict:
    sparse = {}
    for pat in PATTERNS:
        s = band.get("sparse", {}).get(pat, True)
        sparse[pat] = {"sufficient": bool(s.get("sufficient", True) if isinstance(s, Mapping)
                                          else s)}
    return {"quantities": {q: band_quantity(band, q) for q in quantities}, "sparse": sparse}


# ---------------------------------------------------------------------------
# Trend (6.2, item 10)

def _usable(band: Mapping, q: str) -> str | None:
    if not sufficient(band, q):
        return "insufficient data"
    if not _finite(_point(band, q)):
        return "point not finite"
    return None


def trend(bands: Mapping[int, Mapping], q: str, expected_bands: Sequence[int] | None = None,
          weights_from: Mapping[int, Mapping] | None = None, n_replicates: int | None = None,
          required_bands: Sequence[int] | None = None) -> dict:
    """WLS slope of q on m over the usable bands, weights 1/var (ddof 1) of each
    band's non-failed replicates (from ``weights_from`` if given, else the same
    bands). Replicate slopes pair replicate r across the bands used, with fixed
    weights; a slope replicate fails if any band used fails in r. ``n_replicates``
    truncates (or pads as failed) every band to that many replicates.

    Bands left out: insufficient data, point not finite, or missing (in
    ``expected_bands`` but not given). With ``required_bands`` (strict
    robustness reading), a required band that is missing, insufficient or has
    a non-finite point makes the slope not computable."""
    expected = sorted(expected_bands) if expected_bands is not None else sorted(bands)
    dropped: dict[str, str] = {}
    used: list[int] = []
    for b in expected:
        if b not in bands:
            dropped[str(b)] = "missing"
            continue
        why = _usable(bands[b], q)
        if why:
            dropped[str(b)] = why
        else:
            used.append(b)
    res = {"available": False, "status": None, "point": NAN, "p": NAN,
           "interval": percentile_interval([], []), "bands_used": used,
           "bands_dropped": dropped, "weights": {}}
    if required_bands is not None and any(str(b) in dropped for b in required_bands):
        res["status"] = "required band not usable"
        return res
    if len(used) < MIN_TREND_BANDS:
        res["status"] = "too few bands"
        return res
    wsrc = weights_from if weights_from is not None else bands
    w = []
    for b in used:
        v, f = replicate_values(wsrc[b], q)
        ok = v[~f]
        var = float(np.var(ok, ddof=VARIANCE_DDOF)) if len(ok) > VARIANCE_DDOF else NAN
        w.append(1.0 / var if (math.isfinite(var) and var > 0) else NAN)
    w = np.array(w)
    res["weights"] = {str(b): float(x) for b, x in zip(used, w)}
    if not np.all(np.isfinite(w)):
        res["status"] = "variance zero or not finite"
        return res
    x = np.array([m_of(bands[b]["rating"]) for b in used])
    xbar = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xbar) ** 2)
    if not sxx > 0:
        res["status"] = "band ratings do not vary"
        return res
    c = w * (x - xbar) / sxx            # slope = sum_b c_b y_b
    y = np.array([_point(bands[b], q) for b in used])
    res["point"] = float(c @ y)
    if n_replicates is None:
        n_replicates = max(_n_total(bands[b]) for b in used)
    Y = np.empty((n_replicates, len(used)))
    F = np.empty((n_replicates, len(used)), dtype=bool)
    for j, b in enumerate(used):
        Y[:, j], F[:, j] = replicate_values(bands[b], q, n_replicates)
    sfail = F.any(axis=1)
    with np.errstate(invalid="ignore"):
        slopes = np.where(sfail, np.nan, np.nan_to_num(Y) @ c)
    res["interval"] = percentile_interval(slopes, sfail)
    res["p"] = bootstrap_p(slopes, sfail)
    res["available"] = bool(res["interval"]["available"])
    res["status"] = "ok" if res["available"] else "interval unavailable"
    return res


# ---------------------------------------------------------------------------
# Differences (7.2, item 10)

def difference(bands: Mapping[int, Mapping], q: str, hi: int = TEST_B_BANDS[1],
               lo: int = TEST_B_BANDS[0]) -> dict:
    """Band ``hi`` minus band ``lo``, replicates paired by r."""
    res = {"run": False, "reason": None, "point": NAN,
           "interval": percentile_interval([], [])}
    for b in (lo, hi):
        if b not in bands:
            res["reason"] = f"band {b} missing"
            return res
    for b in (lo, hi):
        why = _usable(bands[b], q)
        if why:
            res["reason"] = f"band {b}: {why}"
            return res
    n = max(_n_total(bands[lo]), _n_total(bands[hi]))
    vh, fh = replicate_values(bands[hi], q, n)
    vl, fl = replicate_values(bands[lo], q, n)
    f = fh | fl
    res["run"] = True
    res["point"] = _point(bands[hi], q) - _point(bands[lo], q)
    res["interval"] = percentile_interval(np.where(f, np.nan, vh - vl), f)
    return res


# ---------------------------------------------------------------------------
# Generic fit (primary or any sensitivity)

def apply_fit(bands: Mapping[int, Mapping], expected_bands: Sequence[int] | None = None,
              quantities: Sequence[str] = QUANTITY_NAMES) -> dict:
    """Per-band summaries, trends and band 6 - band 1 differences for one fit
    and month (report.json primary[month] / sensitivities[S][month])."""
    expected = sorted(expected_bands) if expected_bands is not None else sorted(bands)
    return {
        "bands": {str(b): band_summary(bands[b], quantities) for b in sorted(bands)},
        "bands_missing": [b for b in expected if b not in bands],
        "trends": {q: trend(bands, q, expected) for q in quantities},
        "differences": {q: difference(bands, q) for q in quantities},
    }


# ---------------------------------------------------------------------------
# Tests (7.1-7.4, item 10)

def test_a_block(trends: Mapping[str, dict], names: Sequence[str]) -> dict:
    """Test A for ``names`` with Holm across them; unavailable slope -> p = 1."""
    inputs = [trends[q]["p"] if trends[q]["available"] and _finite(trends[q]["p"]) else 1.0
              for q in names]
    adj = holm(inputs)
    out = {}
    for q, pin, pa in zip(names, inputs, adj):
        t = trends[q]
        ex = bool(t["interval"]["excludes_zero"])
        out[q] = {"available": bool(t["available"]), "slope": t["point"],
                  "interval": t["interval"], "interval_excludes_zero": ex,
                  "p": t["p"], "p_holm_input": pin, "p_holm": pa,
                  "passed": bool(t["available"] and ex and pa < ALPHA),
                  "sign": _sign(t["point"]),
                  "note": None if t["available"] else f"slope unavailable: {t['status']}"}
    return out


def test_b(diff: dict, not_run_reason: str | None = None) -> dict:
    run = bool(diff["run"]) and not_run_reason is None
    reason = not_run_reason if not_run_reason is not None else diff["reason"]
    d = diff["point"]
    material = bool(run and _finite(d) and abs(d) > MATERIAL_THRESHOLD)
    passed = bool(material and diff["interval"]["excludes_zero"])
    return {"run": run, "reason": None if run else reason, "difference": d,
            "interval": diff["interval"], "material": material, "passed": passed,
            "sign": _sign(d) if run else 0}


def combine(a: dict, b: dict) -> dict:
    effect = a["passed"] or b["passed"]
    conflict = bool(a["passed"] and b["passed"] and a["sign"] != b["sign"])
    if a["passed"]:
        sign = a["sign"]          # also the conflict case: the slope's sign is shown
    elif b["passed"]:
        sign = b["sign"]
    else:
        sign = 0
    label = (LABEL_MATERIAL if b["passed"] else LABEL_STATISTICAL) if effect else None
    return {"A": a, "B": b, "effect": bool(effect), "conflict": conflict,
            "label": label, "sign": sign}


def holdout_test_b(games: Mapping[int, float] | None) -> dict:
    """7.5: test B is not run in the holdout if band 1 or band 6 has fewer than
    half its quota (125,000 games). ``games`` maps band -> games selected."""
    if games is None:
        return {"run": False, "reason": "holdout band sizes not given", "note": None}
    short = [b for b in TEST_B_BANDS if games.get(b, 0) < HOLDOUT_HALF_QUOTA]
    if short:
        names = ", ".join(BAND_NAMES[b] for b in short)
        return {"run": False,
                "reason": f"fewer than half the quota (125,000 games) in {names}",
                "note": "test B is not run for the holdout; only test A can replicate"}
    return {"run": True, "reason": None, "note": None}


def tests_for_month(fit: dict, b_block: dict | None = None) -> dict:
    """tests[month]; ``b_block`` (holdout only) is the holdout_test_b result."""
    out = {}
    stop = None if b_block is None or b_block["run"] else f"holdout: {b_block['reason']}"
    for h, names in HYPOTHESES.items():
        a = test_a_block(fit["trends"], names)
        qs = {q: combine(a[q], test_b(fit["differences"][q], stop)) for q in names}
        status = STATUS_SUPPORTED if any(v["effect"] for v in qs.values()) else STATUS_NOT_SUPPORTED
        out[h] = {"quantities": qs, "status": status}
    out["bands_missing"] = list(fit.get("bands_missing", []))
    return out


# ---------------------------------------------------------------------------
# Replication and headlines (7.5, 7.6)

def replication(tests_main: dict, tests_hold: dict, b_block: dict) -> dict:
    out = {}
    for h, names in HYPOTHESES.items():
        qs = {}
        for q in names:
            m, o = tests_main[h]["quantities"][q], tests_hold[h]["quantities"][q]
            passed = [t for t in ("A", "B") if m[t]["passed"] and o[t]["passed"]
                      and m[t]["sign"] == o[t]["sign"] and m[t]["sign"] != 0]
            notes = []
            if not o["B"]["run"]:
                why = b_block["reason"] if not b_block["run"] else o["B"]["reason"]
                notes.append(f"test B not run for the holdout ({why}); only test A can "
                             "replicate")
            qs[q] = {"replicated": bool(passed), "tests": passed, "notes": notes}
        any_rep = any(v["replicated"] for v in qs.values())
        any_main = any(tests_main[h]["quantities"][q]["effect"] for q in names)
        headline = (HEADLINE_REPLICATED if any_rep else
                    HEADLINE_NOT_REPLICATED if any_main else HEADLINE_NOT_SUPPORTED)
        out[h] = {"headline": headline, "quantities": qs}
    return out


def headlines(rep: dict) -> dict:
    return {h: rep[h]["headline"] for h in HYPOTHESES}


# ---------------------------------------------------------------------------
# Robustness (7.7, items 7 and 10)

ZERO_TOL = 1e-12                   # |statistic| below this counts as zero ("removes")


def _sens_statistic(test: str, q: str, bands: Mapping[int, Mapping] | None,
                    expected_bands, required_bands=None) -> float:
    if bands is None:
        return NAN
    if test == "A":
        return trend(bands, q, expected_bands, required_bands=required_bands)["point"]
    d = difference(bands, q)
    return d["point"] if d["run"] else NAN


def _compare(v: float, s_main: int) -> str:
    if not _finite(v):
        return "not computable"
    if abs(v) < ZERO_TOL:
        return "removes"
    return "same sign" if _sign(v) == s_main else "reverses"


def _label(detail: Mapping[str, str]) -> tuple[str, list[str]]:
    bad = [s for s in detail if detail[s] in ("reverses", "removes")]
    nc = [s for s in detail if detail[s] == "not computable"]
    if bad:
        return NOT_ROBUST, bad
    if nc:
        return NOT_ASSESSABLE, nc
    return ROBUST, []


def robustness(rep: dict, tests_main: dict, s2: Mapping[int, Mapping] | None,
               s3: Mapping[int, Mapping] | None, expected_bands: Sequence[int] = range(8),
               main_trends: Mapping[str, dict] | None = None) -> dict:
    """For each replicated quantity and each replicated test: the sign of the
    passed statistic (slope or difference) in the main month's S2 and S3 point
    statistics. 'reverses' = opposite sign; 'removes' = |statistic| < 1e-12.

    Two readings of item 10 for the slope (test A); the difference (test B)
    needs bands 1 and 6 under both:
    - lenient (default ``label``): the 6.2 trend rule on the sensitivity's own
      data (insufficient / non-finite / missing bands left out, >= 3 bands);
    - strict (``label_strict``): in addition, any band used by the main-month
      primary slope (``main_trends[q]["bands_used"]``; all ``expected_bands``
      if not given) that is missing, insufficient or non-finite in the
      sensitivity makes the slope not computable.
    ``readings_differ`` flags a difference between the two labels."""
    out = {}
    sens = {"S2": s2, "S3": s3}
    for h, names in HYPOTHESES.items():
        for q in names:
            r = rep[h]["quantities"][q]
            if not r["replicated"]:
                continue
            req = (list(main_trends[q]["bands_used"]) if main_trends is not None
                   else list(expected_bands))
            by_test = {}
            for t in r["tests"]:
                mt = tests_main[h]["quantities"][q][t]
                main_stat = mt["slope"] if t == "A" else mt["difference"]
                s_main = mt["sign"]
                stats, detail, stats_s, detail_s = {}, {}, {}, {}
                for s, bands in sens.items():
                    stats[s] = _sens_statistic(t, q, bands, expected_bands)
                    detail[s] = _compare(stats[s], s_main)
                    stats_s[s] = (_sens_statistic(t, q, bands, expected_bands, req)
                                  if t == "A" else stats[s])
                    detail_s[s] = _compare(stats_s[s], s_main)
                label, which = _label(detail)
                label_s, which_s = _label(detail_s)
                by_test[t] = {"label": label, "main_statistic": main_stat,
                              "statistics": stats, "detail": detail, "sensitivities": which,
                              "label_strict": label_s, "statistics_strict": stats_s,
                              "detail_strict": detail_s, "sensitivities_strict": which_s,
                              "readings_differ": label != label_s}
            worst = max((v["label"] for v in by_test.values()), key=_ROBUST_ORDER.get)
            worst_s = max((v["label_strict"] for v in by_test.values()),
                          key=_ROBUST_ORDER.get)
            out[q] = {"by_test": by_test, "label": worst, "label_strict": worst_s,
                      "readings_differ": worst != worst_s}
    return out


# ---------------------------------------------------------------------------
# Minor-normalised ratios (7.8, item 10)

def ratios_item8(fit: dict, tests_month: dict) -> dict:
    """Produced for each H1b quantity that shows a rating effect in the month
    (empty dict if none). A ratio moves iff its test A passes, Holm across the
    three ratios; band 6 - band 1 ratio differences are descriptive."""
    a = test_a_block(fit["trends"], RATIOS)
    ratios = {}
    for r in RATIOS:
        d = fit["differences"][r]
        ratios[r] = {"test_a": a[r], "moves": a[r]["passed"],
                     "difference": d["point"], "difference_interval": d["interval"],
                     "difference_not_run_reason": None if d["run"] else d["reason"],
                     "difference_note": "descriptive (item 10); not a test"}
    any_moves = any(v["moves"] for v in ratios.values())
    out = {}
    for q in HYPOTHESES["H1b"]:
        if tests_month["H1b"]["quantities"][q]["effect"]:
            out[q] = {"any_ratio_moves": any_moves, "pawn_value_only": not any_moves,
                      "ratios": ratios}
    return out


# ---------------------------------------------------------------------------
# S7 (item 8)

def s7_block(primary: Mapping[int, Mapping], s7_band: Mapping,
             expected_bands: Sequence[int] = range(8),
             quantities: Sequence[str] = QUANTITY_NAMES) -> dict:
    """S7 summary of the 2200+ band, width ratios S7/primary, and swapped trend
    slopes: band 7 replicates replaced by S7 replicates r = 0..199, other bands'
    primary replicates 0..199, primary weights (all primary replicates)."""
    rec = band_summary(s7_band, quantities)
    ratio = {}
    prim7 = primary.get(S7_BAND)
    for q in quantities:
        s = rec["quantities"][q]["interval"]
        p = band_quantity(prim7, q)["interval"] if prim7 is not None else None
        ws = s["hi"] - s["lo"] if s["available"] else NAN
        wp = p["hi"] - p["lo"] if p is not None and p["available"] else NAN
        ratio[q] = float(ws / wp) if _finite(ws) and _finite(wp) and wp > 0 else NAN
    swapped = dict(primary)
    if S7_BAND in primary:
        swapped[S7_BAND] = {**primary[S7_BAND], "replicates": s7_band["replicates"],
                            "failed": s7_band["failed"], "expected": s7_band.get("expected")}
    tested = [q for h in HYPOTHESES.values() for q in h]
    st = {q: trend(swapped, q, expected_bands, weights_from=primary,
                   n_replicates=S7_SWAP_REPLICATES) for q in tested}
    return {"band": S7_BAND, "band_record": rec, "width_ratio_to_primary": ratio,
            "swapped_trends": st,
            "swap_rule": "band 7 replicates replaced by S7 replicates r = 0..199, other "
                         "bands' primary replicates 0..199, primary weights and band "
                         "selection (point estimates and sparse statuses of the primary)"}


# ---------------------------------------------------------------------------
# Settings comparison

def expected_rules() -> dict:
    return {"alpha": ALPHA, "fail_share_max": FAIL_SHARE_MAX,
            "holdout_half_quota": HOLDOUT_HALF_QUOTA,
            "hypotheses": {h: list(v) for h, v in HYPOTHESES.items()},
            "material_threshold_pawns": MATERIAL_THRESHOLD,
            "min_trend_bands": MIN_TREND_BANDS, "percentile_method": "numpy linear",
            "percentiles": list(PERCENTILES), "quota": QUOTA,
            "s7_swap_replicates": S7_SWAP_REPLICATES, "test_b_bands": list(TEST_B_BANDS),
            "variance_ddof": VARIANCE_DDOF}


def compare_settings(rules: Mapping) -> list[dict]:
    """Differences between report.json settings.rules and the checker's
    constants: [{"key", "report", "checker"}]. Free-text entries are not
    compared, except item10.min_trend_bands."""
    diffs = []

    def same(a, b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                and not isinstance(a, bool) and not isinstance(b, bool):
            return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
        return a == b

    exp = expected_rules()
    for k, v in exp.items():
        got = rules.get(k, "<missing>")
        if not same(got, v):
            diffs.append({"key": k, "report": got, "checker": v})
    item10 = rules.get("item10", {})
    got = item10.get("min_trend_bands", "<missing>")
    if not same(got, MIN_TREND_BANDS):
        diffs.append({"key": "item10.min_trend_bands", "report": got,
                      "checker": MIN_TREND_BANDS})
    return diffs


# ---------------------------------------------------------------------------
# Everything

def run_all(primary: Mapping[str, Mapping[int, Mapping]], main_month: str,
            holdout_month: str, holdout_games: Mapping[int, float] | None,
            sensitivities: Mapping[str, Mapping[str, Mapping[int, Mapping]]] | None = None,
            s7: Mapping[str, Mapping] | None = None,
            expected_bands: Sequence[int] = range(8)) -> dict:
    """All rule outputs. ``primary[month]`` and ``sensitivities[S][month]`` are
    fits (band -> band input); ``s7[month]`` is the S7 2200+ band input."""
    sensitivities = sensitivities or {}
    fits = {m: apply_fit(primary[m], expected_bands) for m in (main_month, holdout_month)}
    b_block = holdout_test_b(holdout_games)
    tests = {main_month: tests_for_month(fits[main_month]),
             holdout_month: tests_for_month(fits[holdout_month], b_block)}
    rep = replication(tests[main_month], tests[holdout_month], b_block)
    s2 = sensitivities.get("S2", {}).get(main_month)
    s3 = sensitivities.get("S3", {}).get(main_month)
    ratios = {}
    for m in (main_month, holdout_month):
        r = ratios_item8(fits[m], tests[m])
        if r:
            ratios[m] = r
    return {
        "primary": fits,
        "tests": tests,
        "replication": rep,
        "headlines": headlines(rep),
        "holdout_test_b": b_block,
        "robustness": robustness(rep, tests[main_month], s2, s3, expected_bands,
                                 fits[main_month]["trends"]),
        "ratios_item8": ratios,
        "s7": {m: s7_block(primary[m], s7[m], expected_bands) for m in (s7 or {})
               if m in primary},
        "sensitivities": {s: {m: apply_fit(f) for m, f in months.items()}
                          for s, months in sensitivities.items()},
    }

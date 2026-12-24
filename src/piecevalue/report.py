"""Report: refutation rule, sensitivities, descriptives and figures (spec sections 6, 7, 8;
Changes after approval items 7, 8 and 9).

``python -m piecevalue.report build [--root DIR] [--replicates DIR] [--out DIR]
[--allow-incomplete] [--allow-dirty] [--allow-dirty-points] [--created-utc T]`` rebuilds ``reports/report.json`` and
``reports/figures/`` from the committed data (manifests, reference-mix file, bootstrap point
files and replicate batches) in one command. It refuses (``refused: ...``, exit 2):

- when a primary replicate set (either month, bands 0-7, 1,000 replicates) or its point file
  is missing or incomplete, unless ``--allow-incomplete`` (the report is then marked
  ``"complete": false``; trends and tests are both computed from the bands available and both
  carry ``bands_missing``);
- when the working tree is dirty (or git cannot tell), unless ``--allow-dirty``; all flags
  are recorded;
- when a batch file is corrupt or inconsistent (``ValueError`` from ``read_replicates``), or
  the reference-mix file fails its checks.

The module has three layers:

1. Input layer (``load_*``, ``band_quantities``): reads point JSONs and replicate batches
   through ``bootstrap.read_replicates`` and turns them into per-band arrays. It is the only
   part that knows the bootstrap's file layout.
2. Rules layer (pure functions on arrays: ``interval``, ``wls_slope``, ``trend``,
   ``band_difference``, ``holm``, ``test_a``, ``test_b``, ``classify``,
   ``hypothesis_status``, ``replicate_effect``, ``headline``, ``robustness``,
   ``ratio_movement``, ``band_ratings``). It is tested on synthetic data.
3. Assembly and output (``build_report``, ``write_report``, ``make_figures``, ``main``).

Rules as implemented. Rule details that sections 6.2 and 7 leave open are fixed by spec
"Changes after approval" item 10 (copied into report.json under ``settings.rules.item10``).

- Bands: 0 800-999, 1 1000-1199, ..., 6 2000-2199, 7 2200+. The band rating (spec 3, 6.2) is
  sum(rating_sum) / (2 * sum(rating_n)) over the band's ``filters_band_class`` entries
  (both classes) of every main-sample manifest line of the month; ``rating_sum`` sums both
  players' ratings. m = (band rating - 1500) / 1000, each month with its own band ratings.
- Per-band values: ``model.derived_quantities`` of the point params with the reference mix,
  masked by the point fit's sparse checks (``model.mask_insufficient``). Item 10: "insufficient
  data" is decided once per fit, month and band on the full-data fit and applies to all its
  replicates (the replicates' ``n_games_<pattern>`` columns are not used).
- A replicate fails for a quantity if it did not converge or the quantity is NaN (as
  ``bootstrap.failure_counts``). Percentile 95% intervals (numpy linear percentiles 2.5 and
  97.5) over the non-failed replicates. The interval is unavailable (bounds null) if the
  failed share exceeds 1% or the replicate set is incomplete (missing, repeated or extra
  replicate numbers); a missing replicate counts as failed, in the interval and in the
  ``failures`` record alike (``failures.missing`` says how many). A value with no point
  (insufficient data, or a fit that failed) shows its interval as unavailable with
  ``unavailable_reason``.
- Coefficients (6.1, 6.4): every band record also holds ``coefficients``: point, interval and
  failures for every name of the point file (log-odds; S1's thresholds included). A point
  fit that did not converge has null point values ("fit failed").
- Trend (6.2, item 10): WLS slope of q on m, weight 1 / var_b with var_b the variance
  (ddof = 1) of q over band b's non-failed replicates. A band is left out only if it is
  insufficient for q or its point is missing or not finite; a band whose interval is
  unavailable stays in, and so does a band whose bootstrap variance is zero or not finite
  (e.g. every replicate failed): it cannot be weighted, so the trend is then unavailable
  (status "unavailable", reason "band b cannot be weighted (bootstrap variance zero or not
  finite)") and test A cannot pass. Replicate r's slope uses
  replicate r of every band used with the same weights; it fails if any band used failed in
  r, and the 1% rule applies to the slope replicates. The point slope uses the point values.
  With fewer than 3 usable bands the slope is not computed.
- Test A (7.1, item 10): two-sided bootstrap p = min(1, 2 * min(share < 0, share > 0)) over
  the non-failed slope replicates, Holm-adjusted across the hypothesis's four quantities. A
  passes only if the adjusted p < 0.05 and the 95% interval excludes zero. An unavailable
  slope enters Holm with p = 1 and cannot pass.
- Test B (7.2): diff = q(band 6) - q(band 1), replicate differences r - r (failed if either
  failed), interval by the 1% rule over the difference replicates (complete only if both sets
  are complete). Passes if |point diff| > 0.25 and the interval is available and excludes
  zero. Not run if either band is missing, insufficient for q or has a non-finite point; an
  unavailable band interval does not stop it.
- Effect: A or B passes. Sign: the slope's if A passed, otherwise the difference's. Both
  passing with opposite signs is flagged ``conflict: true`` with the slope's sign shown;
  replication and robustness use each test's own sign. Label: "materially supported" if B
  passes, else "statistically supported".
- Hypothesis status (7.4): supported if any of its four quantities has an effect.
- Replication (7.5): replicated if the same test passes in both months with the same sign.
  Holdout test B is not run, for every quantity, if band 1 or band 6 of the holdout has fewer
  than half the quota of selected games (manifest totals), or for a quantity that is
  insufficient there; then only A can replicate and the report says so. Other causes of a
  failed replication are worded specifically in the notes.
- Headlines (7.6), frozen: "supported and replicated", "supported in the main month, not
  replicated", "not supported".
- Robustness (7.7, items 7 and 10): for each replicated effect and each test that replicated,
  the statistic that passed (slope for A, band 6 - band 1 difference for B) is computed in the
  main month's S2 and S3 fits with their own data, weights and sparse statuses, and the signs
  of point statistics are compared with the main primary point statistic
  (``robustness_statistic``). It cannot be computed if a band it needs is missing,
  insufficient or has no finite point; an unavailable interval does not prevent it. B needs
  bands 1 and 6; A needs a fit in all 8 bands, uses the bands that are sufficient and finite
  (at least 3 of them), and cannot be computed if one of those has a zero or non-finite
  variance. Label: "not robust" if either
  sensitivity reverses or removes (zero) the effect, whatever the other shows, naming it;
  otherwise "robustness not assessable" if one cannot be computed, naming it; otherwise
  "robust". With more than one replicated test the worse label applies (not robust, then not
  assessable, then robust).
- Item 8 (7.8, item 10): for each H1b quantity with an effect in a month, the ratios
  ratio_B_N, ratio_R_N and ratio_Q_N go through test A with Holm across the three ratios; a
  ratio moves only if that test passes. Their band 6 - band 1 differences are reported with
  intervals, descriptively. ``pawn_value_only`` is true when no ratio moves.
- Sensitivities: every fit id, month and band found, with values, intervals and failure
  counts; trend slopes for every quantity when all 8 bands are present; S5 (main month)
  side by side; S2 and S8 labelled "at Class = c, reference phase mix". S7: band-7 values
  with intervals, width ratio to the primary interval, and the tested quantities' slopes with
  band 7's replicates replaced by S7's (replicates 0..199 of the other bands' primary
  replicates, primary weights and usable bands, band 7's point value from the primary). S8
  bands: ``sensitivity.get_spec(fit).bands(root, month)`` (from the committed games files);
  an eligible band without a fit is reported as missing, a point file for a band that is not
  eligible is flagged. S8-blitz is reported through S2 when no S8-blitz files exist (the same
  fit: blitz games, no class terms), with a note. A missing fit or band is reported as
  missing.
- Diagnostic (item 8): the per-band summary and every group's B_P, se, shards, dates, games
  and status are copied from ``reports/diagnostics/pawn-slope-<month>.json``.
- Point files whose ``code.dirty`` is not exactly false are refused (InputError) unless
  ``--allow-dirty-points``; with the flag they are listed in ``dirty_point_files``.
- report.json: sorted keys, NaN and infinities as null, no timestamp except ``created_utc``:
  ``--created-utc`` if given, else the code commit's time (``git log -1 --format=%cI``), else
  SOURCE_DATE_EPOCH; never the wall clock, so a plain rebuild is byte-identical.
- Figures: knight, bishop, rook, queen, the four imbalances, draw rate, main versus holdout;
  x axis "rating band"; a legend explains every marker (point and interval, interval
  unavailable, insufficient data, fit failed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import sensitivity as SN
from piecevalue.extract import N_BANDS, QUOTA, code_commit, library_versions

SCHEMA_VERSION = 1
TERM = "practical conversion value"
UNITS = "pawns (pawn-normalised); ratios are unitless"
LICENCE = ("Reports and figures CC BY 4.0; code GPL-3.0; derived data CC0 (spec section 11).")
LIMITS_NOTE = "The limits of spec section 10 apply to every written result."

MAIN_MONTH = M.MAIN_MONTH
HOLDOUT_MONTH = "2024-09"
MONTHS = (MAIN_MONTH, HOLDOUT_MONTH)
BANDS = tuple(range(N_BANDS))
BAND_LABELS = {0: "800-999", 1: "1000-1199", 2: "1200-1399", 3: "1400-1599", 4: "1600-1799",
               5: "1800-1999", 6: "2000-2199", 7: "2200+"}
LOW_BAND, HIGH_BAND, TOP_BAND = 1, 6, 7
HYPOTHESES = {
    "H1b": ("v_N", "v_B", "v_R", "v_Q"),
    "H2": ("imb_bishop_pair", "imb_exchange", "imb_minors_vs_rook", "imb_queen_vs_rooks"),
}
TESTED = HYPOTHESES["H1b"] + HYPOTHESES["H2"]
RATIOS = ("ratio_B_N", "ratio_R_N", "ratio_Q_N")
ALPHA = 0.05
MATERIAL = 0.25
FAIL_SHARE_MAX = BS.FAIL_SHARE_MAX  # 0.01
PERCENTILES = (2.5, 97.5)
MIN_TREND_BANDS = 3
S7_SWAP_N = 200
CLASS_LABEL = {"S2": "blitz", "S8-blitz": "blitz", "S8-rapid": "rapid"}
HEADLINES = ("supported and replicated", "supported in the main month, not replicated",
             "not supported")
LABEL_MATERIAL = "materially supported"
LABEL_STAT = "statistically supported"
ROBUST, NOT_ROBUST, NOT_ASSESSABLE = "robust", "not robust", "robustness not assessable"
S8_SAME_AS_S2_NOTE = ("no S8-blitz files: values shown are the S2 fit's, which is the same fit "
                      "(blitz games only, no class terms) when blitz has at least 50,000 games in "
                      "every band")
HOLDOUT_B_SPEC_CAUSES = ("half the quota", "insufficient data")  # the causes spec 7.5 names

# Rule details fixed by spec "Changes after approval" item 10 (recorded in report.json).
SPEC_ITEM10 = "docs/spec.md, Changes after approval, item 10"
RULES_ITEM10 = {
    "source": SPEC_ITEM10,
    "sparse": "insufficient data decided once on the full-data fit; applies to all replicates",
    "trend_bands": "left out only if insufficient data or the point estimate is missing or not "
                   "finite; a band whose interval is unavailable stays in; a band kept whose "
                   "bootstrap variance is zero or not finite cannot be weighted, so the trend is "
                   "unavailable (test A cannot pass) and the robustness slope cannot be "
                   "computed",
    "slope_replicates": "a slope replicate fails if any band used fails in it; the 1% rule of "
                        "6.4 then applies to the slope replicates",
    "weights": "1 / bootstrap variance, ddof = 1, over non-failed replicates",
    "min_trend_bands": 3,
    "test_a": "Holm-adjusted p < 0.05 and the slope's 95% interval excludes zero; an "
              "unavailable slope enters Holm with p = 1 and cannot pass",
    "test_b": "runs unless a band is insufficient or its point is missing or not finite; the "
              "difference interval follows the 1% rule over the difference replicates",
    "conflict": "A and B pass with opposite signs: flagged, slope's sign shown; replication "
                "and robustness use each test's own sign",
    "robustness": "signs of point statistics in main-month S2 and S3 (own data, weights, "
                  "sparse statuses); not computable if a band it needs is missing, "
                  "insufficient or has no finite point; not robust if either reverses or "
                  "removes the effect, else not assessable if one cannot be computed, else "
                  "robust; worse label over replicated tests",
    "ratios": "a ratio moves only if its trend passes test A with Holm across the three "
              "ratios; band 6 - band 1 ratio differences reported descriptively",
    "s8_blitz": "same fit as S2; S2's results shown under S8-blitz",
}


# =========================================================================== rules (pure)


def band_ratings(lines) -> dict[int, dict]:
    """Band rating per band from manifest lines (main sample).

    ``lines``: manifest dicts with ``filters_band_class`` entries holding ``band``,
    ``rating_sum`` (sum of BOTH players' ratings) and ``rating_n`` (games). Returns
    {band: {"rating", "m", "rating_sum", "rating_n"}} with rating = sum / (2 n).
    """
    acc: dict[int, list[int]] = {}
    for line in lines:
        for e in line["filters_band_class"]:
            a = acc.setdefault(int(e["band"]), [0, 0])
            a[0] += int(e["rating_sum"])
            a[1] += int(e["rating_n"])
    out = {}
    for b in sorted(acc):
        s, n = acc[b]
        r = s / (2 * n) if n else math.nan
        out[b] = {"rating": r, "m": (r - 1500.0) / 1000.0, "rating_sum": s, "rating_n": n}
    return out


def games_per_band(lines) -> dict[int, int]:
    """Selected main-sample games per band, summed over manifest lines."""
    out: dict[int, int] = {}
    for line in lines:
        for b, n in line["games_per_band"].items():
            out[int(b)] = out.get(int(b), 0) + int(n)
    return out


@dataclass
class BandQ:
    """One quantity in one (fit, month, band).

    ``reps``: (n,) values indexed by replicate number; ``failed``: (n,) bool; ``complete``:
    the replicate set had every number 0..n-1 exactly once; ``insufficient``: sparse status
    from the point fit.
    """

    point: float
    reps: np.ndarray
    failed: np.ndarray
    complete: bool
    insufficient: bool = False

    def head(self, n: int) -> BandQ:
        return BandQ(self.point, self.reps[:n], self.failed[:n],
                     self.complete and self.reps.size >= n, self.insufficient)


def _sign(x) -> int:
    if x is None or not math.isfinite(x) or x == 0:
        return 0
    return 1 if x > 0 else -1


def interval(reps, failed, complete: bool = True) -> dict:
    """Percentile 95% interval over non-failed replicates with the 1% rule."""
    reps = np.asarray(reps, dtype=np.float64)
    failed = np.asarray(failed, dtype=bool) | ~np.isfinite(reps)
    n = int(reps.size)
    k = int(failed.sum())
    share = k / n if n else math.nan
    ok = reps[~failed]
    available = bool(n and complete and share <= FAIL_SHARE_MAX and ok.size)
    lo = hi = None
    if available:
        lo, hi = (float(v) for v in np.percentile(ok, PERCENTILES))
    return {"lo": lo, "hi": hi, "available": available, "replicates": n, "failed": k,
            "share_failed": share, "complete": bool(complete),
            "excludes_zero": bool(available and (lo > 0 or hi < 0))}


def bootstrap_p(reps, failed) -> float | None:
    """Two-sided bootstrap p = min(1, 2 min(share < 0, share > 0)) over non-failed replicates."""
    reps = np.asarray(reps, dtype=np.float64)
    ok = reps[~(np.asarray(failed, dtype=bool) | ~np.isfinite(reps))]
    if not ok.size:
        return None
    return float(min(1.0, 2.0 * min((ok < 0).mean(), (ok > 0).mean())))


def wls_slope(x, y, w):
    """Weighted least-squares slope of y on x with weights w (inverse variances).

    ``y`` may be (B,) or (R, B) (one slope per row). slope = sum w (x - xw)(y - yw) /
    sum w (x - xw)^2 with xw, yw the weighted means; equals numpy.polyfit(x, y, 1,
    w=sqrt(w))[0].
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xc = x - np.sum(w * x) / np.sum(w)
    yw = np.sum(w * y, axis=-1, keepdims=True) / np.sum(w)
    return np.sum(w * xc * (y - yw), axis=-1) / np.sum(w * xc**2)


def band_variance(bq: BandQ) -> float:
    ok = bq.reps[~(bq.failed | ~np.isfinite(bq.reps))]
    return float(np.var(ok, ddof=1)) if ok.size > 1 else math.nan


def usable_for_trend(bq: BandQ | None) -> tuple[bool, str | None, float]:
    """(usable, reason if not, var_b). Item 10: only a missing, insufficient or non-finite
    band is left out; a band whose variance is zero or not finite stays in (and then makes the
    trend unavailable, since it cannot be weighted)."""
    if bq is None:
        return False, "missing", math.nan
    if bq.insufficient:
        return False, "insufficient data", math.nan
    if not math.isfinite(bq.point):
        return False, "point value not finite", math.nan
    return True, None, band_variance(bq)


def _weightable(var) -> bool:
    return var is not None and math.isfinite(var) and var > 0


def unweightable_reason(bands: list[int]) -> str:
    which = ", ".join(str(b) for b in bands)
    return f"band {which} cannot be weighted (bootstrap variance zero or not finite)"


def trend(m: dict[int, float], bands: dict[int, BandQ | None], *, var=None, usable=None) -> dict:
    """WLS trend of one quantity across bands (spec 6.2).

    ``m``: {band: m}. ``bands``: {band: BandQ or None}. ``var``/``usable`` override the
    weights' variances and the usable set (S7 swap); by default both come from ``bands``.
    All usable bands must have the same number of replicates.
    """
    checks = {b: usable_for_trend(bq) for b, bq in bands.items()}
    if usable is None:
        usable = [b for b in sorted(bands) if checks[b][0]]
    var = var if var is not None else {b: checks[b][2] for b in usable}
    dropped = {str(b): checks[b][1] for b in sorted(bands) if b not in usable}
    out = {"bands_used": [int(b) for b in usable], "bands_dropped": dropped,
           "point": None, "interval": None, "p": None, "status": "computed", "weights": {},
           "available": False, "reps": None, "failed": None}
    if len(usable) < MIN_TREND_BANDS:
        out.update(status="not computed", reason=f"fewer than {MIN_TREND_BANDS} usable bands")
        return out
    bad = [int(b) for b in usable if not _weightable(var[b])]
    if bad:
        out.update(status="unavailable", reason=unweightable_reason(bad))
        return out
    out["weights"] = {str(b): 1.0 / var[b] for b in usable}
    x = np.array([m[b] for b in usable])
    w = np.array([1.0 / var[b] for b in usable])
    y = np.array([bands[b].point for b in usable])
    n = {bands[b].reps.size for b in usable}
    if len(n) != 1:
        raise ValueError(f"replicate counts differ across bands: {sorted(n)}")
    Y = np.column_stack([bands[b].reps for b in usable])
    F = np.column_stack([bands[b].failed | ~np.isfinite(bands[b].reps) for b in usable])
    failed = F.any(axis=1)
    reps = wls_slope(x, np.where(F, 0.0, Y), w)
    reps = np.where(failed, np.nan, reps)
    complete = all(bands[b].complete for b in usable)
    iv = interval(reps, failed, complete)
    out.update(point=float(wls_slope(x, y, w)), interval=iv, available=iv["available"],
               p=bootstrap_p(reps, failed), reps=reps, failed=failed)
    return out


def band_difference(hi: BandQ | None, lo: BandQ | None) -> dict:
    """q(high band) - q(low band) with replicate differences (test B's statistic)."""
    for name, bq in (("high", hi), ("low", lo)):
        reason = None
        if bq is None:
            reason = "missing"
        elif bq.insufficient:
            reason = "insufficient data"
        elif not math.isfinite(bq.point):
            reason = "point value not finite"
        if reason:
            return {"run": False, "reason": f"{name} band: {reason}", "point": None,
                    "interval": None, "reps": None, "failed": None}
    if hi.reps.size != lo.reps.size:
        raise ValueError("replicate counts differ between the two bands")
    failed = hi.failed | lo.failed | ~np.isfinite(hi.reps) | ~np.isfinite(lo.reps)
    reps = np.where(failed, np.nan, hi.reps - lo.reps)
    iv = interval(reps, failed, hi.complete and lo.complete)
    return {"run": True, "reason": None, "point": float(hi.point - lo.point), "interval": iv,
            "reps": reps, "failed": failed}


def holm(pvals: dict[str, float | None]) -> dict[str, float]:
    """Holm step-down adjusted p-values; a None p is treated as 1."""
    keys = list(pvals)
    p = np.array([1.0 if pvals[k] is None else float(pvals[k]) for k in keys])
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return {k: float(adj[i]) for i, k in enumerate(keys)}


def test_a(tr: dict, p_adjusted: float) -> dict:
    """Test A on a trend dict (``trend``) and its Holm-adjusted p."""
    available = bool(tr.get("available"))
    excl = bool(available and tr["interval"]["excludes_zero"])
    passed = bool(excl and p_adjusted < ALPHA)
    return {"slope": tr["point"], "interval": _iv_public(tr["interval"]), "p": tr["p"],
            "p_holm": p_adjusted, "p_holm_input": 1.0 if tr["p"] is None or not available
            else tr["p"], "available": available, "interval_excludes_zero": excl,
            "passed": passed, "sign": _sign(tr["point"]) if passed else 0,
            "note": None if available else "slope unavailable; p taken as 1 in Holm"}


def test_b(diff: dict, run_allowed: bool = True, reason: str | None = None) -> dict:
    """Test B on a band difference dict (``band_difference``)."""
    if not run_allowed:
        return {"run": False, "reason": reason, "difference": diff["point"],
                "interval": _iv_public(diff["interval"]), "passed": False, "sign": 0}
    if not diff["run"]:
        return {"run": False, "reason": diff["reason"], "difference": None, "interval": None,
                "passed": False, "sign": 0}
    iv = diff["interval"]
    passed = bool(abs(diff["point"]) > MATERIAL and iv["available"] and iv["excludes_zero"])
    return {"run": True, "reason": None, "difference": diff["point"], "interval": _iv_public(iv),
            "material": bool(abs(diff["point"]) > MATERIAL), "passed": passed,
            "sign": _sign(diff["point"]) if passed else 0}


def classify(a: dict, b: dict) -> dict:
    """Effect, sign, label and conflict of one quantity (section 7 items 3)."""
    effect = bool(a["passed"] or b["passed"])
    sign = a["sign"] if a["passed"] else (b["sign"] if b["passed"] else 0)
    conflict = bool(a["passed"] and b["passed"] and a["sign"] != b["sign"])
    label = (LABEL_MATERIAL if b["passed"] else LABEL_STAT) if effect else None
    return {"effect": effect, "sign": sign, "label": label, "conflict": conflict}


def holdout_b_rule(games: dict[int, int], quota: int = QUOTA) -> tuple[bool, str | None]:
    """(test B may run in the holdout, reason if not): bands 1 and 6 need at least half the
    quota of selected games (manifest totals)."""
    short = [b for b in (LOW_BAND, HIGH_BAND) if games.get(b, 0) < quota / 2]
    if not short:
        return True, None
    return False, (f"holdout band(s) {short} have fewer than half the quota ({quota // 2}) of "
                   "selected games")


def hypothesis_status(effects: dict[str, bool]) -> str:
    return "supported" if any(effects.values()) else "not supported"


def replicate_effect(main_q: dict, hold_q: dict) -> dict:
    """Replication of one quantity: same test passing in both months with the same sign.

    ``main_q``/``hold_q``: {"A": test_a dict, "B": test_b dict}.
    """
    tests = [t for t in ("A", "B") if main_q[t]["passed"] and hold_q[t]["passed"]
             and main_q[t]["sign"] == hold_q[t]["sign"]]
    notes = []
    for t in ("A", "B"):
        if not main_q[t]["passed"]:
            continue
        h = hold_q[t]
        if h["passed"]:
            if h["sign"] != main_q[t]["sign"]:
                notes.append(f"test {t} passes in both months with opposite signs")
            continue
        notes.append(_holdout_fail_note(t, h))
    return {"replicated": bool(tests), "tests": tests, "notes": notes}


def _holdout_fail_note(t: str, h: dict) -> str:
    """Specific wording for why a test that passed in the main month did not in the holdout."""
    if t == "A":
        if not h.get("available"):
            return "test A passes in the main month; the holdout slope is unavailable"
        if not h.get("interval_excludes_zero"):
            return "test A passes in the main month; the holdout slope interval includes zero"
        return ("test A passes in the main month; the holdout slope's Holm-adjusted p is not "
                "below 0.05")
    if not h.get("run", True):
        reason = h.get("reason") or "unknown reason"
        if any(c in reason for c in HOLDOUT_B_SPEC_CAUSES):
            return (f"holdout test B not run ({reason}); only test A can replicate "
                    "(spec 7.5)")
        return f"holdout test B could not be computed ({reason}); test B cannot replicate"
    if not h.get("material"):
        return "test B passes in the main month; the holdout difference is not above 0.25"
    return "test B passes in the main month; the holdout difference interval includes zero"


def headline(main_effects: dict[str, bool], replicated: dict[str, bool]) -> str:
    if any(replicated.values()):
        return HEADLINES[0]
    if any(main_effects.values()):
        return HEADLINES[1]
    return HEADLINES[2]


def robustness(main_stat: float, sens: dict[str, float | None]) -> dict:
    """Robustness of one replicated statistic (7.7, item 7).

    ``main_stat``: main-month primary point statistic. ``sens``: {"S2": point statistic or
    None if it cannot be computed, "S3": ...}.
    """
    s0 = _sign(main_stat)
    lacking = [k for k, v in sens.items() if v is None]
    detail = {}
    for k, v in sens.items():
        if v is None:
            detail[k] = "cannot be computed"
        elif _sign(v) == 0:
            detail[k] = "removes (zero)"
        elif _sign(v) != s0:
            detail[k] = "reverses"
        else:
            detail[k] = "same sign"
    against = [k for k, d in detail.items() if d in ("reverses", "removes (zero)")]
    if against:  # item 10: a reversal or removal wins over "cannot be computed"
        label, named = NOT_ROBUST, against
    elif lacking:
        label, named = NOT_ASSESSABLE, lacking
    else:
        label, named = ROBUST, []
    return {"label": label, "sensitivities": named, "detail": detail,
            "statistics": {k: v for k, v in sens.items()}, "main_statistic": main_stat}


_ROBUST_ORDER = {NOT_ROBUST: 0, NOT_ASSESSABLE: 1, ROBUST: 2}


def combine_robustness(labels: list[str]) -> str:
    return min(labels, key=_ROBUST_ORDER.__getitem__)


def ratio_movement(trends: dict[str, dict], diffs: dict[str, dict]) -> dict:
    """Item 8 with spec item 10: each ratio's trend through test A with Holm across the three
    ratios; a ratio moves only if that test passes. Differences are descriptive."""
    adj = holm({q: (t["p"] if t.get("available") else None) for q, t in trends.items()})
    out = {}
    for q, tr in trends.items():
        a = test_a(tr, adj[q])
        d = diffs[q]
        out[q] = {"test_a": a, "moves": a["passed"],
                  "difference": d["point"], "difference_interval": _iv_public(d["interval"]),
                  "difference_not_run_reason": d["reason"],
                  "difference_note": "descriptive only"}
    return out


def robustness_statistic(bands: dict[int, BandQ | None], m: dict[int, float], test: str):
    """Statistic of ``test`` in a sensitivity fit for robustness (item 7), or None.

    "Cannot be computed" means insufficient data or a missing or non-finite point, not an
    unavailable interval. B: both bands present, sufficient, finite points -> the point
    difference. A: None if any of the 8 bands has no fit (a missing point); otherwise the WLS
    point slope over the bands that are sufficient, have a finite point and a finite positive
    bootstrap variance (no interval-availability gate); None with fewer than
    ``MIN_TREND_BANDS`` such bands, or if a band used has a zero or non-finite variance.
    """
    if test == "B":
        hi, lo = bands.get(HIGH_BAND), bands.get(LOW_BAND)
        if any(b is None or b.insufficient or not math.isfinite(b.point) for b in (hi, lo)):
            return None
        return float(hi.point - lo.point)
    if any(bands.get(b) is None for b in BANDS):
        return None
    use, w = [], []
    for b in BANDS:
        bq = bands[b]
        if bq.insufficient or not math.isfinite(bq.point):
            continue
        var = band_variance(bq)
        if not _weightable(var):
            return None  # item 10: the band cannot be weighted, so the slope cannot be computed
        use.append(b)
        w.append(1.0 / var)
    if len(use) < MIN_TREND_BANDS:
        return None
    return float(wls_slope([m[b] for b in use], [bands[b].point for b in use], w))


def _iv_public(iv):
    return None if iv is None else dict(iv)


# =========================================================================== input layer


def load_manifest_lines(root, month) -> list[dict]:
    path = Path(root) / "manifests" / f"{month}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_point(rep_dir, month, fit_id, band) -> dict | None:
    path = BS.fit_dir(rep_dir, month, fit_id) / BS.point_name(band)
    return json.loads(path.read_text()) if path.exists() else None


class InputError(RuntimeError):
    """An input file is unreadable or inconsistent (the build is refused)."""


def load_reps(rep_dir, month, fit_id, band, n_expected):
    """``bootstrap.Replicates`` or None when no batch file exists. A corrupt or inconsistent
    batch (``ValueError`` from ``read_replicates`` or the parquet reader) raises InputError."""
    if not BS.existing_batches(rep_dir, month, fit_id, band):
        return None
    try:
        return BS.read_replicates(rep_dir, month, fit_id, band, n_expected=n_expected)
    except (ValueError, OSError) as exc:
        raise InputError(f"{month} {fit_id} band {band}: cannot read replicates: {exc}") from exc


def point_bands_present(rep_dir, month, fit_id) -> list[int]:
    d = BS.fit_dir(rep_dir, month, fit_id)
    return [b for b in BANDS if (d / BS.point_name(b)).exists()]


def _sparse_checks(point) -> dict:
    return {p: M.PatternCheck(**c) for p, c in (point.get("sparse") or {}).items()}


@dataclass
class BandSet:
    """All quantities of one (fit, month, band).

    ``q``: derived quantities; ``coef``: every coefficient of the point file's ``names``
    (S1 thresholds included), both as ``BandQ``. ``present``: (n,) replicate number found;
    ``conv``: (n,) found and converged.
    """

    q: dict[str, BandQ]
    sparse: dict
    point_converged: bool
    replicates_found: bool
    complete: bool
    n_expected: int
    coef: dict[str, BandQ] = field(default_factory=dict)
    present: np.ndarray | None = None
    conv: np.ndarray | None = None
    missing: list = field(default_factory=list)
    names: tuple = ()


def band_quantities(point: dict, reps, mix: dict, n_expected: int) -> BandSet:
    """Point and replicate values of every derived quantity and coefficient of one band.

    ``reps`` is a ``bootstrap.Replicates`` (or None). Values are indexed by replicate number
    0..n_expected-1; a missing number is failed. A point fit that did not converge gives NaN
    point values (shown as "fit failed").
    """
    names = tuple(point["names"])
    sparse = _sparse_checks(point)
    params = np.array([math.nan if v is None else v for v in point["params"]], dtype=np.float64)
    converged = bool(point.get("converged", False))
    pt = M.mask_insufficient(M.derived_quantities(params, names, mix), sparse)
    if not converged:
        pt = {k: math.nan for k in pt}
        params = np.full_like(params, np.nan)
    insufficient = {q: False for q in M.DERIVED_NAMES}
    for p, c in sparse.items():
        if not c.sufficient:
            for q in M.PATTERN_QUANTITIES[p]:
                insufficient[q] = True
    n = int(n_expected)
    present = np.zeros(n, dtype=bool)
    conv_n = np.zeros(n, dtype=bool)
    found = reps is not None and len(reps.replicate) > 0
    if found:
        if tuple(reps.names) != names:
            raise InputError(f"{reps.month} {reps.fit_id} band {reps.band}: replicate "
                             "columns differ from the point file's names")
        der = M.mask_insufficient(M.derived_quantities(reps.params, names, mix), sparse)
        conv = np.asarray(reps.converged, dtype=bool)
        idx = np.asarray(reps.replicate, dtype=np.int64)
        keep = np.zeros(idx.size, dtype=bool)
        seen = set()
        for i, r in enumerate(idx):  # first occurrence of each replicate number < n
            if 0 <= r < n and r not in seen:
                keep[i] = True
                seen.add(int(r))
        present[idx[keep]] = True
        conv_n[idx[keep]] = conv[keep]
        complete = bool(reps.complete)
    else:
        complete = False

    def make(v_rows, point_value, insuf):
        vals = np.full(n, np.nan)
        failed = np.ones(n, dtype=bool)
        if found:
            v = np.asarray(v_rows, dtype=np.float64)
            vals[idx[keep]] = v[keep]
            failed[idx[keep]] = ~conv[keep] | np.isnan(v[keep])
        return BandQ(point=float(point_value), reps=vals, failed=failed, complete=complete,
                     insufficient=insuf)

    out = {q: make(der[q] if found else None, pt[q], insufficient[q]) for q in M.DERIVED_NAMES}
    coef = {nm: make(reps.params[:, j] if found else None, params[j], False)
            for j, nm in enumerate(names)}
    missing = list(reps.missing) if reps is not None else list(range(n))
    return BandSet(q=out, sparse=sparse, point_converged=converged, replicates_found=found,
                   complete=complete, n_expected=n, coef=coef, present=present, conv=conv_n,
                   missing=missing, names=names)


def failure_record(bq: BandQ, present: np.ndarray, conv: np.ndarray) -> dict:
    """Failure counts on the same basis as ``interval``: over the n expected replicate numbers,
    a missing one counts as failed (and is also counted under ``missing``)."""
    n = int(bq.reps.size)
    failed = bq.failed | ~np.isfinite(bq.reps)
    return {"replicates_expected": n, "failed": int(failed.sum()),
            "missing": int((~present).sum()), "not_converged": int((present & ~conv).sum()),
            "nan": int((present & conv & np.isnan(bq.reps)).sum()),
            "share_failed": float(failed.sum()) / n if n else math.nan}


def load_fit(rep_dir, month, fit_id, bands, mix, n_expected) -> dict[int, BandSet | None]:
    out = {}
    for b in bands:
        point = load_point(rep_dir, month, fit_id, b)
        if point is None:
            out[b] = None
            continue
        out[b] = band_quantities(point, load_reps(rep_dir, month, fit_id, b, n_expected), mix,
                                 n_expected)
    return out


def dirty_point_files(rep_dir) -> list[dict]:
    """Point files (every month and fit) whose ``code.dirty`` is not exactly false."""
    out = []
    for month in MONTHS:
        for fit_id in SN.FIT_IDS:
            d = BS.fit_dir(rep_dir, month, fit_id)
            for b in BANDS:
                path = d / BS.point_name(b)
                if not path.exists():
                    continue
                code = (load_point(rep_dir, month, fit_id, b) or {}).get("code")
                dirty = code.get("dirty") if isinstance(code, dict) else None
                if dirty is not False:
                    out.append({"month": month, "fit_id": fit_id, "band": b,
                                "code": code if isinstance(code, dict) else None})
    return out


# =========================================================================== assembly


def _bq(fit: dict, band: int, q: str) -> BandQ | None:
    bs = fit.get(band)
    return None if bs is None else bs.q[q]


def _value_record(bq: BandQ, bs: BandSet, insufficient: bool) -> dict:
    iv = interval(bq.reps, bq.failed, bq.complete)
    reason = None
    if insufficient:
        reason = "insufficient data"
    elif not math.isfinite(bq.point):
        reason = "fit failed (point not available)"
    if reason:
        iv = {**iv, "available": False, "lo": None, "hi": None, "excludes_zero": False}
    iv["unavailable_reason"] = reason if reason else (
        None if iv["available"] else ("replicate set incomplete" if not iv["complete"]
                                      else "more than 1% of replicates failed"))
    return {"point": bq.point, "insufficient_data": insufficient,
            "fit_failed": bool(not insufficient and not math.isfinite(bq.point)),
            "interval": iv, "failures": failure_record(bq, bs.present, bs.conv)}


def _band_record(bs: BandSet | None, label: str | None = None) -> dict:
    if bs is None:
        return {"status": "missing"}
    qs = {q: _value_record(bq, bs, bq.insufficient) for q, bq in bs.q.items()}
    coefs = {nm: _value_record(bq, bs, False) for nm, bq in bs.coef.items()}
    n = bs.n_expected
    rec = {"status": "present", "point_converged": bs.point_converged,
           "replicates_found": bs.replicates_found, "replicates_complete": bs.complete,
           "replicates_expected": n, "replicates_missing": len(bs.missing),
           "failures_overall": {"replicates_expected": n,
                                "failed": int((~bs.conv).sum()),
                                "missing": int((~bs.present).sum()),
                                "not_converged": int((bs.present & ~bs.conv).sum())},
           "sparse": {p: {"n_games": c.n_games, "white_win": c.white_win,
                          "black_win": c.black_win, "sufficient": c.sufficient}
                      for p, c in bs.sparse.items()},
           "quantities": qs,
           "coefficients": coefs,
           "coefficient_names": list(bs.names),
           "coefficients_note": "log-odds coefficients of the fit, in the point file's order"
                                " (names); S1 holds thresholds cut_0_draw and cut_draw_1"}
    if label:
        rec["label"] = label
    return rec


def _trend_public(tr: dict) -> dict:
    return {k: v for k, v in tr.items() if k not in ("reps", "failed")}


def _diff_public(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("reps", "failed")}


def fit_summary(fit: dict, bands, m: dict, quantities=M.DERIVED_NAMES, label=None) -> dict:
    """Band records, and trends and differences when the fit covers all 8 bands.

    If some of the 8 bands have no point file, trends and differences are computed from the
    bands available (missing ones are dropped like any unusable band) and flagged with
    ``bands_missing``, as the section 7 tests are.
    """
    rec = {"bands": {str(b): _band_record(fit.get(b), label) for b in bands}}
    if tuple(bands) == BANDS:
        rec["trends"] = {q: _trend_public(trend(m, {b: _bq(fit, b, q) for b in BANDS}))
                         for q in quantities}
        rec["differences"] = {q: _diff_public(band_difference(_bq(fit, HIGH_BAND, q),
                                                              _bq(fit, LOW_BAND, q)))
                              for q in quantities}
        rec["bands_missing"] = [b for b in BANDS if fit.get(b) is None]
    else:
        rec["trends"] = None
        rec["differences"] = None
        rec["trends_note"] = "not computed: the fit does not cover all 8 bands"
    return rec


def month_tests(fit: dict, m: dict, b_allowed: bool = True, b_reason: str | None = None) -> dict:
    """Section 7 tests for one month's primary fit."""
    out = {}
    for hyp, qs in HYPOTHESES.items():
        trends = {q: trend(m, {b: _bq(fit, b, q) for b in BANDS}) for q in qs}
        p_in = {q: (trends[q]["p"] if trends[q].get("available") else None) for q in qs}
        adj = holm(p_in)
        res = {}
        for q in qs:
            a = test_a(trends[q], adj[q])
            diff = band_difference(_bq(fit, HIGH_BAND, q), _bq(fit, LOW_BAND, q))
            b = test_b(diff, b_allowed, b_reason)
            res[q] = {"A": a, "B": b, **classify(a, b)}
        out[hyp] = {"quantities": res,
                    "status": hypothesis_status({q: res[q]["effect"] for q in qs})}
    out["bands_missing"] = [b for b in BANDS if fit.get(b) is None]
    return out


def sensitivity_statistic(fit: dict | None, m: dict, q: str, test: str) -> float | None:
    """The statistic of ``test`` for ``q`` in a sensitivity fit, or None if it cannot be
    computed (see ``robustness_statistic``)."""
    if fit is None:
        return None
    return robustness_statistic({b: _bq(fit, b, q) for b in BANDS}, m, test)


def s7_swap(primary: dict, s7: dict, m: dict, quantities=TESTED) -> dict:
    """Tested quantities' trends with band 7's replicates replaced by S7's (item 8)."""
    out = {}
    s7b = s7.get(TOP_BAND) if s7 else None
    for q in quantities:
        full = {b: _bq(primary, b, q) for b in BANDS}
        if any(v is None for v in full.values()):
            out[q] = {"status": "not computed", "reason": "primary bands missing"}
            continue
        if s7b is None:
            out[q] = {"status": "not computed", "reason": "S7 band 7 missing"}
            continue
        checks = {b: usable_for_trend(full[b]) for b in BANDS}
        usable = [b for b in BANDS if checks[b][0]]
        var = {b: checks[b][2] for b in usable}
        swapped = {b: full[b].head(S7_SWAP_N) for b in BANDS}
        s = s7b.q[q]
        swapped[TOP_BAND] = BandQ(full[TOP_BAND].point, s.reps[:S7_SWAP_N],
                                  s.failed[:S7_SWAP_N],
                                  s.complete and s.reps.size >= S7_SWAP_N,
                                  full[TOP_BAND].insufficient)
        tr = trend(m, swapped, var=var, usable=usable)
        out[q] = _trend_public(tr)
    return out


def s7_summary(primary: dict, s7: dict, m: dict) -> dict:
    s7b = s7.get(TOP_BAND)
    pb = primary.get(TOP_BAND)
    widths = {}
    if s7b is not None and pb is not None:
        for q in M.DERIVED_NAMES:
            a = interval(s7b.q[q].reps, s7b.q[q].failed, s7b.q[q].complete)
            b = interval(pb.q[q].reps, pb.q[q].failed, pb.q[q].complete)
            if a["available"] and b["available"] and b["hi"] > b["lo"]:
                widths[q] = (a["hi"] - a["lo"]) / (b["hi"] - b["lo"])
            else:
                widths[q] = None
    return {"band": TOP_BAND, "band_record": _band_record(s7b),
            "width_ratio_to_primary": widths if widths else None,
            "swapped_trends": s7_swap(primary, s7, m),
            "swap_rule": (f"band 7 replicates 0..{S7_SWAP_N - 1} from S7; other bands' primary "
                          f"replicates 0..{S7_SWAP_N - 1}; primary weights and usable bands; "
                          "band 7 point value from the primary fit")}


def _diag_summary(root, month) -> dict | None:
    path = Path(root) / "reports" / "diagnostics" / f"pawn-slope-{month}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    bands = {}
    for b in d.get("bands", []):
        rec = {k: b.get(k) for k in ("Q", "df", "p", "I2", "flag", "groups_used",
                                     "groups_failed", "pooled_B_P", "pooled_se")}
        rec["groups"] = [{k: g.get(k) for k in ("shards", "B_P", "se", "date_first",
                                                 "date_last", "games", "games_in_files",
                                                 "positions", "status", "error")}
                         for g in b.get("groups", [])]
        if "holdout_split" in b:
            hs = b["holdout_split"]
            rec["holdout_split"] = {k: hs.get(k) for k in ("first_shards", "rule", "early",
                                                          "later", "difference", "se", "z")}
        bands[str(b["band"])] = rec
    return {"path": path.relative_to(root).as_posix(), "flagged_bands": d.get("flagged_bands"),
            "p_flag": d.get("p_flag"), "bands": bands,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _descriptives(rep_dir, month, ratings) -> dict:
    out = {}
    for b in BANDS:
        point = load_point(rep_dir, month, "primary", b)
        rec = {"label": BAND_LABELS[b], "band_rating": ratings.get(b, {}).get("rating")}
        if point is None:
            rec["status"] = "missing"
        else:
            c = point.get("counts") or {}
            d = c.get("describe_band") or {}
            rec.update({
                "status": "present",
                "draw_rate_all_selected_games": d.get("draw_rate", c.get("draw_rate")),
                "draw_rate_games_with_positions": d.get("draw_rate_games_with_positions"),
                "draw_rate_labels": {
                    "draw_rate_all_selected_games": "headline: over all selected games of the "
                    "band, including games that gave no position",
                    "draw_rate_games_with_positions": "over games with at least one position"},
                "games": d.get("games", c.get("games")),
                "games_with_positions": d.get("games_with_positions",
                                              c.get("games_with_positions")),
                "positions": d.get("positions", c.get("positions")),
                "white_score": d.get("white_score", c.get("white_score")),
                "games_by_class": d.get("games_by_class"),
                "positions_by_class": d.get("positions_by_class"),
                "positions_by_phase": d.get("positions_by_phase"),
                "positions_by_pattern": d.get("positions_by_pattern"),
                "games_by_pattern": d.get("games_by_pattern", c.get("games_by_pattern")),
                "positions_excluded_null_clock": point.get("n_excluded_null_clock"),
            })
        out[str(b)] = rec
    return out


def _hash_tree(path: Path) -> dict:
    """One SHA-256 over the sorted relative listing and contents of a directory."""
    h = hashlib.sha256()
    n = 0
    if path.exists():
        for p in sorted(x for x in path.rglob("*") if x.is_file()):
            rel = p.relative_to(path).as_posix()
            if any(part.startswith(".") for part in rel.split("/")):
                continue
            data = p.read_bytes()
            h.update(rel.encode() + b"\0" + str(len(data)).encode() + b"\0")
            h.update(hashlib.sha256(data).digest())
            n += 1
    return {"sha256": h.hexdigest(), "files": n}


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _seeds(rep_dir) -> dict:
    out = {}
    for month in MONTHS:
        for fit_id in SN.FIT_IDS:
            p = BS.fit_dir(rep_dir, month, fit_id) / "seeds.json"
            if p.exists():
                out.setdefault(month, {})[fit_id] = json.loads(p.read_text())
    return {"scheme": {"entropy": BS.FIXED_ENTROPY, "scheme_version": BS.SEED_SCHEME_VERSION,
                       "spawn_key": "(month_int, fit_index, band, replicate)",
                       "fit_ids": list(SN.FIT_IDS)},
            "seeds_json": out}


def _versions() -> dict:
    import matplotlib
    import pandas
    import scipy
    import statsmodels

    return {**library_versions(), "pandas": pandas.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__}


def primary_status(rep_dir) -> list[dict]:
    """Primary sets that are missing or incomplete (both months, bands 0-7)."""
    n = SN.get_spec("primary").n_resamples
    bad = []
    for month in MONTHS:
        for b in BANDS:
            point = load_point(rep_dir, month, "primary", b)
            reps = load_reps(rep_dir, month, "primary", b, n)
            problems = []
            if point is None:
                problems.append("point file missing")
            if reps is None:
                problems.append("no replicate batches")
            elif not reps.complete:
                problems.append(f"replicates incomplete: missing {len(reps.missing)}, repeated "
                                f"{len(reps.duplicates)}, beyond {n}: {len(reps.extra)}")
            if problems:
                bad.append({"month": month, "band": b, "problems": problems})
    return bad


def s8_bands(root, rep_dir, month, fit_id) -> dict:
    """Eligible S8 bands (``sensitivity.get_spec(fit_id).bands``, from the committed games
    files) against the point files present."""
    present = point_bands_present(rep_dir, month, fit_id)
    try:
        eligible = [int(b) for b in SN.get_spec(fit_id).bands(root, month)]
        error = None
    except Exception as exc:  # noqa: BLE001 - reported, the build goes on with the files
        eligible, error = None, f"{type(exc).__name__}: {exc}"
    if eligible is None:
        bands = present
    else:
        bands = sorted(set(eligible) | set(present))
    return {"bands": bands, "eligible": eligible, "present": present, "eligibility_error": error,
            "missing": [] if eligible is None else [b for b in eligible if b not in present],
            "ineligible_point_files": [] if eligible is None
            else [b for b in present if b not in eligible]}


def build_report(root, rep_dir=None, *, allow_incomplete: bool = False,
                 allow_dirty: bool = False, allow_dirty_points: bool = False,
                 created_utc: str | None = None) -> tuple[dict, dict]:
    """Assemble report.json content. Returns (report, figure data)."""
    root = Path(root)
    rep_dir = Path(rep_dir) if rep_dir is not None else root / "data" / "replicates"
    commit = code_commit()
    if commit.get("dirty") is not False and not allow_dirty:
        raise RuntimeError(f"working tree is dirty or its state is unknown ({commit}); commit "
                           "first or pass --allow-dirty")
    created = resolve_created_utc(created_utc)
    dirty_points = dirty_point_files(rep_dir)
    if dirty_points and not allow_dirty_points:
        names = [f"{d['month']} {d['fit_id']} band {d['band']}" for d in dirty_points]
        raise InputError(f"point files written from a dirty or unknown tree: {names}; pass "
                         "--allow-dirty-points to list them in the report")
    incomplete = primary_status(rep_dir)
    if incomplete and not allow_incomplete:
        raise RuntimeError("primary replicate sets missing or incomplete (use "
                           f"--allow-incomplete to mark the report incomplete): {incomplete}")
    mix = M.load_reference_mix(root)

    lines = {mo: load_manifest_lines(root, mo) for mo in MONTHS}
    ratings = {mo: band_ratings(lines[mo]) for mo in MONTHS}
    m = {mo: {b: ratings[mo][b]["m"] for b in BANDS} for mo in MONTHS}
    games = {mo: games_per_band(lines[mo]) for mo in MONTHS}

    fits: dict[str, dict[str, dict]] = {}
    for fit_id in SN.FIT_IDS:
        spec = SN.get_spec(fit_id)
        for mo in spec.months():
            s8 = None
            if fit_id.startswith("S8"):
                s8 = s8_bands(root, rep_dir, mo, fit_id)
                bands = s8["bands"]
            elif fit_id in ("S6", "S7"):
                bands = [TOP_BAND]
            else:
                bands = list(BANDS)
            fits.setdefault(fit_id, {})[mo] = {
                "bands": bands, "s8": s8,
                "data": load_fit(rep_dir, mo, fit_id, bands, mix, spec.n_resamples)}

    # holdout test B rule
    half = QUOTA / 2
    hold_b_allowed, hold_b_reason = holdout_b_rule(games[HOLDOUT_MONTH])

    prim = {mo: fits["primary"][mo]["data"] for mo in MONTHS}
    tests = {MAIN_MONTH: month_tests(prim[MAIN_MONTH], m[MAIN_MONTH]),
             HOLDOUT_MONTH: month_tests(prim[HOLDOUT_MONTH], m[HOLDOUT_MONTH],
                                        hold_b_allowed, hold_b_reason)}

    replication, robust, item8, headlines = {}, {}, {}, {}
    s2 = fits["S2"][MAIN_MONTH]["data"]
    s3 = fits["S3"][MAIN_MONTH]["data"]
    for hyp, qs in HYPOTHESES.items():
        mt, ht = tests[MAIN_MONTH][hyp]["quantities"], tests[HOLDOUT_MONTH][hyp]["quantities"]
        rep_q = {}
        for q in qs:
            r = replicate_effect(mt[q], ht[q]) if mt[q]["effect"] else \
                {"replicated": False, "tests": [], "notes": ["no effect in the main month"]}
            rep_q[q] = r
            if r["replicated"]:
                per_test = {}
                for t in r["tests"]:
                    stat = mt[q]["A"]["slope"] if t == "A" else mt[q]["B"]["difference"]
                    per_test[t] = robustness(stat, {
                        "S2": sensitivity_statistic(s2, m[MAIN_MONTH], q, t),
                        "S3": sensitivity_statistic(s3, m[MAIN_MONTH], q, t)})
                robust[q] = {"label": combine_robustness([v["label"] for v in per_test.values()]),
                             "by_test": per_test}
        replication[hyp] = {"quantities": rep_q}
        headlines[hyp] = headline({q: mt[q]["effect"] for q in qs},
                                  {q: rep_q[q]["replicated"] for q in qs})
        replication[hyp]["headline"] = headlines[hyp]

    for mo in MONTHS:
        for q in HYPOTHESES["H1b"]:
            if not tests[mo]["H1b"]["quantities"][q]["effect"]:
                continue
            ratios = ratio_movement(
                {rq: trend(m[mo], {b: _bq(prim[mo], b, rq) for b in BANDS}) for rq in RATIOS},
                {rq: band_difference(_bq(prim[mo], HIGH_BAND, rq), _bq(prim[mo], LOW_BAND, rq))
                 for rq in RATIOS})
            item8.setdefault(mo, {})[q] = {
                "ratios": ratios, "any_ratio_moves": any(r["moves"] for r in ratios.values()),
                "pawn_value_only": not any(r["moves"] for r in ratios.values())}

    sens = {}
    for fit_id, by_month in fits.items():
        for mo, f in by_month.items():
            label = None
            if fit_id in CLASS_LABEL:
                label = f"at Class = {CLASS_LABEL[fit_id]}, reference phase mix"
            data, bands = f["data"], f["bands"]
            note = None
            if fit_id == "S8-blitz" and not f["s8"]["present"]:
                # reported through S2: the same fit (blitz games, no class terms)
                bands = f["s8"]["eligible"] if f["s8"]["eligible"] is not None else list(BANDS)
                data = fits["S2"][mo]["data"]
                note = S8_SAME_AS_S2_NOTE
            rec = fit_summary(data, bands, m[mo], label=label)
            if f["s8"] is not None:
                rec["bands_expected"] = f["s8"]["eligible"]
                rec["s8_bands"] = {k: f["s8"][k] for k in ("eligible", "present", "missing",
                                                           "ineligible_point_files",
                                                           "eligibility_error")}
                for b in f["s8"]["ineligible_point_files"]:
                    rec["bands"][str(b)]["flag"] = "point file for a band that is not eligible"
            else:
                rec["bands_expected"] = bands
            if note:
                rec["source"] = "S2"
                rec["note"] = note
            if label:
                rec["label"] = label
            spec = SN.get_spec(fit_id)
            rec["spec"] = {"n_resamples": spec.n_resamples, "estimator": spec.estimator,
                           "resample_unit": spec.resample_unit, "class_terms": spec.class_terms,
                           "clock": spec.clock, "description": spec.description}
            sens.setdefault(fit_id, {})[mo] = rec

    s5 = {}
    sw, sh = fits["S5-without"][MAIN_MONTH]["data"], fits["S5-with"][MAIN_MONTH]["data"]
    for b in BANDS:
        row = {}
        for q in M.DERIVED_NAMES:
            cells = {}
            for name, f in (("S5-without", sw), ("S5-with", sh)):
                bs = f.get(b)
                cells[name] = None if bs is None else _value_record(bs.q[q], bs,
                                                                    bs.q[q].insufficient)
            row[q] = cells
        s5[str(b)] = row

    s7 = {mo: s7_summary(prim[mo], fits["S7"][mo]["data"], m[mo]) for mo in MONTHS}

    primary_out = {}
    for mo in MONTHS:
        primary_out[mo] = fit_summary(prim[mo], list(BANDS), m[mo])

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": created,
        "term": TERM,
        "units": UNITS,
        "licence": LICENCE,
        "limits": LIMITS_NOTE,
        "complete": not incomplete,
        "allow_dirty": bool(allow_dirty),
        "allow_dirty_points": bool(allow_dirty_points),
        "dirty_point_files": dirty_points,
        "allow_incomplete": bool(allow_incomplete),
        "incomplete_primary_sets": incomplete,
        "months": {"main": MAIN_MONTH, "holdout": HOLDOUT_MONTH},
        "bands": {str(b): BAND_LABELS[b] for b in BANDS},
        "band_ratings": {mo: {str(b): v for b, v in ratings[mo].items()} for mo in MONTHS},
        "games_per_band": {mo: {str(b): v for b, v in games[mo].items()} for mo in MONTHS},
        "reference_mix": {k: mix[k] for k in ("wR", "wM", "wL", "sha256", "path")},
        "settings": {
            "glm": M.GLM_SETTINGS, "ordered_logit": SN.ORDERED_LOGIT_SETTINGS,
            "rules": {"alpha": ALPHA, "material_threshold_pawns": MATERIAL,
                      "fail_share_max": FAIL_SHARE_MAX, "percentiles": list(PERCENTILES),
                      "percentile_method": "numpy linear",
                      "variance_ddof": 1, "min_trend_bands": MIN_TREND_BANDS,
                      "test_b_bands": [LOW_BAND, HIGH_BAND], "quota": QUOTA,
                      "holdout_half_quota": half, "hypotheses": HYPOTHESES,
                      "multiplicity": "Holm within each hypothesis; unavailable slope p = 1",
                      "test_a": "adjusted p < 0.05 and 95% interval excludes zero",
                      "s7_swap_replicates": S7_SWAP_N,
                      "item10": RULES_ITEM10},
        },
        "seeds": _seeds(rep_dir),
        "code_commit": commit,
        "library_versions": _versions(),
        "inputs": {
            "replicates": _hash_tree(rep_dir),
            "manifests": {p.name: _file_sha(p) for p in sorted((root / "manifests").glob("*"))
                          if p.is_file()},
        },
        "descriptives": {mo: _descriptives(rep_dir, mo, ratings[mo]) for mo in MONTHS},
        "diagnostics": {mo: _diag_summary(root, mo) for mo in MONTHS},
        "primary": primary_out,
        "tests": tests,
        "holdout_test_b": {"run": hold_b_allowed, "reason": hold_b_reason,
                           "note": None if hold_b_allowed else "only test A can replicate"},
        "replication": replication,
        "headlines": headlines,
        "robustness": robust,
        "ratios_item8": item8,
        "sensitivities": sens,
        "s5_side_by_side": {"month": MAIN_MONTH, "bands": s5},
        "s7": s7,
    }
    figdata = {"primary": primary_out, "ratings": ratings, "descriptives": report["descriptives"]}
    return report, figdata


REPO = Path(__file__).resolve().parents[2]


def commit_time() -> str | None:
    """Committer timestamp of HEAD (``git log -1 --format=%cI``), or None."""
    try:
        r = subprocess.run(["git", "log", "-1", "--format=%cI"], cwd=REPO, capture_output=True,
                           text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def resolve_created_utc(explicit: str | None = None) -> str:
    """created_utc: an explicit value, else the code commit's timestamp, else
    SOURCE_DATE_EPOCH. Never the wall clock, so a rebuild is byte-identical."""
    if explicit:
        return explicit
    t = commit_time()
    if t:
        return t
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        return datetime.fromtimestamp(int(epoch), UTC).isoformat()
    raise RuntimeError("cannot fix created_utc: no git commit time; pass --created-utc or set "
                       "SOURCE_DATE_EPOCH")


# =========================================================================== output


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def dumps_report(report: dict) -> bytes:
    return (json.dumps(_clean(report), indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


# figures ------------------------------------------------------------------

# Okabe-Ito-style colourblind-safe pair for two series; single series use the first.
C_MAIN, C_HOLD, C_INSUF = "#0072B2", "#E69F00", "#666666"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SVG_SALT = "piecevalue-report"


def _setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": SVG_SALT, "svg.fonttype": "path",
                         "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, out_dir: Path, name: str) -> list[str]:
    fig.savefig(out_dir / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(out_dir / f"{name}.svg", metadata={"Date": None, "Creator": None})
    return [f"{name}.png", f"{name}.svg"]


TITLES = {"v_N": "knight", "v_B": "bishop", "v_R": "rook", "v_Q": "queen",
          "imb_bishop_pair": "bishop pair", "imb_exchange": "exchange",
          "imb_minors_vs_rook": "two minors vs rook", "imb_queen_vs_rooks": "queen vs two rooks"}
M_POINT, M_INSUF, M_FAILED = "o", "x", "s"


def _series(primary_month: dict, q: str) -> dict:
    """Per band: plotted points (with interval or not), insufficient and fit-failed bands."""
    out = {"x": [], "y": [], "lo": [], "hi": [], "insufficient": [], "failed": []}
    for b in BANDS:
        rec = primary_month["bands"][str(b)]
        if rec.get("status") != "present":
            continue
        c = rec["quantities"][q]
        if c["insufficient_data"]:
            out["insufficient"].append(b)
            continue
        if c["point"] is None or not math.isfinite(c["point"]):
            out["failed"].append(b)
            continue
        iv = c["interval"]
        out["x"].append(b)
        out["y"].append(c["point"])
        out["lo"].append(iv["lo"] if iv["available"] else math.nan)
        out["hi"].append(iv["hi"] if iv["available"] else math.nan)
    return {k: np.array(v, dtype=float) if k in ("x", "y", "lo", "hi") else v
            for k, v in out.items()}


def _panel(ax, primary_month, q, color, offset=0.0):
    sr = _series(primary_month, q)
    x, y, lo, hi = sr["x"], sr["y"], sr["lo"], sr["hi"]
    if x.size:
        has = np.isfinite(lo) & np.isfinite(hi)
        ax.errorbar(x[has] + offset, y[has], yerr=[y[has] - lo[has], hi[has] - y[has]],
                    fmt=M_POINT, ms=5, color=color, elinewidth=1.2, capsize=2)
        if (~has).any():
            ax.plot(x[~has] + offset, y[~has], M_POINT, ms=5, mfc="white", mec=color, mew=1.5)
    # markers without a value sit on the bottom edge of the panel
    for bands, marker, kw in ((sr["insufficient"], M_INSUF, {"mew": 1.8}),
                              (sr["failed"], M_FAILED, {"mfc": "white", "mew": 1.5})):
        for b in bands:
            ax.plot([b + offset], [0.04], marker=marker, color=color, mec=color, ms=7,
                    transform=ax.get_xaxis_transform(), clip_on=False, linestyle="none", **kw)
    ax.set_xticks(list(BANDS))
    ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=45, ha="right", fontsize=7)
    ax.set_xlim(-0.5, N_BANDS - 0.5)
    ax.set_xlabel("rating band", fontsize=8)
    ax.set_title(TITLES.get(q, q), fontsize=9, color=INK)


def _legend(fig, series: list[tuple[str, str]]):
    """Figure legend explaining every marker; ``series``: (label, colour)."""
    from matplotlib.lines import Line2D

    handles = []
    for label, color in series:
        handles.append(Line2D([], [], marker=M_POINT, color=color, linestyle="-", lw=1.2, ms=5,
                              label=f"{label}: point and 95% interval"))
    grey = series[0][1] if len(series) == 1 else C_INSUF
    handles += [
        Line2D([], [], marker=M_POINT, color=grey, mfc="white", linestyle="none", ms=5,
               label="interval unavailable (> 1% failed or incomplete)"),
        Line2D([], [], marker=M_INSUF, color=grey, linestyle="none", ms=7, mew=1.8,
               label="insufficient data (sparse pattern; no value)"),
        Line2D([], [], marker=M_FAILED, color=grey, mfc="white", linestyle="none", ms=7,
               label="fit failed (not converged or NaN coefficient; no value)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 3),
               frameon=False, fontsize=7)


def make_figures(report: dict, out_dir) -> list[str]:
    """Write the four section 8 figures as PNG (dpi 200) and SVG; returns file names."""
    plt = _setup_mpl()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pm = report["primary"]
    ylabel = f"{TERM} (pawns)"
    written = []

    for name, qs, what in (("piece-values-by-band", HYPOTHESES["H1b"],
                            "Pawn-normalised piece values"),
                           ("imbalance-values-by-band", HYPOTHESES["H2"], "Imbalance values")):
        fig, axes = plt.subplots(1, 4, figsize=(11, 4.2), layout="constrained")
        for ax, q in zip(axes, qs):
            _panel(ax, pm[MAIN_MONTH], q, C_MAIN)
        axes[0].set_ylabel(ylabel)
        fig.suptitle(f"{what} by rating band, {MAIN_MONTH} ({TERM})", color=INK)
        _legend(fig, [(MAIN_MONTH, C_MAIN)])
        written += _save(fig, out_dir, name)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, ("draw_rate_all_selected_games",
                                     "draw_rate_games_with_positions"),
                              ("all selected games (headline)", "games with a position")):
        for mo, color, off in ((MAIN_MONTH, C_MAIN, -0.1), (HOLDOUT_MONTH, C_HOLD, 0.1)):
            d = report["descriptives"][mo]
            xs = [b for b in BANDS if d[str(b)].get(key) is not None]
            ax.plot(np.array(xs) + off, [d[str(b)][key] for b in xs], "o-", color=color, ms=5,
                    lw=2, label=mo)
        ax.set_xticks(list(BANDS))
        ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=45, ha="right", fontsize=7)
        ax.set_xlabel("rating band", fontsize=8)
        ax.set_title(f"Draw rate: {title}", fontsize=9, color=INK)
    axes[0].set_ylabel("draw rate")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Draw rate by rating band", color=INK)
    written += _save(fig, out_dir, "draw-rate-by-band")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(12, 7.2), layout="constrained")
    for ax, q in zip(axes.flat, TESTED):
        _panel(ax, pm[MAIN_MONTH], q, C_MAIN, -0.12)
        _panel(ax, pm[HOLDOUT_MONTH], q, C_HOLD, 0.12)
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel(ylabel)
    fig.suptitle(f"Main ({MAIN_MONTH}) versus holdout ({HOLDOUT_MONTH}), {TERM}", color=INK)
    _legend(fig, [(f"main {MAIN_MONTH}", C_MAIN), (f"holdout {HOLDOUT_MONTH}", C_HOLD)])
    written += _save(fig, out_dir, "main-vs-holdout")
    plt.close(fig)
    return written


def write_report(root, rep_dir=None, out=None, *, allow_incomplete=False, allow_dirty=False,
                 allow_dirty_points=False,
                 created_utc=None) -> dict:
    root = Path(root)
    out = Path(out) if out is not None else root / "reports"
    report, _ = build_report(root, rep_dir, allow_incomplete=allow_incomplete,
                             allow_dirty=allow_dirty, allow_dirty_points=allow_dirty_points,
                             created_utc=created_utc)
    out.mkdir(parents=True, exist_ok=True)
    report["figures"] = sorted(f"figures/{n}" for n in make_figures(report, out / "figures"))
    (out / "report.json").write_bytes(dumps_report(report))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue.report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="rebuild report.json and figures from the committed data")
    b.add_argument("--root", default=".", help="repository root (manifests/, reports/)")
    b.add_argument("--replicates", help="default: <root>/data/replicates")
    b.add_argument("--out", help="default: <root>/reports")
    b.add_argument("--allow-incomplete", action="store_true",
                   help="build even if a primary replicate set is incomplete; marks the report")
    b.add_argument("--allow-dirty-points", action="store_true",
                   help="accept point files whose code.dirty is not false; listed in the report")
    b.add_argument("--allow-dirty", action="store_true",
                   help="build from a dirty working tree; recorded in the report")
    b.add_argument("--created-utc", help="fixed created_utc (default: the code commit's time, "
                   "else SOURCE_DATE_EPOCH)")
    args = ap.parse_args(argv)
    try:
        report = write_report(args.root, args.replicates, args.out,
                              allow_incomplete=args.allow_incomplete,
                              allow_dirty=args.allow_dirty,
                              allow_dirty_points=args.allow_dirty_points,
                              created_utc=args.created_utc)
    except (RuntimeError, M.ReferenceMixError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(args.root) / "reports"
    print(f"wrote {out / 'report.json'} (complete: {report['complete']}) and "
          f"{len(report['figures'])} figure files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

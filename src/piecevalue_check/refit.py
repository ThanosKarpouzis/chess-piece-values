"""Point refits, spot refits of stored bootstrap replicates, the distributional
check and the draw-units check.

Nothing here prints an estimate. Results are returned as dicts; the summaries
hold only pass/fail, counts and |difference| / tolerance ratios.

Replicate weights follow seeds.json: ``SeedSequence(entropy, spawn_key=(month_int,
fit_index, band, replicate))``, ``numpy.random.default_rng``, ``counts =
bincount(rng.integers(0, K, size=K), minlength=K)`` over the K draw units in
ascending order (games by game index, or players by id for S7), game weight =
counts x base weight (S7: counts[white] x counts[black] x base weight). The
unit order for games was established from the point files' fingerprint: its
``game_ids_sha256`` is the SHA-256 of the fit's game indices, ascending, as
little-endian int64 (reproduced by ``fingerprint``).
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import fits as F
from . import load
from .glm import fit_glm
from .ordered import CUT_NAMES, _grad_hess, _terms, fit_ordered, outcome_codes
from .quantities import delta_se, quantities, sparse_status

SPOT_SEED = 20261221
_SPAWN = multiprocessing.get_context("spawn")
COEF_ABS_TOL = 1e-6
COEF_REL_TOL = 2e-6
SD_RATIO_RANGE = (0.8, 1.25)
MEDIAN_SE_FRACTION = 0.25

FINGERPRINT_HASHES = ("game_ids_sha256", "row_game_sha256", "base_weight_sha256",
                      "y_sha256", "names_sha256")
FINGERPRINT_NOT_REPRODUCED = ("X_sha256",)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Data, loaded once per month and band

@dataclass
class BandData:
    month: str
    band: int
    games: pd.DataFrame
    rows: pd.DataFrame
    manifest: list[dict]
    s5_shards: list[int] | None
    reference_mix: dict


def load_band(month: str, band: int, root=None, with_s5: bool | None = None) -> BandData:
    """Games and rows of one band (main sample, plus the S5 files when the month
    has S5 fits)."""
    if with_s5 is None:
        with_s5 = month in F.FITS["S5-with"].months
    games = load.load_games(month, root=root, include_s5=with_s5)
    games = games.loc[games["band"] == band].reset_index(drop=True)
    rows = load.load_rows(month, root=root, include_s5=with_s5, bands=[band])
    mix = load.load_reference_mix(root=root)
    return BandData(month=month, band=band, games=games, rows=rows,
                    manifest=load.load_manifest(month, root),
                    s5_shards=F.s5_shards(month, root) if with_s5 else None,
                    reference_mix={k: mix[k] for k in ("wR", "wM", "wL")})


def selection(bd: BandData, fit_id: str) -> F.Selection:
    return F.select(F.resolve(fit_id), bd.month, bd.band, bd.games, bd.rows,
                    manifest=bd.manifest, s5_shard_list=bd.s5_shards)


# ---------------------------------------------------------------------------
# Fingerprint

def fingerprint(sel: F.Selection, names: list[str]) -> dict:
    """Counts and the hashes whose construction was reproduced from the field
    names: game ids ascending (<i8), each row's index into them (<i8), base
    weight per game (<f8), y per row (<f8), json.dumps(names). X_sha256 was not
    reproduced (tried C and F order, float64 and float32, -0.0 normalised)."""
    d = sel.design
    return {"games": int(len(sel.game_ids)), "rows": int(len(d.game)),
            "game_ids_sha256": _sha(sel.game_ids.astype("<i8").tobytes()),
            "row_game_sha256": _sha(sel.row_game.astype("<i8").tobytes()),
            "base_weight_sha256": _sha(sel.base_weight.astype("<f8").tobytes()),
            "y_sha256": _sha(d.y.astype("<f8").tobytes()),
            "names_sha256": _sha(json.dumps(list(names)).encode())}


def compare_fingerprint(mine: dict, stored: dict) -> dict:
    out = {"games": mine["games"] == stored.get("games"),
           "rows": mine["rows"] == stored.get("rows")}
    for k in FINGERPRINT_HASHES:
        out[k] = mine[k] == stored.get(k)
    out["all_match"] = all(out.values())
    out["not_compared"] = list(FINGERPRINT_NOT_REPRODUCED)
    return out


# ---------------------------------------------------------------------------
# Ordered-logit cluster-robust covariance

def ordered_cluster_cov(X: np.ndarray, y: np.ndarray, params: np.ndarray, names: list[str],
                        weights: np.ndarray, groups: np.ndarray) -> np.ndarray | None:
    """Cluster-robust sandwich H^-1 B H^-1 for the ordered logit at ``params``
    (slopes then the two cuts), B the sum over clusters of the outer products of
    the per-cluster weighted score sums, times G/(G-1) (N-1)/(N-K) with N the
    positive-weight rows (the GLM's factor). Removed (NaN) slopes get NaN rows.
    Returns None if the Hessian is singular."""
    w = np.asarray(weights, dtype=float)
    pos = w > 0
    X, w, g = np.asarray(X, float)[pos], w[pos], np.asarray(groups)[pos]
    cat = outcome_codes(np.asarray(y)[pos])
    k_all = X.shape[1]
    slopes = params[:k_all]
    keep = np.isfinite(slopes)
    Xk = X[:, keep]
    k = Xk.shape[1]
    beta, cuts = slopes[keep], params[k_all:]
    _, la, lb, *_ = _terms(beta, cuts, Xk, cat)
    S = np.empty((len(w), k + 2))
    S[:, :k] = -Xk * (la + lb)[:, None]
    for j in range(2):
        S[:, k + j] = la * (cat == j) + lb * (cat == j + 1)
    S *= w[:, None]
    _, _, H = _grad_hess(beta, cuts, Xk, cat, w)
    try:
        Hinv = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        return None
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    Sg = np.empty((G, k + 2))
    for j in range(k + 2):
        Sg[:, j] = np.bincount(inv, weights=S[:, j], minlength=G)
    n, kk = len(w), k + 2
    if G <= 1 or n - kk <= 0:
        return None
    cov_small = G / (G - 1) * (n - 1) / (n - kk) * Hinv @ (Sg.T @ Sg) @ Hinv
    idx = np.concatenate([np.flatnonzero(keep), [k_all, k_all + 1]])
    cov = np.full((k_all + 2, k_all + 2), np.nan)
    cov[np.ix_(idx, idx)] = cov_small
    return cov


# ---------------------------------------------------------------------------
# Point refit

def _fit(sel: F.Selection, game_weight: np.ndarray, mode: str,
         start_params: np.ndarray | None = None, covariance: bool = True):
    d = sel.design
    rw = sel.row_weights(game_weight)
    if sel.fit.model == "ordered":
        res = fit_ordered(d.X, d.y, d.names, weights=rw, mode=mode, start_params=start_params)
        cov = None
        if covariance and res.converged:
            cov = ordered_cluster_cov(d.X, d.y, res.params, d.names, rw, d.game)
        return res, cov
    res = fit_glm(d.X, d.y, d.names, weights=rw, groups=d.game if covariance else None,
                  mode=mode, start_params=start_params)
    return res, res.cov_cluster


def point_refit(month: str, fit_id: str, band: int, root=None, bd: BandData | None = None,
                mode: str = "tight") -> dict:
    """Refit one (month, fit, band) on the full data with the checker's code."""
    t0 = time.time()
    fit = F.resolve(fit_id)
    bd = bd or load_band(month, band, root)
    sel = selection(bd, fit.id)
    res, cov = _fit(sel, sel.base_weight, mode)
    first_mode_converged, used_mode = bool(res.converged), mode
    if not res.converged and res.error is None and mode == "tight":
        # The tight rule (relative change < 1e-12) can stall at rounding level;
        # fall back to the pipeline rule from the default start and record it.
        res, cov = _fit(sel, sel.base_weight, "pipeline")
        used_mode = "pipeline (tight not reached)"
    names = list(res.names)
    se = np.sqrt(np.diag(cov)) if cov is not None else np.full(len(names), np.nan)
    mix = bd.reference_mix
    q = quantities(dict(zip(names, res.params.tolist())), class_terms=fit.class_terms, **mix)
    q_se = (delta_se(res.params, cov, names, class_terms=fit.class_terms, **mix)
            if cov is not None else {k: math.nan for k in q})
    sparse = sparse_status(sel.rows.loc[sel.design.row_mask].assign(
        game=sel.design.game), weights=sel.row_weights(sel.base_weight))
    try:
        stored = load.load_point(month, fit.id, band, root)
        fp = compare_fingerprint(fingerprint(sel, stored.get("names", names)),
                                 stored.get("fingerprint", {}))
        names_match = stored.get("names") == names
        sm = sparse_match(sparse, stored.get("sparse"))
    except FileNotFoundError:
        fp, names_match, sm = None, None, None
    return {"month": month, "fit": fit_id, "fitted_as": fit.id, "band": band,
            "mode": used_mode, "tight_converged": first_mode_converged if mode == "tight"
            else None,
            "names": names, "params": dict(zip(names, res.params.tolist())),
            "se": dict(zip(names, se.tolist())), "se_kind": (
                "cluster-robust (games)" if cov is not None else "unavailable"),
            "quantities": q, "quantities_se": q_se, "sparse": sparse,
            "converged": bool(res.converged), "iterations": int(res.iterations),
            "separation": getattr(res, "separation", None), "error": res.error,
            "zero_columns": list(res.zero_columns),
            "counts": sel.counts(), "n_units": sel.n_units,
            "fingerprint_match": fp, "sparse_match": sm,
            "names_match_point_file": names_match,
            "seconds": round(time.time() - t0, 2)}


def sparse_match(mine: dict, stored: dict | None) -> dict | None:
    """Per pattern, whether the checker's ``sufficient`` flag equals the point
    file's; ``all_match`` over the four patterns. None without a stored field."""
    if not isinstance(stored, dict):
        return None
    out = {}
    for pat, rec in mine.items():
        s = stored.get(pat)
        out[pat] = isinstance(s, dict) and "sufficient" in s and \
            bool(s["sufficient"]) == bool(rec["sufficient"])
    out["all_match"] = all(out.values())
    return out


def definitions(months=load.MONTHS, fit_ids=None, root=None) -> list[tuple[str, str, int]]:
    """All (month, fit, band) of the fitted definitions (aliases left out)."""
    out = []
    games_cache: dict[str, pd.DataFrame] = {}
    for fid in fit_ids or F.fitted_ids():
        f = F.FITS[fid]
        if f.alias_of:
            continue
        for m in months:
            if m not in f.months:
                continue
            if f.bands is None and m not in games_cache:
                games_cache[m] = load.load_games(m, root=root, columns=["game", "band", "cls"])
            for b in F.bands_for(f, games_cache.get(m), m, root):
                out.append((m, fid, b))
    return out


def _band_task(args) -> list[dict]:
    month, band, fit_ids, root, mode = args
    bd = load_band(month, band, root)
    out = []
    for fid in fit_ids:
        try:
            out.append(point_refit(month, fid, band, root, bd=bd, mode=mode))
        except Exception as e:  # recorded, never silent
            out.append({"month": month, "fit": fid, "band": band, "converged": False,
                        "error": f"{type(e).__name__}: {e}"})
    return out


def run_point_refits(months=load.MONTHS, fit_ids=None, processes: int = 4, root=None,
                     mode: str = "tight") -> list[dict]:
    """Point refits of every definition, grouped by (month, band) so each worker
    loads a band once."""
    defs = definitions(months, fit_ids, root)
    groups: dict[tuple[str, int], list[str]] = {}
    for m, fid, b in defs:
        groups.setdefault((m, b), []).append(fid)
    tasks = [(m, b, fids, root, mode) for (m, b), fids in sorted(groups.items())]
    if processes <= 1:
        res = [_band_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(processes, mp_context=_SPAWN) as ex:
            res = list(ex.map(_band_task, tasks))
    return [r for group in res for r in group]


# ---------------------------------------------------------------------------
# Replicate weights and spot refits

def unit_counts(seeds: dict, band: int, replicate: int, n_units: int) -> np.ndarray:
    """Draw counts of one replicate from the seeds.json documentation."""
    ss = np.random.SeedSequence(int(seeds["seed_sequence"]["entropy"]),
                                spawn_key=(int(seeds["month_int"]), int(seeds["fit_index"]),
                                           int(band), int(replicate)))
    rng = np.random.default_rng(ss)
    return np.bincount(rng.integers(0, n_units, size=n_units), minlength=n_units)


def check_seeds_doc(seeds: dict, fit: F.FitDef) -> dict:
    """The documented fields this code relies on, checked as text."""
    unit_ok = (("games" in seeds.get("units", "") and "PreparedFit.game_ids" in seeds["units"])
               if fit.resample_unit == "game" else "sorted by id" in seeds.get("units", ""))
    gw = seeds.get("game_weight", "")
    gw_ok = (gw == "counts[game] * base_weight[game]" if fit.resample_unit == "game"
             else gw == "counts[white] * counts[black] * base_weight[game]")
    return {
        "fit_index": seeds.get("fit_index") == fit.fit_index and
        seeds.get("fit_ids", [])[fit.fit_index:fit.fit_index + 1] == [fit.id],
        "resample_unit": seeds.get("resample_unit") == fit.resample_unit,
        "draw": seeds.get("draw", "").startswith(
            "counts = bincount(rng.integers(0, K, size=K), minlength=K)"),
        "units": unit_ok, "game_weight": gw_ok,
        "start_params": "NaN entries set to 0" in seeds.get("start_params", ""),
        "spawn_key": seeds.get("seed_sequence", {}).get("spawn_key")
        == "(month_int, fit_index, band, replicate)",
    }


def select_replicates(files: list, per_file: int = 1, total: int | None = None,
                      seed: int = SPOT_SEED) -> list[tuple]:
    """Replicates to refit: ``files`` is a sorted list of (month, fit, band, lo, hi,
    path). At least ``per_file`` per batch file, uniform within its range; with
    ``total``, max(per_file, total // n) per file and the remainder spread over
    files chosen at random. Fixed seed."""
    rng = np.random.default_rng(seed)
    n = len(files)
    k = np.full(n, per_file)
    if total is not None and n:
        k[:] = max(per_file, total // n)
        extra = total - int(k.sum())
        if extra > 0:
            k[rng.choice(n, size=min(extra, n), replace=False)] += 1
    out = []
    for (month, fit, band, lo, hi, path), kk in zip(files, k):
        size = min(int(kk), hi - lo + 1)
        for r in sorted(rng.choice(np.arange(lo, hi + 1), size=size, replace=False).tolist()):
            out.append((month, fit, band, int(r), path))
    return out


def batch_files(months=load.MONTHS, fit_ids=None, root=None) -> list[tuple]:
    out = []
    for fid in fit_ids or F.fitted_ids():
        for m in months:
            if m not in F.FITS[fid].months:
                continue
            d = load.replicate_dir(m, fid, root)
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                mm = load._REPL_RE.match(p.name)
                if mm:
                    out.append((m, fid, int(mm.group(1)), int(mm.group(2)),
                                int(mm.group(3)), str(p)))
    return out


def failed_mask(df: pd.DataFrame) -> np.ndarray:
    """A replicate failed if converged is false or an error is recorded."""
    err = df["error"] if "error" in df else pd.Series([None] * len(df))
    has_err = err.notna().to_numpy() & (err.astype(str).str.len() > 0).to_numpy()
    return ~df["converged"].to_numpy(bool) | has_err


def compare_coefs(mine: np.ndarray, stored: np.ndarray) -> dict:
    """|diff| / tolerance per coefficient, tolerance max(1e-6, 2e-6 |stored|).
    Both NaN matches; one NaN does not."""
    mine = np.asarray(mine, float)
    stored = np.asarray(stored, float)
    tol = np.maximum(COEF_ABS_TOL, COEF_REL_TOL * np.abs(stored))
    both_nan = np.isnan(mine) & np.isnan(stored)
    ratio = np.where(both_nan, 0.0, np.abs(mine - stored) / tol)
    ratio = np.where(np.isnan(ratio), np.inf, ratio)
    return {"match": bool(np.all(ratio <= 1.0)), "max_ratio": float(np.max(ratio)) if
            ratio.size else 0.0, "n_mismatch": int(np.sum(ratio > 1.0))}


def spot_refit(sel: F.Selection, seeds: dict, point: dict, replicate: int,
               stored_row: pd.Series) -> dict:
    """Rebuild one replicate's weights, refit in pipeline mode from the point
    estimate, and compare with the stored row."""
    t0 = time.time()
    counts = unit_counts(seeds, sel.band, replicate, sel.n_units)
    gw = F.game_weights(sel, counts)
    names = list(point["names"])
    sp = np.asarray(point["params"], dtype=float)
    sp = np.where(np.isfinite(sp), sp, 0.0)
    if sel.design.names + (CUT_NAMES if sel.fit.model == "ordered" else []) != names:
        return {"replicate": replicate, "error": "names differ from the point file",
                "match": False}
    res, _ = _fit(sel, gw, "pipeline", start_params=sp, covariance=False)
    stored = stored_row[names].to_numpy(np.float64)
    cmp = compare_coefs(res.params, stored)
    conv_match = bool(res.converged) == bool(stored_row["converged"])
    return {"month": sel.month, "fit": sel.fit.id, "band": sel.band, "replicate": replicate,
            "converged": bool(res.converged), "converged_match": conv_match,
            "coef_match": cmp["match"], "max_ratio": cmp["max_ratio"],
            "n_mismatch": cmp["n_mismatch"], "match": cmp["match"] and conv_match,
            "n_units": sel.n_units, "n_positive_games": int(np.sum(gw > 0)),
            "seconds": round(time.time() - t0, 2)}


def _spot_task(args) -> list[dict]:
    month, band, items, root = args       # items: [(fit, replicate, path)]
    bd = load_band(month, band, root)
    out = []
    by_fit: dict[str, list] = {}
    for fid, r, path in items:
        by_fit.setdefault(fid, []).append((r, path))
    for fid, reps in by_fit.items():
        try:
            fit = F.FITS[fid]
            sel = selection(bd, fid)
            seeds = load.load_seeds(month, fid, root)
            doc = check_seeds_doc(seeds, fit)
            point = load.load_point(month, fid, band, root)
            frames = {p: pd.read_parquet(p) for p in sorted({p for _, p in reps})}
        except Exception as e:
            out += [{"month": month, "fit": fid, "band": band, "replicate": r, "match": False,
                     "error": f"{type(e).__name__}: {e}"} for r, _ in reps]
            continue
        for r, p in reps:
            df = frames[p]
            row = df.loc[df["replicate"] == r].iloc[0]
            try:
                res = spot_refit(sel, seeds, point, r, row)
                res["seeds_doc_ok"] = all(doc.values())
            except Exception as e:
                res = {"month": month, "fit": fid, "band": band, "replicate": r,
                       "match": False, "error": f"{type(e).__name__}: {e}"}
            res["batch"] = p.rsplit("/", 1)[-1]
            out.append(res)
    return out


def run_spot_refits(months=load.MONTHS, fit_ids=None, per_file: int = 1,
                    total: int | None = None, processes: int = 4, root=None,
                    seed: int = SPOT_SEED) -> dict:
    files = batch_files(months, fit_ids, root)
    chosen = select_replicates(files, per_file=per_file, total=total, seed=seed)
    groups: dict[tuple[str, int], list] = {}
    for m, fid, b, r, p in chosen:
        groups.setdefault((m, b), []).append((fid, r, p))
    tasks = [(m, b, items, root) for (m, b), items in sorted(groups.items())]
    if processes <= 1:
        res = [_spot_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(processes, mp_context=_SPAWN) as ex:
            res = list(ex.map(_spot_task, tasks))
    results = [r for g in res for r in g]
    return {"results": results, "summary": spot_summary(results, len(files))}


def spot_summary(results: list[dict], n_files: int | None = None) -> dict:
    ok = [r for r in results if "error" not in r]
    return {"n_refits": len(results), "n_batch_files": n_files,
            "n_errors": len(results) - len(ok),
            "n_match": sum(bool(r.get("match")) for r in results),
            "n_coef_mismatch": sum(not r["coef_match"] for r in ok),
            "n_converged_mismatch": sum(not r["converged_match"] for r in ok),
            "max_ratio": max((r["max_ratio"] for r in ok), default=None),
            "all_match": bool(results) and all(r.get("match") for r in results)}


# ---------------------------------------------------------------------------
# Distributional check

DIST_SKIP = {"S7": "by-player bootstrap; the game-clustered SE is not its comparator"}


def distributional_check(point: dict, replicates: pd.DataFrame) -> dict:
    """Warnings (not mismatches) for one (month, fit, band): replicate SD (ddof 1)
    over non-failed replicates against the checker's cluster-robust SE, warned
    outside [0.8, 1.25]; |median - point| > 0.25 SE warned."""
    fid = point["fitted_as"] if "fitted_as" in point else point["fit"]
    base = {"month": point["month"], "fit": fid, "band": point["band"]}
    if fid in DIST_SKIP:
        return {**base, "skipped": DIST_SKIP[fid], "warnings": []}
    if point.get("se_kind") != "cluster-robust (games)":
        return {**base, "skipped": "no cluster-robust SE for this fit", "warnings": []}
    ok = ~failed_mask(replicates)
    rep = replicates.loc[ok]
    warns, n_checked = [], 0
    for name in point["names"]:
        if name not in rep:
            continue
        se, est = point["se"][name], point["params"][name]
        v = rep[name].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if not (np.isfinite(se) and se > 0 and np.isfinite(est)) or len(v) < 2:
            continue
        n_checked += 1
        ratio = float(np.std(v, ddof=1) / se)
        med = float(abs(np.median(v) - est) / se)
        if not SD_RATIO_RANGE[0] <= ratio <= SD_RATIO_RANGE[1]:
            warns.append({"coef": name, "kind": "sd_ratio", "value": round(ratio, 4)})
        if med > MEDIAN_SE_FRACTION:
            warns.append({"coef": name, "kind": "median_offset_se", "value": round(med, 4)})
    n_med = sum(w["kind"] == "median_offset_se" for w in warns)
    p_med = median_false_alarm_rate(int(ok.sum()))
    return {**base, "n_ok": int(ok.sum()), "n_failed": int((~ok).sum()),
            "n_coefs": n_checked, "warnings": warns,
            "median_offset_false_alarm_rate": p_med,
            "median_offset_expected": p_med * n_checked,
            "median_offset_observed": n_med}


def median_false_alarm_rate(n_replicates: int) -> float:
    """Chance that |median - point| > 0.25 SE from resampling noise alone: the
    median of B draws has SD about sqrt(pi/2) sigma / sqrt(B), so the rate is
    P(|Z| > 0.25 sqrt(B) / sqrt(pi/2)), two-sided (normal approximation, sigma
    taken equal to the SE)."""
    if n_replicates < 2:
        return float("nan")
    z = MEDIAN_SE_FRACTION * math.sqrt(n_replicates) / math.sqrt(math.pi / 2)
    return math.erfc(z / math.sqrt(2))


def distributional_summary(results: list[dict]) -> dict:
    """Observed against expected median-offset warnings over all checked fits."""
    chk = [r for r in results if "skipped" not in r]
    return {"n_checked_fits": len(chk), "n_skipped": len(results) - len(chk),
            "n_coefs": sum(r["n_coefs"] for r in chk),
            "sd_ratio_warnings": sum(w["kind"] == "sd_ratio" for r in chk
                                     for w in r["warnings"]),
            "median_offset_observed": sum(r["median_offset_observed"] for r in chk),
            "median_offset_expected": float(sum(r["median_offset_expected"] for r in chk))}


def run_distributional(points: list[dict], root=None) -> list[dict]:
    out = []
    for p in points:
        if "params" not in p:
            continue
        fid = p.get("fitted_as", p["fit"])
        try:
            rep = load.load_replicates(p["month"], fid, p["band"], root)
        except FileNotFoundError:
            out.append({"month": p["month"], "fit": fid, "band": p["band"],
                        "skipped": "no replicates", "warnings": []})
            continue
        out.append(distributional_check(p, rep))
    return out


# ---------------------------------------------------------------------------
# Draw units

def draw_units(bd: BandData, fit_ids=None, root=None) -> list[dict]:
    """K per fit definition for one band, and for the primary fit whether K
    equals the band's selected games including those with no position."""
    out = []
    band_games = int((bd.games["sample"] == "main").sum())
    with_pos = int(np.isin(bd.games.loc[bd.games["sample"] == "main", "game"],
                           bd.rows["game"]).sum())
    for fid in fit_ids or F.fitted_ids():
        f = F.FITS[fid]
        # bd.games holds only this band's games, but those are all of the band's
        # selected games, so bands_for still decides this band correctly (S8's
        # threshold is on the band's full count of games of the class).
        if f.alias_of or bd.month not in f.months or bd.band not in F.bands_for(f, bd.games):
            continue
        sel = selection(bd, fid)
        rec = {"month": bd.month, "fit": fid, "band": bd.band, "K": sel.n_units,
               "unit": f.resample_unit, "games": int(len(sel.game_ids)),
               "games_without_positions": int(len(sel.game_ids)
                                              - len(np.unique(sel.row_game)))}
        try:
            pt = load.load_point(bd.month, fid, bd.band, root)
            rec["games_equal_fingerprint"] = rec["games"] == pt["fingerprint"]["games"]
            if f.resample_unit == "player":
                rec["K_equal_point_players"] = rec["K"] == pt["counts"].get("players")
        except FileNotFoundError:
            rec["games_equal_fingerprint"] = None
        if fid == "primary":
            rec["band_selected_games"] = band_games
            rec["band_games_with_positions"] = with_pos
            rec["K_includes_games_without_positions"] = (
                sel.n_units == band_games and band_games > with_pos)
        out.append(rec)
    return out

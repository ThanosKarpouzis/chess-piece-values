"""Per-shard-group pawn-slope diagnostic (spec Changes item 8), recomputed.

For each month and band the shards present in the month's manifest and data, in
the order of ``manifests/<month>-plan.json``'s permutation, are grouped: a group
is closed once it holds at least ``MIN_GROUP_GAMES`` (5,000) of the band's games,
and a short last group is merged into the one before it (a lone short group
stays). The primary model (class terms and Clock, unit weights) is fitted on each
group with ``glm.fit_glm`` (tight mode, cluster-robust covariance, clusters =
games, default ``cluster_n``). B_P = bP + wR bP_R + wM bP_M + wL bP_L with the
reference mix of ``manifests/2025-09-reference-mix.json``, its standard error
the linear-combination error from the cluster-robust covariance. A group whose
fit fails (not converged, no covariance, non-finite B_P or se) is ``failed`` and
left out of Q.

Heterogeneity over the used groups: B-bar the inverse-variance mean,
Q = sum (B_g - B-bar)^2 / se_g^2, df = used - 1, p = chi2 survival(Q, df),
I2 = max(0, (Q - df) / Q) (0 when Q = 0), pooled_B_P = B-bar,
pooled_se = (sum 1/se^2)^-1/2, flag if p < P_FLAG (0.01). With one used group
(df = 0): Q = 0, p = 1, I2 = 0, no flag. With no used group the statistics are
None.

Holdout (2024-09) split: groups whose shards are all among the first 16 shards
of the permutation are "early"; the others "later". A group straddling the 16th
shard (some shards within the first 16, some after) is assigned to "later" by
default (``straddle="later"``); the result under the other assignment is stored
beside it as ``holdout_split_straddle_early``. Each side gives the
inverse-variance mean B_P, its se and the group count; difference = early - later,
se = sqrt(se_early^2 + se_later^2), z = difference / se. With no group on one
side the later/difference/se/z entries are None.

Key names mirror report.json ``diagnostics``. Fields the checker cannot derive
(``path``, ``sha256``) are returned as missing.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .design import build_design
from .descriptives import missing
from .glm import fit_glm
from .load import N_BANDS, load_manifest, load_plan, load_reference_mix, shard_files
from .quantities import U_NAMES, linear_map

MIN_GROUP_GAMES = 5000
P_FLAG = 0.01
HOLDOUT_FIRST_SHARDS = 16
HOLDOUT_MONTH = "2024-09"


# ---------------------------------------------------------------------------
# Grouping

def form_groups(shard_games: list[tuple[int, int]], min_games: int = MIN_GROUP_GAMES
                ) -> list[list[int]]:
    """Groups of shards from [(shard, games of the band)] in permutation order.
    A group closes as soon as its game count reaches ``min_games``; a short last
    group is merged into the previous one (it stays alone if it is the only one; a band with no game has no group; shards with no game of the band are not part of any group)."""
    shard_games = [(s, g) for s, g in shard_games if g > 0]   # only contributing shards
    if not shard_games:
        return []
    groups: list[list[int]] = []
    cur: list[int] = []
    n = 0
    for shard, g in shard_games:
        cur.append(shard)
        n += g
        if n >= min_games:
            groups.append(cur)
            cur, n = [], 0
    if cur:
        if groups:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return groups


# ---------------------------------------------------------------------------
# Statistics

def pool(b: np.ndarray, se: np.ndarray) -> tuple[float, float]:
    """Inverse-variance mean and its standard error."""
    w = 1.0 / np.asarray(se, dtype=float) ** 2
    return float(np.sum(w * np.asarray(b, dtype=float)) / w.sum()), float(w.sum() ** -0.5)


def heterogeneity(b, se) -> dict:
    """Cochran's Q, df, p, I2, pooled value and error of the used groups."""
    b = np.asarray(b, dtype=float)
    se = np.asarray(se, dtype=float)
    k = len(b)
    if k == 0:
        return {"Q": None, "df": None, "p": None, "I2": None, "pooled_B_P": None,
                "pooled_se": None, "flag": False, "groups_used": 0}
    bbar, pse = pool(b, se)
    q = float(np.sum((b - bbar) ** 2 / se ** 2))
    df = k - 1
    if df == 0:
        q, p = 0.0, 1.0
    else:
        p = float(stats.chi2.sf(q, df))
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    return {"Q": q, "df": df, "p": p, "I2": i2, "pooled_B_P": bbar, "pooled_se": pse,
            "flag": bool(p < P_FLAG), "groups_used": k}


def _side(groups: list[dict]) -> dict | None:
    if not groups:
        return None
    b, se = pool(np.array([g["B_P"] for g in groups]), np.array([g["se"] for g in groups]))
    return {"B_P": b, "groups": len(groups), "se": se}


def holdout_split(groups: list[dict], perm_position: dict[int, int],
                  first_shards: int = HOLDOUT_FIRST_SHARDS, straddle: str = "later") -> dict:
    """Early (within the first ``first_shards`` shards of the permutation) against
    later used groups; ``perm_position`` maps shard -> index in the permutation.
    ``straddle`` says where a group with shards on both sides goes."""
    if straddle not in ("later", "early"):
        raise ValueError(straddle)
    early, later = [], []
    for g in groups:
        if g["status"] != "ok":
            continue
        inside = [perm_position[s] < first_shards for s in g["shards"]]
        if all(inside) or (straddle == "early" and any(inside)):
            early.append(g)
        else:
            later.append(g)
    e, l = _side(early), _side(later)
    out = {"first_shards": first_shards,
           "rule": (f"a group is early if all its shards are among the first {first_shards} "
                    f"shards of the permutation; later otherwise; a group straddling the "
                    f"boundary is assigned to {straddle}; failed groups are left out"),
           "early": e, "later": l, "difference": None, "se": None, "z": None}
    if e is not None and l is not None:
        d = e["B_P"] - l["B_P"]
        se = math.sqrt(e["se"] ** 2 + l["se"] ** 2)
        out.update(difference=d, se=se, z=d / se)
    return out


# ---------------------------------------------------------------------------
# Fitting one group

def reference_slope_row(names: list[str], wR: float, wM: float, wL: float) -> np.ndarray:
    return linear_map(names, wR, wM, wL, class_terms=True)[U_NAMES.index("B_P")]


def fit_group_rows(rows: pd.DataFrame, wR: float, wM: float, wL: float) -> dict:
    """Primary-model fit of one group's rows (positions joined to games, one band).
    Returns B_P, se, converged, status, error, positions."""
    d = build_design(rows, class_terms=True, clock=True)
    fit = fit_glm(d.X, d.y, d.names, groups=d.game, mode="tight")
    rec = {"positions": int(len(d.y)), "converged": bool(fit.converged), "B_P": None,
           "se": None, "status": "failed", "error": fit.error}
    if not fit.converged or fit.cov_cluster is None:
        rec["error"] = rec["error"] or ("not converged" if not fit.converged
                                        else "no cluster-robust covariance")
        return rec
    c = reference_slope_row(d.names, wR, wM, wL)
    nz = np.flatnonzero(c != 0)
    sub = fit.cov_cluster[np.ix_(nz, nz)]
    b = float(c[nz] @ fit.params[nz])
    var = float(c[nz] @ sub @ c[nz])
    if not (math.isfinite(b) and math.isfinite(var) and var > 0):
        rec["error"] = "B_P or its variance is not finite"
        return rec
    rec.update(B_P=b, se=math.sqrt(var), status="ok", error=None)
    return rec


def _fit_task(args) -> tuple:
    root, month, band, idx, shards, w = args
    frames = []
    for s in shards:
        g = pd.read_parquet(shard_files("games", month, root)[s],
                            columns=["game", "band", "cls", "rating_diff", "result"])
        g = g.loc[g["band"] == band]
        p = pd.read_parquet(shard_files("positions", month, root)[s])
        frames.append((len(g), p.merge(g, on="game", how="inner", validate="many_to_one")))
    rows = pd.concat([f for _, f in frames], ignore_index=True)
    games_in_files = int(sum(n for n, _ in frames))
    try:
        rec = fit_group_rows(rows, *w)
    except Exception as e:  # a failed fit is reported, not raised
        rec = {"positions": int(len(rows)), "converged": False, "B_P": None, "se": None,
               "status": "failed", "error": f"{type(e).__name__}: {e}"}
    rec["games_in_files"] = games_in_files
    return month, band, idx, rec


# ---------------------------------------------------------------------------
# One month

def _band_games_per_shard(month: str, shards: list[int], root) -> dict[int, dict[int, int]]:
    """{band: {shard: games}} from the games files."""
    files = shard_files("games", month, root)
    out: dict[int, dict[int, int]] = {b: {} for b in range(N_BANDS)}
    for s in shards:
        vc = pd.read_parquet(files[s], columns=["band"])["band"].value_counts()
        for b in range(N_BANDS):
            out[b][s] = int(vc.get(b, 0))
    return out


def plan_month(month: str, root=None, min_games: int = MIN_GROUP_GAMES) -> dict:
    """Shards present (manifest and data) in permutation order, per-band games
    per shard, and the groups per band."""
    plan = load_plan(month, root)
    lines = {int(l["shard"]): l for l in load_manifest(month, root)}
    have = set(shard_files("games", month, root)) & set(shard_files("positions", month, root))
    perm = [int(s) for s in plan["permutation"]]
    present = [s for s in perm if s in lines and s in have]
    gps = _band_games_per_shard(month, present, root)
    groups = {b: form_groups([(s, gps[b][s]) for s in present], min_games)
              for b in range(N_BANDS)}
    return {"permutation": perm, "perm_position": {s: i for i, s in enumerate(perm)},
            "present": present, "lines": lines, "games_per_shard": gps, "groups": groups,
            "manifest_missing_files": sorted(set(lines) - have)}


def assemble_month(month: str, plan: dict, fits: dict[tuple[int, int], dict]) -> dict:
    """The report-shaped block of one month from the group plan and the group fits."""
    bands = {}
    flagged = []
    for b in range(N_BANDS):
        glist = []
        for idx, shards in enumerate(plan["groups"][b]):
            f = fits[(b, idx)]
            ln = [plan["lines"][s] for s in shards]
            gm = sum(int(l["games_per_band"].get(str(b), 0)) for l in ln)
            glist.append({
                "shards": list(shards), "games": gm, "games_in_files": f["games_in_files"],
                "positions": f["positions"], "B_P": f["B_P"], "se": f["se"],
                "converged": f["converged"], "status": f["status"], "error": f["error"],
                "date_first": min(l["utc_first"] for l in ln),
                "date_last": max(l["utc_last"] for l in ln),
            })
        used = [g for g in glist if g["status"] == "ok"]
        h = heterogeneity([g["B_P"] for g in used], [g["se"] for g in used])
        entry = {"groups": glist, "groups_used": h.pop("groups_used"),
                 "groups_failed": len(glist) - len(used), **h}
        if month == HOLDOUT_MONTH:
            entry["holdout_split"] = holdout_split(glist, plan["perm_position"])
            entry["holdout_split_straddle_early"] = holdout_split(
                glist, plan["perm_position"], straddle="early")
        if entry["flag"]:
            flagged.append(b)
        bands[b] = entry
    return {"bands": bands, "flagged_bands": flagged, "p_flag": P_FLAG,
            "path": missing("output file of the pipeline, not derived"),
            "sha256": missing("output file of the pipeline, not derived")}


def run_diagnostic(months=("2025-09", "2024-09"), root=None, processes: int = 4,
                   min_games: int = MIN_GROUP_GAMES) -> dict:
    """The diagnostic for each month, fits spread over ``processes`` processes."""
    mix = load_reference_mix(root=root)
    w = (mix["wR"], mix["wM"], mix["wL"])
    plans = {m: plan_month(m, root, min_games) for m in months}
    tasks = []
    for m, pl in plans.items():
        for b in range(N_BANDS):
            for idx, shards in enumerate(pl["groups"][b]):
                tasks.append((root, m, b, idx, shards, w))
    t0 = time.time()
    if processes > 1:
        with mp.get_context("fork").Pool(processes) as pool_:
            results = pool_.map(_fit_task, tasks, chunksize=1)
    else:
        results = [_fit_task(t) for t in tasks]
    fits: dict[str, dict] = {m: {} for m in months}
    for m, b, idx, rec in results:
        fits[m][(b, idx)] = rec
    out = {m: assemble_month(m, plans[m], fits[m]) for m in months}
    out["_run"] = {"seconds": time.time() - t0, "fits": len(tasks), "processes": processes,
                   "reference_mix_sha256": mix["sha256"]}
    return out


def summary(result: dict) -> dict:
    """Shapes, counts and convergence only (no estimates)."""
    s = {}
    for m, v in result.items():
        if m == "_run":
            s["runtime_seconds"] = round(v["seconds"], 1)
            s["fits"] = v["fits"]
            continue
        gl = [g for b in v["bands"].values() for g in b["groups"]]
        s[m] = {"groups_per_band": [len(b["groups"]) for b in v["bands"].values()],
                "groups": len(gl), "converged": sum(bool(g["converged"]) for g in gl),
                "failed": sum(g["status"] != "ok" for g in gl)}
    return s


if __name__ == "__main__":
    import json
    print(json.dumps(summary(run_diagnostic()), indent=1))

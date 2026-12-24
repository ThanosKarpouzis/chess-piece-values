"""The checker's own report-shaped results, assembled from the checker modules.

Two layers:

- ``compute(root, processes)`` runs everything that reads the committed data:
  input verification, the reference mix, descriptives, the pawn-slope
  diagnostic, point refits of every fit definition, the replicate batches,
  spot refits and the distributional check. It returns a plain ``raw`` dict.
- ``build(raw)`` is pure: it turns ``raw`` into band inputs for
  ``rules.run_all`` and returns a ``Checked`` object holding a tree with the
  key structure of ``reports/report.json`` (``tree``), the standard error to use
  for each point-type leaf (``se``, keyed by path tuple), alternative readings
  (``alt_values`` for single leaves, ``alt_prefixes`` for subtrees) and the
  pieces the comparison and the holdout block need.

Nothing here prints an estimate.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import fits as F
from . import load
from . import refit as RF
from . import rules as R
from .descriptives import BAND_LABELS, compute_month
from .design import PATTERN_COLS, PATTERNS
from .diagnostic import run_diagnostic
from .ordered import MODES as ORDERED_MODES
from .quantities import QUANTITY_NAMES, quantities_matrix

MAIN, HOLD = load.MAIN_MONTH, "2024-09"
MONTHS = (MAIN, HOLD)
NAN = float("nan")
EXPECTED_POINT_COMMIT_PREFIX = "9632575"
SPOT_TOTAL = 400        # check plan: at least one per batch file, about 400 in all
LIBRARIES = ("chess", "duckdb", "matplotlib", "numpy", "pandas", "pyarrow", "scipy",
             "statsmodels")
REFERENCE_MIX_PATH = "manifests/2025-09-reference-mix.json"
GLM_SPEC = {"tol": 1e-8, "maxiter": 100}          # spec 6.4
SENSITIVITY_IDS = ("S1", "S2", "S3", "S4", "S5-without", "S5-with", "S6", "S7", "S8-rapid")
GAMMA_PATTERN = {PATTERN_COLS[p]: p for p in PATTERNS}   # BP -> bishop_pair, ...


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def diagnostic_path(month: str) -> str:
    return f"reports/diagnostics/pawn-slope-{month}.json"


# ---------------------------------------------------------------------------
# Environment helpers (git, uv.lock)

def git(args: list[str], root) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def git_state(root) -> dict:
    """HEAD commit and whether the working tree is dirty (``git status
    --porcelain`` non-empty: modified, staged or untracked files)."""
    head = git(["rev-parse", "HEAD"], root)
    st = git(["status", "--porcelain"], root)
    if head.returncode != 0 or st.returncode != 0:
        raise RuntimeError("git is not available for this directory")
    return {"commit": head.stdout.strip(), "dirty": bool(st.stdout.strip())}


# The report was built in a private development repository. This public copy holds one commit, so
# that commit cannot be looked up here; it is accepted by its full id (docs/spec.md, Changes item 19).
DEVELOPMENT_REPORT_COMMIT = "e7c83d7d7e357d5377ce481ef6dfb3e551f1003a"


def is_ancestor(commit: str, root) -> bool:
    if not isinstance(commit, str) or not commit:
        return False
    if commit == DEVELOPMENT_REPORT_COMMIT:
        return True
    return git(["merge-base", "--is-ancestor", commit, "HEAD"], root).returncode == 0


def uv_lock_versions(root, names=LIBRARIES) -> dict[str, str | None]:
    p = Path(root) / "uv.lock"
    data = tomllib.loads(p.read_text())
    have = {pkg["name"]: pkg.get("version") for pkg in data.get("package", [])}
    return {n: have.get(n) for n in names}


def checker_library_versions() -> dict[str, str]:
    import platform
    from importlib import metadata
    out = {"python": platform.python_version()}
    for n in ("numpy", "pandas", "scipy", "pyarrow"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


# ---------------------------------------------------------------------------
# Layer 1: everything that reads the committed data

def white_scores(games: pd.DataFrame, positions: pd.DataFrame) -> dict[int, dict]:
    """Mean White score per band over all selected games and over games with at
    least one position."""
    g_all = games[["game", "band", "result"]].assign(
        has=games["game"].isin(set(positions["game"].unique())).to_numpy())
    out = {}
    for b, g in g_all.groupby("band"):
        y = g["result"].to_numpy(np.float64)
        hp = g["has"].to_numpy(bool)
        out[int(b)] = {"all_selected_games": float(y.mean()) if len(y) else NAN,
                       "games_with_positions": float(y[hp].mean()) if hp.any() else NAN}
    return out


def _point_key(p: dict) -> tuple[str, str, int]:
    return (p["month"], p.get("fitted_as", p["fit"]), int(p["band"]))


def load_replicate_sets(points: dict, root) -> dict:
    """{(month, fit, band): DataFrame} for every fitted definition with replicates."""
    out = {}
    for (m, fid, b) in points:
        try:
            out[(m, fid, b)] = load.load_replicates(m, fid, b, root)
        except FileNotFoundError:
            out[(m, fid, b)] = None
    return out


def point_files(root) -> dict:
    out = {}
    d = Path(root) / "data" / "replicates"
    for p in sorted(d.glob("*/*/point-band*.json")):
        m, fid = p.parent.parent.name, p.parent.name
        b = int(p.stem.replace("point-band", ""))
        out[(m, fid, b)] = {"path": str(p.relative_to(root)), "data": load.load_point(m, fid,
                                                                                        b, root)}
    return out


def seeds_files(root) -> dict:
    out: dict = {}
    d = Path(root) / "data" / "replicates"
    for p in sorted(d.glob("*/*/seeds.json")):
        out.setdefault(p.parent.parent.name, {})[p.parent.name] = load.load_seeds(
            p.parent.parent.name, p.parent.name, root)
    return out


def compute(root=None, processes: int = 4, report_inputs: dict | None = None,
            spot: bool = True, log=print) -> dict:
    """Run every recomputation on the committed data. ``log`` receives progress
    lines (stage names and timings only)."""
    root = Path(load.ROOT if root is None else root)
    t0 = time.time()
    raw: dict = {"root": str(root), "timings": {}}

    def stage(name, t):
        raw["timings"][name] = round(time.time() - t, 1)
        log(f"  {name}: {raw['timings'][name]} s")

    t = time.time()
    raw["inputs"] = load.verify_inputs(report_inputs or {}, root)
    raw["manifest_hashes"] = {p.name: load.sha256_file(p)
                              for p in sorted((root / "manifests").iterdir()) if p.is_file()}
    mix = load.load_reference_mix(root=root)
    raw["mix_file"] = {k: mix[k] for k in ("wR", "wM", "wL")}
    raw["mix_sha256"] = mix["sha256"]
    stage("inputs", t)

    t = time.time()
    raw["desc"], raw["white"], raw["n_shards"] = {}, {}, {}
    for m in MONTHS:
        games = load.load_games(m, root)
        positions = load.load_positions(m, root)
        lines = load.load_manifest(m, root)
        raw["desc"][m] = compute_month(m, root, games=games, positions=positions, lines=lines)
        raw["white"][m] = white_scores(games, positions)
        raw["n_shards"][m] = len(lines)
        if m == MAIN:
            rows = positions.merge(games[["game", "cls"]], on="game", how="left",
                                   validate="many_to_one")
            raw["mix_recomputed"] = load.recompute_reference_mix(rows)
            del rows
        del games, positions
    raw["s8_counts"] = {}
    for m in MONTHS:
        g = load.load_games(m, root, columns=["game", "band", "cls"])
        raw["s8_counts"][m] = F.class_game_counts(g)
    stage("descriptives", t)

    t = time.time()
    pts = RF.run_point_refits(processes=processes, root=root)
    raw["points"] = {_point_key(p): p for p in pts}
    stage("point refits", t)

    t = time.time()
    raw["replicates"] = load_replicate_sets(raw["points"], root)
    stage("replicates", t)

    t = time.time()
    raw["diagnostic"] = run_diagnostic(MONTHS, root=root, processes=processes)
    stage("diagnostic", t)

    t = time.time()
    raw["spot"] = RF.run_spot_refits(total=SPOT_TOTAL, processes=processes,
                                       root=root) if spot else None
    stage("spot refits", t)

    t = time.time()
    raw["distributional"] = RF.run_distributional(list(raw["points"].values()), root)
    stage("distributional", t)

    raw["point_files"] = point_files(root)
    raw["seeds"] = seeds_files(root)
    raw["uv_lock"] = uv_lock_versions(root)
    raw["figures"] = sorted(p.name for p in (root / "reports" / "figures").iterdir()
                            if p.is_file()) if (root / "reports" / "figures").is_dir() else []
    raw["diag_files"] = {}
    for m in MONTHS:
        p = root / diagnostic_path(m)
        raw["diag_files"][m] = ({"sha256": load.sha256_file(p),
                                 "data": json.loads(p.read_text())}
                                if p.is_file() else None)
    raw["git"] = git_state(root)
    raw["timings"]["total"] = round(time.time() - t0, 1)
    return raw


# ---------------------------------------------------------------------------
# Layer 2: pure assembly

def failed_mask(df: pd.DataFrame | None) -> np.ndarray:
    return np.zeros(0, dtype=bool) if df is None else RF.failed_mask(df)


def not_converged(df: pd.DataFrame | None) -> int:
    return 0 if df is None else int((~df["converged"].to_numpy(bool)).sum())


def band_inputs(point: dict, reps: pd.DataFrame | None, fit: F.FitDef, mix: dict,
                rating: float) -> tuple[dict, dict]:
    """(quantity band input, coefficient band input) for rules.py."""
    expected = fit.n_replicates
    conv = bool(point.get("converged", False)) and "params" in point
    failed = failed_mask(reps)
    if reps is not None:
        qdf = quantities_matrix(reps, mix["wR"], mix["wM"], mix["wL"],
                                class_terms=fit.class_terms)
        cdf = reps
    else:
        qdf = pd.DataFrame({q: np.zeros(0) for q in QUANTITY_NAMES})
        cdf = pd.DataFrame()
    qpoint = point.get("quantities") or {q: NAN for q in QUANTITY_NAMES}
    sparse = point.get("sparse") or {}
    names = list(point.get("names") or [])
    cpoint = point.get("params") or {}
    crep = {c: (cdf[c].to_numpy(np.float64) if c in cdf else np.full(len(failed), NAN))
            for c in names}
    qin = {"point": qpoint, "replicates": qdf, "failed": failed, "sparse": sparse,
           "rating": rating, "expected": expected, "point_converged": conv}
    cin = {"point": cpoint, "replicates": crep, "failed": failed, "sparse": sparse,
           "rating": rating, "expected": expected, "point_converged": conv, "names": names}
    return qin, cin


def _with_nc(rec: dict, nc: int) -> dict:
    rec = copy.deepcopy(rec)
    rec["failures"]["not_converged"] = nc
    return rec


def band_record(qin: dict, cin: dict, reps: pd.DataFrame | None, quantity_summary: dict
                ) -> dict:
    """Band record with the report's keys: coefficients, quantities, failures,
    replicate counts, sparse statuses (the full rule output)."""
    nc = not_converged(reps)
    found = 0 if reps is None else len(reps)
    expected = int(qin["expected"])
    missing = max(0, expected - found)
    coefs = {c: _with_nc(R.band_quantity(cin, c), nc) for c in cin["names"]}
    qs = {q: _with_nc(v, nc) for q, v in quantity_summary["quantities"].items()}
    for q, rec in qs.items():
        if not R.sufficient(qin, q):
            qs[q] = render_insufficient(rec, expected)
    sparse = {}
    for pat in PATTERNS:
        s = (qin.get("sparse") or {}).get(pat)
        sparse[pat] = dict(s) if isinstance(s, dict) else {"sufficient": bool(s)
                                                            if s is not None else None}
    return {
        "coefficient_names": list(cin["names"]),
        "coefficients": coefs,
        "quantities": qs,
        "failures_overall": {"failed": int(failed_mask(reps).sum()) + missing,
                             "missing": missing, "not_converged": nc,
                             "replicates_expected": expected},
        "point_converged": bool(qin["point_converged"]),
        "replicates_complete": missing == 0 and found == expected,
        "replicates_expected": expected,
        "replicates_found": found == expected,     # report form: all expected found
        "replicates_found_count": found,
        "replicates_missing": missing,
        "sparse": sparse,
    }


def render_insufficient(rec: dict, n: int) -> dict:
    """An 'insufficient data' quantity in the report's form (spec 6.1; items 7
    and 10): no point, interval unavailable with that reason, every replicate
    counted as failed and as nan. Trends and differences are unaffected
    (rules.py already leaves such bands out)."""
    rec = copy.deepcopy(rec)
    rec["point"] = None
    rec["insufficient_data"] = True
    iv = rec["interval"]
    iv.update(available=False, lo=None, hi=None, excludes_zero=False,
              unavailable_reason="insufficient data", failed=n, replicates=n,
              share_failed=1.0)
    rec["failures"].update(failed=n, nan=n, share_failed=1.0, replicates_expected=n)
    return rec


def coefficient_alternatives(prefix: tuple, cin: dict) -> dict:
    """Alternative reading: a gamma coefficient flagged insufficient with its pattern."""
    out = {}
    for c, pat in GAMMA_PATTERN.items():
        if c not in cin["names"]:
            continue
        s = (cin.get("sparse") or {}).get(pat)
        suff = s.get("sufficient", True) if isinstance(s, dict) else (True if s is None else s)
        out[prefix + ("coefficients", c, "insufficient_data")] = {
            "gamma_coefficient_flagged_by_its_pattern": not bool(suff)}
    return out


def _n_total(band: dict) -> int:
    n = len(np.asarray(band["failed"]))
    e = band.get("expected")
    return max(n, int(e)) if e is not None else n


def slope_sd(bands: dict, tr: dict | None, q: str, n: int | None = None) -> float:
    """Bootstrap SD (ddof 1) of the slope replicates of a computed trend."""
    if not tr or not _finite(tr.get("point")) or not tr.get("bands_used"):
        return NAN
    used = list(tr["bands_used"])
    w = np.array([tr["weights"][str(b)] for b in used], dtype=float)
    x = np.array([R.m_of(bands[b]["rating"]) for b in used])
    xbar = np.sum(w * x) / np.sum(w)
    c = w * (x - xbar) / np.sum(w * (x - xbar) ** 2)
    n = n if n is not None else max(_n_total(bands[b]) for b in used)
    Y = np.empty((n, len(used)))
    Fm = np.empty((n, len(used)), dtype=bool)
    for j, b in enumerate(used):
        Y[:, j], Fm[:, j] = R.replicate_values(bands[b], q, n)
    ok = ~Fm.any(axis=1)
    s = np.nan_to_num(Y[ok]) @ c
    return float(np.std(s, ddof=1)) if len(s) > 1 else NAN


def diff_sd(bands: dict, q: str, hi: int = 6, lo: int = 1) -> float:
    if hi not in bands or lo not in bands:
        return NAN
    n = max(_n_total(bands[hi]), _n_total(bands[lo]))
    vh, fh = R.replicate_values(bands[hi], q, n)
    vl, fl = R.replicate_values(bands[lo], q, n)
    ok = ~(fh | fl)
    d = (vh - vl)[ok]
    return float(np.std(d, ddof=1)) if len(d) > 1 else NAN


@dataclass
class Checked:
    tree: dict
    se: dict = field(default_factory=dict)
    alt_values: dict = field(default_factory=dict)
    alt_prefixes: list = field(default_factory=list)
    rules_out: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


def _str_keys(d):
    if isinstance(d, dict):
        return {str(k): _str_keys(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_str_keys(v) for v in d]
    return d


def fit_spec(fit: F.FitDef) -> dict:
    return {"class_terms": fit.class_terms, "clock": fit.clock,
            "n_resamples": fit.n_replicates, "resample_unit": fit.resample_unit,
            "estimator": {"model": fit.model}}


def fit_label(fit: F.FitDef) -> dict:
    """What spec item 9 fixes about the label of a fit without class terms."""
    return {"class_terms": fit.class_terms, "cls": fit.cls}


def s8_bands(fid: str, month: str, counts: dict, point_files_: dict) -> dict:
    """Eligible bands (>= 50,000 games of the class), bands with point files of
    the fit itself on disk (none for S8-blitz, whose results are S2's, item 10),
    eligible bands without one, and point files of bands that are not eligible."""
    f = F.FITS[fid]
    fitted = fid      # the fit's own files: S8-blitz has none (item 10)
    eligible = [b for b in F.ALL_BANDS if counts[b][f.cls] >= F.S8_MIN_GAMES]
    present = sorted(b for (m, fi, b) in point_files_ if m == month and fi == fitted)
    return {"eligible": eligible, "present": present,
            "missing": [b for b in eligible if b not in present],
            "ineligible_point_files": [point_files_[(month, fitted, b)]["path"]
                                       for b in present if b not in eligible],
            "eligibility_error": None}


def build(raw: dict) -> Checked:
    mix = raw["mix_file"]
    ratings = {m: raw["desc"][m]["band_ratings"] for m in MONTHS}
    points, reps = raw["points"], raw["replicates"]

    def rating(m, b):
        r = ratings[m].get(b) or ratings[m].get(str(b))
        return r["rating"] if r else NAN

    # Band inputs per (month, fit, band). Sensitivities use the primary band
    # ratings of the same month (shared choice sensitivity_band_ratings).
    qin: dict = {}
    cin: dict = {}
    for (m, fid, b), p in points.items():
        fit = F.FITS[fid]
        qin[(m, fid, b)], cin[(m, fid, b)] = band_inputs(p, reps.get((m, fid, b)), fit, mix,
                                                         rating(m, b))

    def fit_bands(fid, m):
        return {b: qin[(mm, f, b)] for (mm, f, b) in sorted(qin) if mm == m and f == fid}

    primary = {m: fit_bands("primary", m) for m in MONTHS}
    sens = {}
    for fid in SENSITIVITY_IDS:
        months = {m: fit_bands(fid, m) for m in F.FITS[fid].months}
        months = {m: v for m, v in months.items() if v}
        if months:
            sens[fid] = months
    s7 = {m: sens["S7"][m][7] for m in sens.get("S7", {}) if 7 in sens["S7"][m]}
    holdout_games = {int(b): int(n) for b, n in raw["desc"][HOLD]["games_per_band"].items()}
    out = R.run_all(primary, MAIN, HOLD, holdout_games, sensitivities=sens, s7=s7)

    tree: dict = {}
    se: dict = {}
    alt_values: dict = {}
    alt_prefixes: list = []

    def band_tree(prefix, m, fid, b, summary):
        key = (m, fid, b)
        rec = band_record(qin[key], cin[key], reps.get(key), summary)
        p = points[key]
        for c in cin[key]["names"]:
            se[prefix + ("coefficients", c, "point")] = (p.get("se") or {}).get(c, NAN)
        for q in QUANTITY_NAMES:
            se[prefix + ("quantities", q, "point")] = (p.get("quantities_se") or {}).get(q, NAN)
        alt_values.update(coefficient_alternatives(prefix, cin[key]))
        return rec

    def trends_tree(prefix, bands, trends, diffs, n=None):
        for q, tr in trends.items():
            se[prefix + ("trends", q, "point")] = slope_sd(bands, tr, q, n)
        for q in diffs:
            se[prefix + ("differences", q, "point")] = diff_sd(bands, q)

    def fit_block(prefix, fid, m, res, bands):
        fit = F.resolve(fid)
        blk = {"bands": {str(b): band_tree(prefix + ("bands", str(b)), m, fit.id, b,
                                           res["bands"][str(b)])
                         for b in sorted(bands)},
               "bands_expected": sorted(bands) if fit.bands is None else list(fit.bands),
               "bands_missing": res["bands_missing"],
               "spec": fit_spec(fit)}
        if not fit.class_terms:
            # Spec item 9: values of fits without class terms are labelled
            # "at Class = c, reference phase mix"; compared as a property.
            lab = fit_label(fit)
            blk["label"] = lab
            for rec in blk["bands"].values():
                rec["label"] = dict(lab)
        if len(blk["bands_expected"]) == F.N_BANDS:
            blk["trends"] = res["trends"]
            blk["differences"] = res["differences"]
            trends_tree(prefix, bands, res["trends"], res["differences"])
        else:
            # Spec 6.2: the trend is over the eight per-band estimates; a fit
            # covering fewer bands has none (shared choice sensitivity_trend_scope).
            blk["trends"] = None
            blk["differences"] = None
        return blk

    # Primary
    tree["primary"] = {m: fit_block(("primary", m), "primary", m, out["primary"][m],
                                    primary[m]) for m in MONTHS}
    # Sensitivities (and the primary copy under sensitivities)
    tree["sensitivities"] = {"primary": {m: fit_block(("sensitivities", "primary", m),
                                                      "primary", m, out["primary"][m],
                                                      primary[m]) for m in MONTHS}}
    for fid, months in sens.items():
        tree["sensitivities"][fid] = {}
        for m, bands in months.items():
            tree["sensitivities"][fid][m] = fit_block(
                ("sensitivities", fid, m), fid, m, out["sensitivities"][fid][m], bands)
    if "S2" in tree["sensitivities"]:
        tree["sensitivities"]["S8-blitz"] = {}
        for m, blk in tree["sensitivities"]["S2"].items():
            c = copy.deepcopy(blk)
            c["s8_bands"] = s8_bands("S8-blitz", m, raw["s8_counts"][m], raw["point_files"])
            tree["sensitivities"]["S8-blitz"][m] = c
            for path, v in list(se.items()):
                if path[:3] == ("sensitivities", "S2", m):
                    se[("sensitivities", "S8-blitz", m) + path[3:]] = v
            for path, v in list(alt_values.items()):
                if path[:3] == ("sensitivities", "S2", m):
                    alt_values[("sensitivities", "S8-blitz", m) + path[3:]] = v
    for m, blk in tree["sensitivities"].get("S8-rapid", {}).items():
        blk["s8_bands"] = s8_bands("S8-rapid", m, raw["s8_counts"][m], raw["point_files"])

    # S5 side by side (main month)
    s5 = {"month": MAIN, "bands": {}}
    for fid in ("S5-with", "S5-without"):
        for b, rec in tree["sensitivities"].get(fid, {}).get(MAIN, {}).get("bands", {}).items():
            for q, qr in rec["quantities"].items():
                s5["bands"].setdefault(b, {}).setdefault(q, {})[fid] = qr
                se[("s5_side_by_side", "bands", b, q, fid, "point")] = se.get(
                    ("sensitivities", fid, MAIN, "bands", b, "quantities", q, "point"), NAN)
    tree["s5_side_by_side"] = s5

    # S7
    tree["s7"] = {}
    for m, blk in out["s7"].items():
        prefix = ("s7", m)
        rec = band_tree(prefix + ("band_record",), m, "S7", 7, blk["band_record"])
        tree["s7"][m] = {"band": blk["band"], "band_record": rec,
                         "width_ratio_to_primary": {
                             q: (NAN if not (R.sufficient(s7[m], q)
                                             and R.sufficient(primary[m][7], q)) else v)
                             for q, v in blk["width_ratio_to_primary"].items()},
                         "swapped_trends": blk["swapped_trends"], "swap_rule": blk["swap_rule"]}
        swapped = dict(primary[m])
        swapped[7] = {**primary[m][7], "replicates": s7[m]["replicates"],
                      "failed": s7[m]["failed"], "expected": s7[m].get("expected")}
        for q, tr in blk["swapped_trends"].items():
            se[prefix + ("swapped_trends", q, "point")] = slope_sd(swapped, tr, q,
                                                                   R.S7_SWAP_REPLICATES)

    # Tests, replication, headlines, robustness, ratios
    tree["tests"] = out["tests"]
    tree["replication"] = out["replication"]
    tree["headlines"] = out["headlines"]
    tree["holdout_test_b"] = out["holdout_test_b"]
    tree["robustness"] = out["robustness"]
    tree["ratios_item8"] = out["ratios_item8"]
    for m in MONTHS:
        for h, names in R.HYPOTHESES.items():
            for q in names:
                base = ("tests", m, h, "quantities", q)
                se[base + ("A", "slope")] = se.get(("primary", m, "trends", q, "point"), NAN)
                se[base + ("B", "difference")] = se.get(("primary", m, "differences", q,
                                                         "point"), NAN)
        for q, blk in out["ratios_item8"].get(m, {}).items():
            for r in blk["ratios"]:
                base = ("ratios_item8", m, q, "ratios", r)
                se[base + ("difference",)] = se.get(("primary", m, "differences", r, "point"),
                                                    NAN)
                se[base + ("test_a", "slope")] = se.get(("primary", m, "trends", r, "point"),
                                                        NAN)
    for q, blk in out["robustness"].items():
        alt_values[("robustness", q, "label")] = {"strict": blk["label_strict"]}
        for t, bt in blk["by_test"].items():
            base = ("robustness", q, "by_test", t)
            kind = "trends" if t == "A" else "differences"
            se[base + ("main_statistic",)] = se.get(("primary", MAIN, kind, q, "point"), NAN)
            for s in ("S2", "S3"):
                se[base + ("statistics", s)] = se.get(("sensitivities", s, MAIN, kind, q,
                                                       "point"), NAN)
            alt_values[base + ("label",)] = {"strict": bt["label_strict"]}
            alt_values[base + ("sensitivities",)] = {"strict": bt["sensitivities_strict"]}
            alt_prefixes.append((base + ("statistics",), "strict",
                                 base + ("statistics_strict",)))

    # Descriptives, band ratings, games per band
    tree["descriptives"], tree["band_ratings"], tree["games_per_band"] = {}, {}, {}
    for m in MONTHS:
        d = raw["desc"][m]
        tree["band_ratings"][m] = _str_keys(d["band_ratings"])
        tree["games_per_band"][m] = _str_keys(d["games_per_band"])
        tree["descriptives"][m] = {}
        for b, rec in d["descriptives"].items():
            rec = dict(rec)
            br = d["band_ratings"].get(b) or d["band_ratings"].get(int(b))
            rec["band_rating"] = br["rating"] if br else NAN
            ws = raw["white"][m].get(int(b), {})
            rec["white_score"] = ws.get("all_selected_games", NAN)
            alt_values[("descriptives", m, str(b), "white_score")] = {
                "games_with_positions": ws.get("games_with_positions", NAN)}
            tree["descriptives"][m][str(b)] = rec

    # Diagnostics
    tree["diagnostics"] = {}
    for m in MONTHS:
        dm = raw["diagnostic"][m]
        blk = {"bands": _str_keys(dm["bands"]), "flagged_bands": list(dm["flagged_bands"]),
               "p_flag": dm["p_flag"], "path": diagnostic_path(m),
               "sha256": (raw["diag_files"].get(m) or {}).get("sha256")}
        tree["diagnostics"][m] = blk
        for b, e in blk["bands"].items():
            base = ("diagnostics", m, "bands", b)
            se[base + ("pooled_B_P",)] = e.get("pooled_se") if e.get("pooled_se") is not None \
                else NAN
            for i, g in enumerate(e["groups"]):
                se[base + ("groups", i, "B_P")] = g["se"] if g["se"] is not None else NAN
            if "holdout_split" in e:
                hs = e["holdout_split"]
                for side in ("early", "later"):
                    if hs.get(side):
                        se[base + ("holdout_split", side, "B_P")] = hs[side]["se"]
                se[base + ("holdout_split", "difference")] = hs["se"] if hs["se"] is not None \
                    else NAN
                alt_prefixes.append((base + ("holdout_split",), "straddle_early",
                                     base + ("holdout_split_straddle_early",)))

    # Fixed and input fields
    tree["months"] = {"main": MAIN, "holdout": HOLD}
    tree["bands"] = {str(b): R.BAND_NAMES[b] for b in range(F.N_BANDS)}
    tree["reference_mix"] = {"path": REFERENCE_MIX_PATH, "sha256": raw["mix_sha256"],
                             **{k: raw["mix_recomputed"][k] for k in ("wR", "wM", "wL")}}
    tree["inputs"] = {"manifests": dict(raw["manifest_hashes"]),
                      "replicates": {"files": len(raw["inputs"]["replicates"])}}
    tree["library_versions"] = dict(raw["uv_lock"])
    tree["code_commit"] = {"commit": raw["git"]["commit"], "dirty": False}
    tree["allow_dirty"] = False
    tree["allow_incomplete"] = False
    tree["allow_dirty_points"] = False
    incomplete = [f"{m}/primary/band{b}" for (m, fid, b) in sorted(points)
                  if fid == "primary" and not _complete(reps.get((m, fid, b)), F.FITS[fid])]
    all_complete = all(_complete(reps.get(k), F.FITS[k[1]]) for k in points)
    tree["complete"] = bool(all_complete)
    tree["incomplete_primary_sets"] = incomplete
    tree["dirty_point_files"] = sorted(v["path"] for v in raw["point_files"].values()
                                       if (v["data"].get("code") or {}).get("dirty") is not False)
    tree["figures"] = list(raw["figures"])
    tree["seeds"] = seeds_tree(raw["seeds"])
    tree["settings"] = {
        "rules": {**R.expected_rules(), "item10": {"min_trend_bands": R.MIN_TREND_BANDS}},
        "glm": dict(GLM_SPEC),
        "ordered_logit": {"tol": ORDERED_MODES["pipeline"]["tol"],
                          "maxiter": ORDERED_MODES["pipeline"]["maxiter"]},
    }
    tree["licence"] = "CC BY 4.0"

    extra = {"holdout_games": holdout_games, "n_shards": raw.get("n_shards", {})}
    return Checked(tree=tree, se=se, alt_values=alt_values, alt_prefixes=alt_prefixes,
                   rules_out=out, extra=extra)


def _complete(df, fit: F.FitDef) -> bool:
    return df is not None and len(df) == fit.n_replicates


def seeds_tree(seeds: dict) -> dict:
    """seeds.scheme from the committed seeds.json files (all must agree, or the
    value is a disagreement marker) and seeds.seeds_json as their copies."""
    def pick(f):
        vals = []
        for m in seeds.values():
            for s in m.values():
                vals.append(f(s))
        uniq = [v for i, v in enumerate(vals) if v not in vals[:i]]
        return uniq[0] if len(uniq) == 1 else {"disagreement": "seeds.json files differ"}
    scheme = {"entropy": pick(lambda s: (s.get("seed_sequence") or {}).get("entropy")),
              "fit_ids": list(F.FIT_IDS),
              "scheme_version": pick(lambda s: s.get("scheme_version")),
              "spawn_key": pick(lambda s: (s.get("seed_sequence") or {}).get("spawn_key"))}
    return {"scheme": scheme, "seeds_json": copy.deepcopy(seeds)}

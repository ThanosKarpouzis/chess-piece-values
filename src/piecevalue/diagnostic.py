"""Per-shard pawn-slope diagnostic (spec, Changes after approval item 8, second bullet).

Purpose: show whether a band's shards, drawn over different days, agree on the pawn's value
before the per-band numbers are read. It is descriptive and changes no test, interval or label
of sections 6 and 7.

Procedure, per month and band:

1. Shard groups. The shards that hold games of the band are taken in permutation order (the
   ``permutation`` of ``manifests/<month>-plan.json``). A group is closed once it holds at least
   ``GROUP_MIN_GAMES`` (5,000) of the band's games; a short last group is merged into the one
   before it (a band with a single short group keeps it). Games are counted from the committed
   games files (every selected game of the band, whether or not it gave a position). A shard
   with no game of the band belongs to no group and is not listed.
2. Fit. The primary model (full 31 terms) is fitted on each group, unweighted, with
   cluster-robust covariance by game. ``B_P = bP + wR bP_R + wM bP_M + wL bP_L`` and its
   standard error follow from the 4 x 4 block of the covariance (a linear combination). A group
   whose fit fails, does not converge or has a non-finite ``B_P`` or standard error is reported
   as ``failed`` and left out of Q.
3. Heterogeneity. Cochran's Q = sum (B_g - Bbar)^2 / se_g^2 with Bbar the inverse-variance mean,
   df = (groups used) - 1, p = chi-square upper tail, I^2 = max(0, (Q - df) / Q) (0 when Q = 0).
   ``flag`` is true when p < 0.01. With fewer than two groups used, Q, p and I^2 are null.
4. Holdout only (2024-09): B_P from the groups within the first ``HOLDOUT_FIRST_SHARDS`` (16)
   shards of the permutation against B_P from the later groups, each pooled by inverse-variance
   weighting, with their difference (early minus later) and its z-score. A group that straddles
   the boundary (its shards lie both inside and outside the first 16) is assigned by its FIRST
   shard, that is, by the lowest permutation rank among its shards (groups are runs of
   consecutive shards, so that is the shard that opened it). It is therefore "early" when it
   opened within the first 16 shards, even if later shards of it lie beyond. Failed groups are
   in neither set.

No number computed from the data is printed by the command line; it writes a JSON file.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from piecevalue import model as M
from piecevalue.extract import GAME_INDEX_STRIDE, N_BANDS, code_commit, library_versions

GROUP_MIN_GAMES = 5_000
HOLDOUT_MONTH = "2024-09"
HOLDOUT_FIRST_SHARDS = 16
P_FLAG = 0.01
SLOPE_TERMS = ("dP", "dP_R", "dP_M", "dP_L")


# --------------------------------------------------------------------------- grouping


def group_shards(sizes, min_games: int = GROUP_MIN_GAMES) -> list[list[int]]:
    """Group shards given as ``[(shard, n_games_of_band), ...]`` in permutation order.

    A group is closed as soon as it holds at least ``min_games``; shards with 0 games are
    skipped; a short last group is merged into the previous one. Returns lists of shard numbers.
    """
    groups: list[list[int]] = []
    counts: list[int] = []
    cur: list[int] = []
    n = 0
    for shard, g in sizes:
        if g <= 0:
            continue
        cur.append(int(shard))
        n += int(g)
        if n >= min_games:
            groups.append(cur)
            counts.append(n)
            cur, n = [], 0
    if cur:
        if groups:
            groups[-1].extend(cur)
            counts[-1] += n
        else:
            groups.append(cur)
    return groups


# --------------------------------------------------------------------------- statistics


def slope_weights(names, mix) -> np.ndarray:
    """Weight vector over the design columns giving B_P = b.w."""
    w = np.zeros(len(names))
    idx = {n: i for i, n in enumerate(names)}
    w[idx["dP"]] = 1.0
    for term, key in (("dP_R", "wR"), ("dP_M", "wM"), ("dP_L", "wL")):
        w[idx[term]] = mix[key]
    return w


def slope_and_se(params, cov, names, mix) -> tuple[float, float]:
    """B_P and its standard error from the covariance of the four coefficients."""
    w = slope_weights(names, mix)
    ix = np.array([list(names).index(t) for t in SLOPE_TERMS])  # only the four slope terms; other (NaN) entries must not leak in
    params = np.asarray(params, dtype=np.float64)
    b = float(np.dot(w[ix], params[ix]))
    var = float(w[ix] @ np.asarray(cov, dtype=np.float64)[np.ix_(ix, ix)] @ w[ix])
    se = math.sqrt(var) if var >= 0 else float("nan")
    return b, se


def cochran(b, se) -> dict:
    """Cochran's Q, df, p, I^2 and flag for estimates ``b`` with standard errors ``se``."""
    from scipy import stats

    b = np.asarray(b, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    k = int(b.size)
    out = {"groups_used": k, "Q": None, "df": max(k - 1, 0), "p": None, "I2": None,
           "flag": False, "pooled_B_P": None, "pooled_se": None}
    if k == 0:
        return out
    wt = 1.0 / se**2
    pooled = float(np.sum(wt * b) / np.sum(wt))
    out["pooled_B_P"] = pooled
    out["pooled_se"] = float(1.0 / math.sqrt(np.sum(wt)))
    if k < 2:
        return out
    q = float(np.sum(wt * (b - pooled) ** 2))
    df = k - 1
    p = float(stats.chi2.sf(q, df))
    out.update(Q=q, df=df, p=p, I2=0.0 if q == 0 else max(0.0, (q - df) / q), flag=bool(p < P_FLAG))
    return out


class DirtyTreeError(RuntimeError):
    """The code differs from HEAD (or git could not tell) and ``allow_dirty`` is not set."""


def holdout_split(groups: list[dict], permutation, first: int = HOLDOUT_FIRST_SHARDS) -> dict:
    """First-16 against later groups; groups are dicts with ``shards``, ``B_P``, ``se``,
    ``status``. A group is early when its first shard has permutation rank < ``first``."""
    rank = {int(s): i for i, s in enumerate(permutation)}
    early, late = [], []
    for g in groups:
        if g["status"] != "ok":
            continue
        (early if rank[g["shards"][0]] < first else late).append(g)

    def pool(gs):
        if not gs:
            return None
        b = np.array([g["B_P"] for g in gs])
        wt = 1.0 / np.array([g["se"] for g in gs]) ** 2
        return {"groups": len(gs), "B_P": float(np.sum(wt * b) / np.sum(wt)),
                "se": float(1.0 / math.sqrt(np.sum(wt)))}

    e, l = pool(early), pool(late)
    out = {"first_shards": first, "reason": None, "rule": "a group is early when its first shard is within "
           "the first 16 shards of the permutation (straddling groups go by first shard)",
           "early": e, "later": l, "difference": None, "se": None, "z": None}
    if not e or not l:
        out["reason"] = (
            f"no {'early' if not e else 'later'} groups: " + (
                f"no usable group opened within the first {first} shards of the permutation"
                if not e else
                f"band filled within the first {first} shards of the permutation, or no "
                "usable group opened after them"))
    if e and l:
        d = e["B_P"] - l["B_P"]
        se = math.sqrt(e["se"] ** 2 + l["se"] ** 2)
        out.update(difference=d, se=se, z=d / se)
    return out


# --------------------------------------------------------------------------- data


def _read_manifest(root: Path, month: str) -> tuple[list[int], dict[int, dict]]:
    plan = json.loads((root / "manifests" / f"{month}-plan.json").read_text())
    lines = {}
    path = root / "manifests" / f"{month}.jsonl"
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            lines[int(d["shard"])] = d
    return [int(s) for s in plan["permutation"]], lines


def band_shard_sizes(root, month: str, files=None) -> dict[int, list[int]]:
    """{shard: [games of band 0..7]} from the games files."""
    files = files or M.shard_files(root, month)
    out = {s: [0] * N_BANDS for s in files}
    if not files:
        return out
    paths = [str(g) for g, _ in files.values()]
    with M._connect() as con:
        rows = con.sql(
            f"SELECT (game // {int(GAME_INDEX_STRIDE)})::INTEGER AS s, band, count(*) "
            "FROM read_parquet(?) GROUP BY s, band", params=[paths]).fetchall()
    for s, b, n in rows:
        out[int(s)][int(b)] = int(n)
    return out


def fit_group(root, month: str, band: int, shards, mix) -> dict:
    """Fit the primary model on one group; returns its report entry (without dates)."""
    entry = {"shards": [int(s) for s in shards], "B_P": None, "se": None, "status": "ok",
             "error": None, "games": None, "positions": None, "iterations": None}
    t0 = time.perf_counter()
    try:
        data = M.load_band(root, month, band, shards=shards)
        df = data.positions
        entry["games"] = int(len(data.games))
        entry["positions"] = int(len(df))
        X, names = M.design_matrix(df)
        y = M.response(df)
        fit = M.fit_glm(X, y, cov="cluster", groups=np.asarray(df["game"]))
        entry["iterations"] = int(fit.iterations)
        if fit.error is not None or not fit.converged or fit.cov is None:
            entry.update(status="failed", error=fit.error or "did not converge")
        else:
            b, se = slope_and_se(fit.params, fit.cov, names, mix)
            if not (math.isfinite(b) and math.isfinite(se) and se > 0):
                entry.update(status="failed", error="non-finite or zero B_P / se")
            else:
                entry.update(B_P=b, se=se)
    except Exception as exc:  # noqa: BLE001 - a failed group is reported, not raised
        entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    entry["seconds"] = round(time.perf_counter() - t0, 2)
    return entry


def diagnose_band(root, month: str, band: int, mix, permutation, manifest, sizes) -> dict:
    ordered = [(s, sizes[s][band]) for s in permutation if s in sizes]
    groups = group_shards(ordered, GROUP_MIN_GAMES)
    entries = []
    for shards in groups:
        e = fit_group(root, month, band, shards, mix)
        lines = [manifest[s] for s in shards if s in manifest]
        e["date_first"] = min((d["utc_first"] for d in lines), default=None)
        e["date_last"] = max((d["utc_last"] for d in lines), default=None)
        e["games_in_files"] = int(sum(sizes[s][band] for s in shards))
        entries.append(e)
    used = [e for e in entries if e["status"] == "ok"]
    res = {"band": int(band), "groups": entries, "groups_failed": len(entries) - len(used),
           **cochran([e["B_P"] for e in used], [e["se"] for e in used])}
    if month == HOLDOUT_MONTH:
        res["holdout_split"] = holdout_split(entries, permutation)
    return res


def diagnose(month: str, root=".", bands=None, allow_dirty: bool = False) -> dict:
    """The diagnostic for one month: a JSON-serialisable dict.

    Refuses (``DirtyTreeError``) if the code differs from HEAD unless ``allow_dirty``; the flag
    is recorded in the result.
    """
    commit = code_commit()
    if commit["dirty"] is not False and not allow_dirty:
        raise DirtyTreeError(
            f"working tree is dirty or unknown ({commit}); commit the code first or pass "
            "--allow-dirty")
    root = Path(root)
    t0 = time.perf_counter()
    mix = M.load_reference_mix(root)
    permutation, manifest = _read_manifest(root, month)
    files = M.shard_files(root, month)
    unknown = sorted(set(files) - set(permutation))
    if unknown:
        raise ValueError(f"{month}: shard files not in the permutation: {unknown}")
    sizes = band_shard_sizes(root, month, files)
    bands = list(range(N_BANDS)) if bands is None else [int(b) for b in bands]
    out_bands = [diagnose_band(root, month, b, mix, permutation, manifest, sizes) for b in bands]
    return {
        "month": month,
        "group_min_games": GROUP_MIN_GAMES,
        "p_flag": P_FLAG,
        "flagged_bands": [b["band"] for b in out_bands if b["flag"]],
        "bands": out_bands,
        "reference_mix": {"wR": mix["wR"], "wM": mix["wM"], "wL": mix["wL"],
                          "sha256": mix["sha256"], "path": mix["path"]},
        "allow_dirty": bool(allow_dirty),
        "code_commit": commit,
        "library_versions": _versions(),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def _versions() -> dict:
    import pandas
    import scipy
    import statsmodels

    return {**library_versions(), "pandas": pandas.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "platform": platform.platform()}


# --------------------------------------------------------------------------- command line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue.diagnostic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="per-shard pawn-slope diagnostic for a month")
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--root", default=".", help="repository root holding data/ and manifests/")
    r.add_argument("--out", help="default: <root>/reports/diagnostics/pawn-slope-<month>.json")
    r.add_argument("--band", type=int, action="append", help="restrict to a band (repeatable)")
    r.add_argument("--allow-dirty", action="store_true",
                   help="proceed although the code differs from HEAD (recorded in the output)")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else \
        Path(args.root) / "reports" / "diagnostics" / f"pawn-slope-{args.month}.json"
    try:
        result = diagnose(args.month, args.root, args.band, args.allow_dirty)
    except DirtyTreeError as exc:
        print(f"diagnostic refused: {exc}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    n = sum(len(b["groups"]) for b in result["bands"])
    print(f"wrote {out}: {len(result['bands'])} bands, {n} groups, {result['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

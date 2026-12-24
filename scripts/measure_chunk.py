"""Measure one extracted chunk and project the data and bootstrap budgets.

Reads the manifest line and the files of one chunk, times one primary-model
GLM fit (spec section 6.1) on one band and on a full-quota-sized band, and
writes the results as machine-generated JSON to docs/phase2-measurements.json.

Usage: uv run scripts/measure_chunk.py 2025-09 44

Holdout mode (spec "Changes after approval" item 5): measure the first holdout shard and
project the committed total of main plus holdout against the 90 MB threshold:

    uv run scripts/measure_chunk.py 2024-09 <shard> --main-month 2025-09 --no-glm \
        --out docs/phase3-holdout-budget.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from piecevalue.extract import output_paths, plan_path, read_manifest  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
QUOTA = 250_000
N_BANDS = 8
BUDGET_MB = 100
HOLDOUT_SPLIT_MB = 90
BOOT = 1000
SENS_BOOT = 200 * 8  # eight sensitivities, 200 resamples each (upper bound: all full-size)
PROCS = 4


def design(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    d = df[["dP", "dN", "dB", "dR", "dQ"]].astype(float)
    mid = (df["phase"] == 1).astype(float)
    light = (df["phase"] == 2).astype(float)
    cls = df["cls"].astype(float)
    X = pd.DataFrame(index=df.index)
    for k in d:
        X[k] = d[k]
        X[k + "_R"] = cls * d[k]
        X[k + "_M"] = mid * d[k]
        X[k + "_L"] = light * d[k]
    nb = d["dN"] + d["dB"]
    X["BP"] = df["BP"].astype(float)
    X["EXCH"] = np.where((d.dQ == 0) & (d.dR == 1) & (nb == -1), 1.0,
                         np.where((d.dQ == 0) & (d.dR == -1) & (nb == 1), -1.0, 0.0))
    X["MvR"] = np.where((d.dQ == 0) & (d.dR == -1) & (nb == 2), 1.0,
                        np.where((d.dQ == 0) & (d.dR == 1) & (nb == -2), -1.0, 0.0))
    X["QvRR"] = np.where((d.dQ == 1) & (d.dR == -2) & (nb == 0), 1.0,
                         np.where((d.dQ == -1) & (d.dR == 2) & (nb == 0), -1.0, 0.0))
    X["dRating"] = df["rating_diff"].astype(float) / 100
    X["STM"] = df["stm"].astype(float)
    X["Mid"] = mid
    X["Light"] = light
    X["Class"] = cls
    X["Clock"] = df["clock"].astype(float)
    X = sm.add_constant(X, has_constant="add")
    return X, df["result"].astype(float).to_numpy()


def fit_seconds(X: pd.DataFrame, y: np.ndarray, repeats: int = 3) -> tuple[float, bool, int]:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            method="IRLS", tol=1e-8, maxiter=100, scale="X2")
        best = min(best, time.perf_counter() - t0)
    return best, bool(res.converged), int(res.fit_history["iteration"])


def git_history_bytes(root: Path) -> dict | None:
    """Blob bytes under data/ (not data/local) in any reachable commit but not at HEAD.

    Read-only git. None when git fails (no git, not a repository, no commits).
    """
    def run(args: list[str], stdin: bytes | None = None) -> bytes:
        return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True,
                              check=True, timeout=600).stdout

    try:
        listed = run(["rev-list", "--objects", "--all", "--", "data"]).decode().splitlines()
        shas = sorted({ln.split(" ", 1)[0] for ln in listed
                       if " " in ln and ln.split(" ", 1)[1].startswith("data/")
                       and not ln.split(" ", 1)[1].startswith("data/local/")})
        sizes: dict[str, int] = {}
        if shas:
            out = run(["cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize)"],
                      ("\n".join(shas) + "\n").encode()).decode().splitlines()
            for ln in out:
                typ, sha, size = ln.split()
                if typ == "blob":
                    sizes[sha] = int(size)
        head: set[str] = set()
        for ln in run(["ls-tree", "-r", "-l", "HEAD", "data"]).decode().splitlines():
            meta, path = ln.split("\t", 1)
            if not path.startswith("data/local/"):
                head.add(meta.split()[2])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    history_only = {s: n for s, n in sizes.items() if s not in head}
    return {"bytes": sum(history_only.values()), "blobs": len(history_only),
            "all_blobs": len(sizes), "head_blobs": len(head)}


def _size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def main_month_actual_bytes(repo: Path, main_month: str) -> dict:
    """Committed bytes of the main month: rows, chunk counts files and the combined counts table."""
    parts = {}
    for kind in ("games", "positions", "counts"):
        d = repo / "data" / kind / main_month
        parts[kind] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d.is_dir() else 0
    parts["counts_combined"] = _size(repo / "data" / "counts" / f"{main_month}.parquet")
    parts["total"] = sum(parts.values())
    return parts


def month_status(repo: Path, month: str) -> dict:
    """Whether every band is at quota per the manifest."""
    lines = read_manifest(repo, month)
    pp = plan_path(repo, month)
    quota = json.loads(pp.read_text())["quota"] if pp.exists() else QUOTA
    taken = {str(b): 0 for b in range(N_BANDS)}
    for ln in lines:
        for b, n in ln.get("games_per_band", {}).items():
            taken[str(b)] = taken.get(str(b), 0) + int(n)
    return {"complete": all(taken[str(b)] >= quota for b in range(N_BANDS)),
            "games_per_band": taken, "quota": quota, "manifest_lines": len(lines)}


def holdout_budget(repo: Path, month: str, shard: int, main_month: str, per_game: dict,
                   s5_bytes: int, no_git: bool = False) -> dict:
    perm = json.loads(plan_path(repo, month).read_text())["permutation"]
    is_s5 = shard in perm[:2]
    month_games = N_BANDS * QUOTA
    rows_mb = (per_game["games_bytes"] + per_game["positions_bytes"]) * month_games / 1e6
    chunk_counts_mb = (per_game["counts_bytes"] or 0.0) * month_games / 1e6
    # the combined table data/counts/<month>.parquet is also committed; same upper bound
    combined_counts_mb = chunk_counts_mb
    counts_mb = chunk_counts_mb + combined_counts_mb
    s5_mb = 2 * s5_bytes / 1e6 if is_s5 else None
    main = main_month_actual_bytes(repo, main_month)
    main_mb = main["total"] / 1e6
    status = month_status(repo, main_month)
    hist = None if no_git else git_history_bytes(repo)
    hist_mb = hist["bytes"] / 1e6 if hist else 0.0
    total = main_mb + hist_mb + rows_mb + counts_mb + (s5_mb or 0.0)
    notes = []
    if not is_s5:
        notes.append("measured chunk is not an S5 shard (first two of the permutation); "
                     "S5 not projected and left out of the total")
    if no_git:
        notes.append("--no-git: git history bytes not measured and left out of the total")
    elif hist is None:
        notes.append("git history bytes could not be read; rule left null (fail closed)")
    if not status["complete"]:
        notes.append("main month is not at quota in its manifest; its actual bytes are not final, "
                     "so no rule is given")
    out = {
        "main_month": main_month,
        "main_month_status": status,
        "main_actual_bytes": main,
        "main_actual_mb": main_mb,
        "main_actual_is_final": status["complete"],
        "git_history_only": hist,
        "git_history_only_mb": None if hist is None else hist_mb,
        "holdout_rows_mb_projected": rows_mb,
        "holdout_chunk_counts_mb_upper": chunk_counts_mb,
        "holdout_combined_counts_mb_upper": combined_counts_mb,
        "holdout_counts_mb_upper": counts_mb,
        "holdout_s5_mb_projected": s5_mb,
        "s5_note": notes[0] if not is_s5 else None,
        "notes": notes,
        "projected_total_mb": total,
        "threshold_mb": HOLDOUT_SPLIT_MB,
        "budget_mb": BUDGET_MB,
    }
    if not is_s5:
        notes.append("rule left null: the total leaves out S5")
    if no_git:
        notes.append("rule left null: the total leaves out git history")
    if not status["complete"] or (hist is None and not no_git) or not is_s5 or no_git:
        out["rule"] = None
    else:
        out["rule"] = ("full" if total <= HOLDOUT_SPLIT_MB else
                       "holdout as counts" if main_mb + hist_mb + counts_mb <= BUDGET_MB
                       else "counts only")
    return out


def main(argv=None, repo: Path = REPO) -> dict:
    ap = argparse.ArgumentParser(prog="measure_chunk")
    ap.add_argument("month")
    ap.add_argument("shard", type=int)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--main-month", default=None)
    ap.add_argument("--no-glm", action="store_true")
    ap.add_argument("--no-git", action="store_true",
                    help="holdout mode: skip the git history size (otherwise a git failure leaves rule null)")
    args = ap.parse_args(argv)
    month, shard = args.month, args.shard
    out_path = args.out if args.out is not None else repo / "docs" / "phase2-measurements.json"

    lines = read_manifest(repo, month)
    line = next((x for x in lines if x["shard"] == shard), None)
    if line is None:
        raise SystemExit(f"no manifest line for shard {shard} of {month} in {repo / 'manifests'}")
    op = output_paths(repo, month, shard)
    gpath, ppath, cpath = op["games"], op["positions"], op["counts"]
    s5 = [op["s5_games"], op["s5_positions"]]

    def rel(p: Path) -> str:
        try:
            return p.relative_to(repo).as_posix()
        except ValueError:
            return str(p)

    sizes = {rel(p): p.stat().st_size for p in [gpath, ppath, cpath, *s5] if p.exists()}

    n_games = pq.ParquetFile(gpath).metadata.num_rows
    n_pos = pq.ParquetFile(ppath).metadata.num_rows
    per_game = {
        "games_bytes": gpath.stat().st_size / n_games,
        "positions_bytes": ppath.stat().st_size / n_games,
        "counts_bytes": cpath.stat().st_size / n_games if cpath.exists() else None,
        "positions_per_game": n_pos / n_games,
    }
    month_games = 8 * QUOTA
    proj_main = {k: v * month_games / 1e6 for k, v in per_game.items() if k.endswith("bytes") and v is not None}
    main_rows_mb = proj_main["games_bytes"] + proj_main["positions_bytes"]
    # Counts files per chunk do not add up linearly; the month table is smaller than the sum.
    # Upper bound: per-chunk counts bytes scaled, the combined month table is at most this.
    counts_mb = proj_main.get("counts_bytes", 0.0)
    # S5: two shards per month, measured on this shard (the holdout's smaller shards give less;
    # this is an upper bound for it).
    s5_bytes = sum(_size(p) for p in s5)
    s5_mb = 2 * s5_bytes / 1e6
    if args.main_month:
        budget = holdout_budget(repo, month, shard, args.main_month, per_game, s5_bytes, args.no_git)
    else:
        both_full = 2 * main_rows_mb + 2 * counts_mb + 2 * s5_mb
        holdout_counts = main_rows_mb + 2 * counts_mb + s5_mb
        budget = {
            "main_month_rows_mb": main_rows_mb,
            "counts_month_mb_upper": counts_mb,
            "s5_month_mb_upper": s5_mb,
            "main_plus_holdout_rows_counts_s5_mb": both_full,
            "main_rows_plus_holdout_counts_mb": holdout_counts,
            "rule": ("full" if both_full <= HOLDOUT_SPLIT_MB else
                     "holdout as counts" if holdout_counts <= BUDGET_MB else "counts only"),
        }

    out = {
        "month": month,
        "shard": shard,
        "manifest_timings_s": line.get("seconds"),
        "games": n_games,
        "positions": n_pos,
        "file_sizes_bytes": sizes,
        "per_game": per_game,
        "projected_month_mb": proj_main,
        "budget": budget,
    }
    if not args.no_glm:
        out["glm"] = glm_timing(gpath, ppath, per_game)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


def glm_timing(gpath: Path, ppath: Path, per_game: dict) -> dict:
    games = pq.read_table(gpath).to_pandas()
    pos = pq.read_table(ppath).to_pandas()
    df = pos.merge(games, on="game")
    df = df[df["clock"].notna()]
    band = int(df["band"].value_counts().idxmax())
    one = df[df["band"] == band]
    X, y = design(one)
    t_one, conv_one, it_one = fit_seconds(X, y)
    reps = int(np.ceil(QUOTA * per_game["positions_per_game"] / len(one)))
    big = pd.concat([one] * reps, ignore_index=True)
    rng = np.random.default_rng(0)
    big = big.iloc[rng.permutation(len(big))[: int(QUOTA * per_game["positions_per_game"])]]
    Xb, yb = design(big)
    t_big, conv_big, it_big = fit_seconds(Xb, yb, repeats=2)
    fits_per_month = 8 * (BOOT + 1) + SENS_BOOT * 8
    boot_hours = fits_per_month * t_big / PROCS / 3600
    return {
        "band": band,
        "rows_one_band_chunk": len(one),
        "fit_s_one_band_chunk": t_one,
        "converged": conv_one,
        "iterations": it_one,
        "rows_full_band": len(big),
        "fit_s_full_band": t_big,
        "converged_full": conv_big,
        "iterations_full": it_big,
        "columns": int(X.shape[1]),
        "fits_per_month_upper": fits_per_month,
        "bootstrap_hours_per_month_on_4_procs_upper": boot_hours,
        "bootstrap_hours_two_months_upper": 2 * boot_hours,
    }


if __name__ == "__main__":
    main()

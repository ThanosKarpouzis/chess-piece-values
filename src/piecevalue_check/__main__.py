"""Command line of the independent checker.

    uv run python -m piecevalue_check run [--out reports/check.json] [--processes 4]
                                          [--allow-dirty]
    uv run python -m piecevalue_check figures [--scratch DIR] [--check reports/check.json]
    uv run python -m piecevalue_check walk

``run`` recomputes reports/report.json from the committed data and writes
check.json; it refuses a dirty working tree unless --allow-dirty. ``figures``
rebuilds reports/ from a clean copy of HEAD with the pipeline's own command (as
a subprocess) and compares the files byte for byte. ``walk`` classifies the
report's leaves by path only (counts and unmapped paths; no values).

Only paths and counts are printed, never values.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import assemble as A
from . import compare as C
from . import load
from . import refit as RF
from .choices import SHARED_CHOICES
from .holdout import holdout_comparison
from .rules import compare_settings

LICENCE = "CC BY 4.0"
SHARED_INPUTS = {
    "rows_and_extraction": "The committed games and positions files (data/games, "
                           "data/positions) and their selection and feature extraction are "
                           "shared: the checker reads the stored rows and does not replay "
                           "games. Per-file SHA-256 in inputs.rows.",
    "manifests_and_rating_sums": "manifests/<month>.jsonl and <month>-plan.json are shared: "
                                 "band ratings come from their rating_sum and rating_n, the "
                                 "diagnostic's shard order from the plan, S5 weights from "
                                 "the eligible and selected counts. SHA-256 in "
                                 "inputs.manifests.",
    "reference_mix_file": "manifests/2025-09-reference-mix.json is shared: every fit uses "
                          "its wR, wM, wL (spec Changes item 8); the checker also recomputes "
                          "them from the 2025-09 main rows and compares.",
    "replicates_and_rng_stream": "The bootstrap replicate coefficients under data/replicates "
                                 "are shared: intervals, weights, p-values and swapped slopes "
                                 "are recomputed from them. Their draws are checked "
                                 "independently only by spot refits from the seeds.json "
                                 "documentation (the same RNG stream). SHA-256 in "
                                 "inputs.replicates.",
    "point_file_start_params": "Spot refits start from the point files' params (seeds.json "
                               "start_params); the checker's point refits start from its "
                               "own default and are compared with the point files.",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exit_test(result: dict) -> dict:
    reasons = []
    if result["coverage"]["unmapped"]:
        reasons.append(f"{result['coverage']['unmapped']} unmapped report leaves")
    if result["mismatched"]:
        reasons.append(f"{len(result['mismatched'])} mismatched entries")
    return {"passed": not reasons, "reasons": reasons}


def make_check(report: dict, raw: dict, checked, report_sha256: str, allow_dirty: bool,
               ctx: dict) -> dict:
    """check.json content from the report, the raw recomputation and the checker's tree."""
    res = C.compare(report, checked, ctx)
    pf = C.compare_point_files(raw["points"], raw["point_files"],
                               A.EXPECTED_POINT_COMMIT_PREFIX)
    df = C.compare_diagnostic_files(report.get("diagnostics"), raw.get("diag_files") or {})
    extra_mm = list(pf["mismatches"]) + list(df["mismatches"])
    # The reference-mix file against the recomputation from the rows.
    for k in ("wR", "wM", "wL"):
        st, d, tol, why = C.classify("derived", raw["mix_file"][k], raw["mix_recomputed"][k])
        if st == "mismatch":
            extra_mm.append({"path": f"manifests/2025-09-reference-mix.json:{k}",
                             "report": raw["mix_file"][k], "check": raw["mix_recomputed"][k],
                             "tol": tol, "reason": "reference-mix file differs from the rows"})
    spot = raw.get("spot")
    if spot is not None:
        for r in spot["results"]:
            if not r.get("match"):
                extra_mm.append({"path": f"spot_refit/{r['month']}/{r['fit']}/band{r['band']}"
                                         f"/r{r['replicate']}", "report": None, "check": None,
                                 "tol": None, "reason": r.get("error") or
                                 "replicate coefficients or convergence not reproduced"})
    res["mismatched"] += extra_mm
    rules_out = checked.rules_out
    flagged = {m: list(raw["diagnostic"][m]["flagged_bands"]) for m in A.MONTHS}
    hc = holdout_comparison(rules_out["tests"], A.MAIN, A.HOLD, raw.get("n_shards", {}),
                            flagged)
    warnings = [{"month": d["month"], "fit": d["fit"], "band": d["band"], **w}
                for d in raw.get("distributional", []) for w in d.get("warnings", [])]
    out = {
        "matched": res["matched"],
        "mismatched": res["mismatched"],
        "excluded": res["excluded"],
        "unmapped": res["unmapped"],
        "alternative_readings": res["alternative_readings"],
        "warnings": warnings,
        "distributional_summary": RF.distributional_summary(raw.get("distributional", [])),
        "coverage": res["coverage"],
        "status_consistency": res["status_consistency"],
        "exit_test": exit_test(res),
        "shared_choices": SHARED_CHOICES,
        "shared_inputs": SHARED_INPUTS,
        "checker_changes": list(C.CHECKER_CHANGES),
        "spot_refits": None if spot is None else {"summary": spot["summary"],
                                                  "results": spot["results"]},
        "point_files": pf,
        "diagnostics_files": df["summary"],
        "holdout_comparison": hc,
        "settings_comparison": compare_settings((report.get("settings") or {}).get("rules")
                                                or {}),
        "inputs": raw["inputs"],
        "report_sha256": report_sha256,
        "code_commit": raw["git"],
        "allow_dirty": bool(allow_dirty),
        "library_versions": A.checker_library_versions(),
        "timings_seconds": raw.get("timings", {}),
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "licence": LICENCE,
    }
    out["coverage"]["mismatched_other"] = len(extra_mm)
    return C._jsonable(out)


def _print_counts(check: dict, seconds: float) -> None:
    cov = check["coverage"]
    print(f"leaves {cov['total_leaves']}: compared {cov['compared']} (matched "
          f"{cov['matched']}, float32 band {cov['float32']}, mismatched {cov['mismatched']}),"
          f" excluded {cov['excluded']}, unmapped {cov['unmapped']}; container checks "
          f"{cov['container_checks']}; other mismatches {cov.get('mismatched_other', 0)}; "
          f"warnings {len(check['warnings'])}; runtime {seconds:.0f} s")
    print(f"missing in report: {cov.get('missing_in_report', 0)}")
    for fam, sc in check.get("status_consistency", {}).items():
        print(f"  status consistency {fam}: n {sc.get('n')}, distinct report values "
              f"{sc.get('n_distinct_report_values')}, one-to-one {sc.get('one_to_one')}")
    for m in check["mismatched"][:100]:
        print("  mismatch:", m["path"])
    for u in check["unmapped"][:100]:
        print("  unmapped:", u["normalised"])
    print("exit test:", "passed" if check["exit_test"]["passed"] else "failed")


def cmd_run(args, root: Path = load.ROOT, git_state=A.git_state, compute=A.compute) -> int:
    state = git_state(root)
    if state["dirty"] and not args.allow_dirty:
        print("refusing: the working tree is dirty (commit first, or pass --allow-dirty)",
              file=sys.stderr)
        return 2
    t0 = time.time()
    rpath = root / "reports" / "report.json"
    report = json.loads(rpath.read_text())
    print("recomputing (paths and counts only) ...")
    raw = compute(root, processes=args.processes, report_inputs=report.get("inputs") or {})
    checked = A.build(raw)
    ctx = {"is_ancestor": lambda c: A.is_ancestor(c, root)}
    check = make_check(report, raw, checked, _sha(rpath), args.allow_dirty, ctx)
    out = Path(args.out)
    out = out if out.is_absolute() else root / out
    out.write_text(json.dumps(check, indent=1, allow_nan=False) + "\n")
    _print_counts(check, time.time() - t0)
    print(f"wrote {out.relative_to(root) if out.is_relative_to(root) else out}")
    return 0 if check["exit_test"]["passed"] else 1


# ---------------------------------------------------------------------------
# figures

def _tree_hashes(d: Path, skip=("check.json",)) -> dict[str, str]:
    if not d.is_dir():
        return {}
    return {str(p.relative_to(d)): _sha(p) for p in sorted(d.rglob("*"))
            if p.is_file() and p.name not in skip}


REBUILD_IGNORED = (("code_commit", "commit"), ("created_utc",))


def report_json_diff(a: dict, b: dict, ignored=REBUILD_IGNORED) -> list[str]:
    """Leaf paths (indices collapsed, no values) where the committed and the
    rebuilt report.json differ, apart from the ignored build-metadata paths."""
    ign = {tuple(p) for p in ignored}
    out = set()
    for x, y in ((a, b), (b, a)):
        for path, v in C.leaves(x):
            if path in ign:
                continue
            w = C.get(y, path)
            if w is C._MISSING or not C.exact_equal(v, w):
                out.add(C._collapse(path))
    return sorted(out)


def compare_rebuild(before: dict, after: dict, report_before: dict | None,
                    report_after: dict | None) -> dict:
    files = sorted(set(before) | set(after))
    res = {f: ("identical" if before.get(f) == after.get(f) else
               "missing after rebuild" if f not in after else
               "new in rebuild" if f not in before else "differs") for f in files}
    diff, eq, commit = None, None, None
    if report_before is not None and report_after is not None:
        diff = report_json_diff(report_before, report_after)
        eq = not diff
        commit = (report_after.get("code_commit") or {}).get("commit")
    others = all(v == "identical" for f, v in res.items() if f != "report.json")
    rj_ok = res.get("report.json") == "identical" or bool(eq)
    return {"files": res, "n_files": len(files),
            "n_identical": sum(v == "identical" for v in res.values()),
            "all_bytes_identical": all(v == "identical" for v in res.values()),
            "ignored_paths": [".".join(p) for p in REBUILD_IGNORED],
            "rebuilt_commit": commit,
            "report_json_differing_paths": diff,
            "report_json_equal_except_build_metadata": eq,
            "all_identical": bool(others and rj_ok and "report.json" in res)}


def cmd_figures(args, root: Path = load.ROOT, runner=subprocess.run) -> int:
    base = Path(args.scratch) if args.scratch else Path(tempfile.mkdtemp(prefix="check-fig-"))
    wt = base / "head"
    t0 = time.time()
    r = runner(["git", "worktree", "add", "--detach", str(wt), "HEAD"], cwd=root,
               capture_output=True, text=True)
    if r.returncode != 0:
        print("git worktree add failed", file=sys.stderr)
        shutil.rmtree(wt, ignore_errors=True)
        if not args.scratch:
            shutil.rmtree(base, ignore_errors=True)
        return 2
    res = {"files": {}, "n_files": 0, "n_identical": 0, "all_identical": False,
           "report_json_equal_except_build_metadata": None, "build_returncode": None,
           "error": None}
    try:
        rep = wt / "reports"
        before = _tree_hashes(rep)
        rb = json.loads((rep / "report.json").read_text()) if (rep / "report.json").is_file() \
            else None
        b = runner(["uv", "run", "--frozen", "python", "-m", "piecevalue.report", "build"],
                   cwd=wt, capture_output=True, text=True)
        after = _tree_hashes(rep)
        ra = json.loads((rep / "report.json").read_text()) if (rep / "report.json").is_file() \
            else None
        res = compare_rebuild(before, after, rb, ra)
        res["build_returncode"] = b.returncode
        res["head"] = A.git(["rev-parse", "HEAD"], root).stdout.strip()
    except Exception as e:  # recorded, never silent
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        res["seconds"] = round(time.time() - t0, 1)
        runner(["git", "worktree", "remove", "--force", str(wt)], cwd=root,
               capture_output=True, text=True)
        runner(["git", "worktree", "prune"], cwd=root, capture_output=True, text=True)
        if not args.scratch:
            shutil.rmtree(base, ignore_errors=True)
    cpath = Path(args.check)
    cpath = cpath if cpath.is_absolute() else root / cpath
    print(f"rebuild: {res['n_identical']} of {res['n_files']} files identical; build exit "
          f"{res['build_returncode']}; report.json equal except build metadata: "
          f"{res['report_json_equal_except_build_metadata']}")
    for p in res.get("report_json_differing_paths") or []:
        print("   report.json differs at", p)
    for f, s in res["files"].items():
        if s != "identical":
            print("  ", s, f)
    if cpath.is_file():
        check = json.loads(cpath.read_text())
        check["figures_rebuild"] = res
        cpath.write_text(json.dumps(check, indent=1, allow_nan=False) + "\n")
        print(f"wrote figures_rebuild into {cpath.name}")
    if res.get("error"):
        print("figures rebuild failed:", res["error"].split(":")[0], file=sys.stderr)
        return 2
    return 0 if res["all_identical"] else 1


def cmd_walk(args, root: Path = load.ROOT) -> int:
    report = json.loads((root / "reports" / "report.json").read_text())
    s = C.structure_walk(report)
    print(f"leaves {s['total_leaves']}: mapped {s['mapped']}, excluded {s['excluded']}, "
          f"unmapped {s['unmapped']}")
    for p in s["unmapped_paths"]:
        print("  unmapped:", p)
    return 0 if s["unmapped"] == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m piecevalue_check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default="reports/check.json")
    r.add_argument("--processes", type=int, default=4)
    r.add_argument("--allow-dirty", action="store_true")
    f = sub.add_parser("figures")
    f.add_argument("--scratch", default=None)
    f.add_argument("--check", default="reports/check.json")
    sub.add_parser("walk")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "figures":
        return cmd_figures(args)
    return cmd_walk(args)


if __name__ == "__main__":
    sys.exit(main())

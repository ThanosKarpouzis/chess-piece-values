"""Phase 3 exit test for one month: quotas, manifest against files, provenance, size.

Writes machine-generated JSON (default docs/phase3-check-<month>.json) and exits
nonzero if any check fails. Reads only; it changes nothing but the output file.

Usage: uv run scripts/check_month.py 2025-09 [--out PATH] [--require-combined]
       [--require-reference-mix] [--no-git]
"""

from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from piecevalue.extract import (  # noqa: E402
    QUOTA, output_paths, plan_path, read_manifest, validate_month,
)

N_BANDS = 8
BUDGET_BYTES = 150_000_000  # spec Changes item 11 (was 100 MB)
KINDS = ("games", "positions", "counts", "s5_games", "s5_positions")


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


def _rel(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


def check_quota(lines: list[dict], plan: dict) -> dict:
    quota = plan.get("quota", QUOTA)
    bands = {}
    for b in range(N_BANDS):
        taken = sum(int(ln.get("games_per_band", {}).get(str(b), 0)) for ln in lines)
        bands[str(b)] = {"taken": taken, "remaining": quota - taken, "at_quota": taken == quota}
    return {"ok": all(v["at_quota"] for v in bands.values()), "quota": quota, "bands": bands}


def check_files(root: Path, month: str, lines: list[dict]) -> dict:
    problems: list[str] = []
    seen_shards: set[int] = set()
    manifest_files: set[str] = set()
    totals = {"games": 0, "positions": 0}
    for ln in lines:
        shard = ln.get("shard")
        if shard in seen_shards:
            problems.append(f"shard {shard}: duplicate manifest line")
        seen_shards.add(shard)
        rows_path = ln.get("rows_path", {})
        rows_written = ln.get("rows_written", {})
        if set(rows_path) != set(rows_written):
            problems.append(f"shard {shard}: rows_path keys {sorted(rows_path)} != rows_written keys {sorted(rows_written)}")
        expected = output_paths(root, month, shard)
        for k, rel in rows_path.items():
            manifest_files.add(rel)
            if k in expected and (root / rel) != expected[k]:
                problems.append(f"shard {shard}: {k} path {rel} is not the expected {_rel(root, expected[k])}")
            path = root / rel
            if not path.exists():
                problems.append(f"shard {shard}: {rel} listed in manifest but missing")
                continue
            try:
                n = pq.ParquetFile(path).metadata.num_rows
            except Exception as exc:  # unreadable parquet
                problems.append(f"shard {shard}: {rel} unreadable: {exc}")
                continue
            if n != rows_written.get(k):
                problems.append(f"shard {shard}: {rel} has {n} rows, manifest says {rows_written.get(k)}")
        for k in ("games", "positions"):
            totals[k] += int(rows_written.get(k, 0))
    # files on disk for this month, main, s5- and counts alike
    dirs = set()
    for k in KINDS:
        dirs.add(output_paths(root, month, 0)[k].parent)
    on_disk: set[str] = set()
    for d in dirs:
        if d.is_dir():
            on_disk.update(_rel(root, f) for f in d.glob("*.parquet"))
            for f in d.iterdir():
                if f.is_file() and f.suffix != ".parquet":
                    problems.append(f"unexpected file {_rel(root, f)}")
    for rel in sorted(on_disk - manifest_files):
        problems.append(f"{rel} on disk without a manifest line")
    return {"ok": not problems, "problems": problems, "manifest_lines": len(lines),
            "files_in_manifest": len(manifest_files), "files_on_disk": len(on_disk),
            "total_games": totals["games"], "total_positions": totals["positions"]}


def check_provenance(lines: list[dict], plan: dict) -> dict:
    problems: list[str] = []
    revisions = {ln.get("revision") for ln in lines}
    if len(revisions) > 1 or (plan.get("revision") and revisions - {plan["revision"]}):
        problems.append(f"revisions differ: {sorted(map(str, revisions))}, plan {plan.get('revision')}")
    for ln in lines:
        s = ln.get("shard")
        if ln.get("study_settings") is not True:
            problems.append(f"shard {s}: study_settings is not true")
        if ln.get("allow_dirty") is not False:
            problems.append(f"shard {s}: allow_dirty is not false")
        if (ln.get("code_commit") or {}).get("dirty") is not False:
            problems.append(f"shard {s}: code_commit.dirty is not false")
    first_two = list(plan.get("permutation", [])[:2])
    s5_lines = sorted(ln["shard"] for ln in lines if ln.get("s5"))
    in_manifest = {ln["shard"] for ln in lines}
    want = sorted(s for s in first_two if s in in_manifest)
    if s5_lines != want:
        problems.append(f"S5 lines {s5_lines} != first two permutation shards present {want}")
    return {"ok": not problems, "problems": problems, "revision": sorted(map(str, revisions)),
            "s5_shards_expected": first_two, "s5_shards_done": s5_lines}


def check_size(root: Path, month: str, no_git: bool = False) -> dict:
    data = root / "data"
    per_month: dict[str, int] = {}
    total = 0
    if data.is_dir():
        for f in data.rglob("*"):
            rel = f.relative_to(data).parts
            if not f.is_file() or rel[0] == "local":
                continue
            size = f.stat().st_size
            total += size
            # data/<kind>/<month>/file or data/counts/<month>.parquet
            key = rel[1] if len(rel) >= 3 else (rel[1].removesuffix(".parquet") if len(rel) == 2 else "other")
            per_month[key] = per_month.get(key, 0) + size
    hist = None if no_git else git_history_bytes(root)
    repo_total = total + hist["bytes"] if hist else None
    gate = total if no_git else repo_total
    return {"ok": gate is not None and gate < BUDGET_BYTES,
            "working_tree_bytes": total, "working_tree_mb": total / 1e6,
            "git_history_only": hist,
            "git_history_only_bytes": None if hist is None else hist["bytes"],
            "repository_bytes": repo_total,
            "repository_mb": None if repo_total is None else repo_total / 1e6, "gated_on": "working_tree" if no_git else "repository",
            "budget_bytes": BUDGET_BYTES, "per_month_bytes": dict(sorted(per_month.items())),
            "note": ("working-tree files under data/ excluding data/local; history-only is the blob "
                     "bytes under data/ in reachable commits that are not at HEAD (spec items 4 and 5); "
                     "null means git failed and the check fails closed unless --no-git")}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_reference_mix(root: Path, month: str, lines: list[dict], require: bool) -> dict:
    path = root / "manifests" / f"{month}-reference-mix.json"
    if not path.exists():
        return {"ok": not require, "present": False, "required": require, "path": _rel(root, path)}
    ref = json.loads(path.read_text())
    sub: dict[str, bool] = {}
    errors: list[str] = []
    sub["allow_incomplete_false"] = ref.get("allow_incomplete") is False
    sub["code_commit_clean"] = (ref.get("code_commit") or {}).get("dirty") is False
    sub["shards_match_manifest"] = sorted(ref.get("shards", [])) == sorted(ln["shard"] for ln in lines)
    ok_hash = True
    for kind in ("games", "positions"):
        listed = (ref.get("sha256") or {}).get(kind) or {}
        if not listed:
            ok_hash = False
        for name, digest in listed.items():
            f = root / "data" / kind / month / name
            if not f.exists() or _sha256(f) != digest:
                ok_hash = False
                errors.append(f"sha256 mismatch or missing: {kind}/{name}")
    sub["sha256_match"] = ok_hash
    total_pos = sum(int(ln.get("rows_written", {}).get("positions", 0)) for ln in lines)
    sub["n_positions_match"] = ref.get("n_positions") == total_pos
    try:
        from piecevalue.counts import reference_mix
        fresh = reference_mix(root, month, allow_incomplete=False, allow_dirty=True)
        sub["shares_recomputed_equal"] = all(
            isinstance(ref.get(k), (int, float)) and abs(fresh[k] - ref[k]) <= 1e-12
            for k in ("wR", "wM", "wL"))
    except Exception as exc:  # integrity error, or not at quota
        sub["shares_recomputed_equal"] = False
        errors.append(f"recompute failed: {exc}")
    ok_all = all(sub.values())
    return {"ok": ok_all, "present": True, "required": require,
            "path": _rel(root, path), "all_subchecks_pass": ok_all, "subchecks": sub,
            "errors": errors, "role": ref.get("role"), "allow_dirty": ref.get("allow_dirty"),
            "force": ref.get("force")}


def check_combined(root: Path, month: str, total_positions: int, require: bool) -> dict:
    path = root / "data" / "counts" / f"{month}.parquet"
    if not path.exists():
        return {"ok": not require, "status": "missing", "required": require}
    try:
        n = pc.sum(pq.read_table(path, columns=["n"]).column("n")).as_py() or 0
    except Exception as exc:  # unreadable or no n column
        return {"ok": False, "status": "unreadable", "error": str(exc), "required": require}
    return {"ok": n == total_positions, "status": "present", "sum_n": n,
            "total_positions": total_positions, "required": require}


def main(argv=None, repo: Path = REPO) -> int:
    ap = argparse.ArgumentParser(prog="check_month")
    ap.add_argument("month")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--require-combined", action="store_true")
    ap.add_argument("--require-reference-mix", action="store_true")
    ap.add_argument("--no-git", action="store_true",
                    help="gate the size on the working tree only; otherwise git failure fails the check")
    args = ap.parse_args(argv)
    month = validate_month(args.month)
    out_path = args.out if args.out is not None else repo / "docs" / f"phase3-check-{month}.json"

    lines = read_manifest(repo, month)
    pp = plan_path(repo, month)
    plan = json.loads(pp.read_text()) if pp.exists() else {}
    checks = {}
    if not plan:
        checks["plan"] = {"ok": False, "problems": [f"{_rel(repo, pp)} missing"]}
    else:
        checks["plan"] = {"ok": True}
    checks["quota"] = check_quota(lines, plan)
    checks["files"] = check_files(repo, month, lines)
    checks["provenance"] = check_provenance(lines, plan)
    checks["size"] = check_size(repo, month, args.no_git)
    checks["combined_counts"] = check_combined(repo, month, checks["files"]["total_positions"],
                                               args.require_combined)
    checks["reference_mix"] = check_reference_mix(repo, month, lines, args.require_reference_mix)
    report = {
        "month": month,
        "ok": all(c["ok"] for c in checks.values()),
        "checks": checks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

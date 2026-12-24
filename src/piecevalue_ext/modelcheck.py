"""Spec checks 1 to 4, which must pass before any new-band or wide-category value is computed.

Writes ``extension/low-ratings/model-check.json`` (docs/spec-low-ratings.md section 7):

- check 1: the recorded extraction check passed, and the games and positions files are still
  the ones it covered;
- check 2: the primary model, fitted on band 800-999 through the extension's loader and design,
  reproduces every derived quantity in ``reports/report.json``;
- check 3: combining each main band alone with share 1 returns its points and intervals there;
- check 4: the main study's files are unchanged, and the full test suite passed. The suite is run
  separately (``uv run pytest``); ``--tests-passed`` records its count of passed tests, which
  this program cannot verify.

The file holds differences and counts, no estimate. ``require_passed`` is the gate: it also
compares the SHA-256 of every source file the results depend on, so any later change to the code
needs a new run, and it repeats checks 1 and 4 on the data and the main study's files as they are.

Usage: uv run python -m piecevalue_ext.modelcheck run --tests-passed N
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from piecevalue import model as M
from piecevalue import report as R
from piecevalue import sensitivity as SN
from piecevalue.extract import code_commit, library_versions
from piecevalue_ext import check, combine, common

TOLERANCE = 1e-6  # relative; fixed by spec section 7
CHECK_NAMES = ("1_same_extraction", "2_same_model", "3_same_combination",
               "4_main_study_untouched", "4_test_suite")
TESTS_NOTE = "count as stated by the operator with --tests-passed; not verified by this program"


def path(root) -> Path:
    return common.ext_dir(root) / "model-check.json"


def source_digests(root) -> dict[str, str]:
    """SHA-256 of every source file the results depend on."""
    root = Path(root)
    files = [*(root / "src" / "piecevalue").glob("*.py"),
             *(root / "src" / "piecevalue_ext").glob("*.py"), root / "uv.lock"]
    return {f.relative_to(root).as_posix(): common.sha256_file(f) for f in sorted(files)}


def main_bands(root) -> dict[str, dict]:
    """The band records of the main study's primary fit, main month."""
    doc = json.loads((Path(root) / "reports" / "report.json").read_text())
    return doc["primary"][common.MONTH]["bands"]


def relative_difference(value, reference) -> float:
    """|value - reference| / |reference|; 0 if both are missing, infinite if only one is."""
    missing = [v is None or not math.isfinite(v) for v in (value, reference)]
    if any(missing):
        return 0.0 if all(missing) else math.inf
    if value == reference:
        return 0.0
    return abs(value - reference) / abs(reference) if reference else math.inf


def _compare(pairs) -> dict:
    """Check record for (name, value, reference) triples."""
    diffs = {name: relative_difference(a, b) for name, a, b in pairs}
    return {"ok": bool(diffs) and max(diffs.values()) <= TOLERANCE, "tolerance": TOLERANCE,
            "compared": len(diffs), "max_relative_difference": max(diffs.values(), default=None),
            "problems": [f"{name} differs" for name, d in diffs.items() if not d <= TOLERANCE]}


def check_extraction(root) -> dict:
    """Check 1 as recorded, for the files as they are now."""
    doc = json.loads(common.check_path(root).read_text())
    problems = [] if doc["ok"] is True else ["the extraction check did not pass"]
    problems += [f"{name} did not pass" for name in ("same_rows", "eligible_counts")
                 if doc["checks"][name]["ok"] is not True]
    lines = common.read_manifest(root)
    pinned = doc["pinned_games_sha256"] or {}
    if set(pinned) != {str(ln["shard"]) for ln in lines}:
        problems.append("the extraction check does not cover the shards of the manifest")
    for ln in lines:
        s = ln["shard"]
        if common.sha256_file(common.games_path(root, s)) != pinned.get(str(s)):
            problems.append(f"shard {s}: games file changed since the extraction check")
        if common.sha256_file(common.positions_path(root, s)) != ln["positions_sha256"]:
            problems.append(f"shard {s}: positions file differs from the manifest")
    return {"ok": not problems, "problems": problems}


def check_model(root) -> dict:
    """Check 2: band 800-999 fitted through the extension's code path."""
    from piecevalue_ext import fits

    res = SN.fit(fits.prepare(root, "primary", common.MONTH, 0))
    ref = main_bands(root)["0"]["quantities"]
    out = _compare((q, res.derived[q], ref[q]["point"]) for q in M.DERIVED_NAMES)
    if not res.converged:
        out["ok"] = False
        out["problems"].append("the fit did not converge")
    return out


def check_combination(root) -> dict:
    """Check 3: every main band combined alone with share 1."""
    root = Path(root)
    reference, mix = main_bands(root), M.load_reference_mix(root)
    rep_dir, n = root / "data" / "replicates", SN.get_spec("primary").n_resamples
    pairs = []
    for b in common.MAIN_BAND_IDS:
        point = R.load_point(rep_dir, common.MONTH, "primary", b)
        reps = R.load_reps(rep_dir, common.MONTH, "primary", b, n)
        got = R._band_record(combine.combine_bands({b: point}, {b: reps}, {b: 1.0}, mix, n))
        for q in M.DERIVED_NAMES:
            a, r = got["quantities"][q], reference[str(b)]["quantities"][q]
            pairs.append((f"band {b} {q} point", a["point"], r["point"]))
            pairs += [(f"band {b} {q} {k}", a["interval"][k], r["interval"][k])
                      for k in ("lo", "hi", "failed")]
    return _compare(pairs)


def run(root, tests_passed: int | None = None) -> dict:
    """Run the checks, write the file and return it."""
    root = common.plain_path(root)
    passed = tests_passed is not None and tests_passed > 0
    results = (
        check._guard(check_extraction, root),
        check._guard(check_model, root),
        check._guard(check_combination, root),
        check._guard(check.check_main_study_untouched, root),
        {"ok": passed, "passed": tests_passed, "note": TESTS_NOTE,
         "problems": [] if passed else ["no passing run of the full test suite was recorded"]},
    )
    doc = {
        "month": common.MONTH,
        "ok": all(c["ok"] is True for c in results),
        "checks": dict(zip(CHECK_NAMES, results, strict=True)),
        "code_commit": code_commit(),
        "library_versions": library_versions(),
        "source_sha256": source_digests(root),
    }
    path(root).write_bytes(R.dumps_report(doc))
    return doc


def require_passed(root) -> None:
    """Raise ``RuntimeError`` unless checks 1 to 4 passed for exactly the current code and files."""
    root = Path(root)
    where = path(root)
    if not where.exists():
        raise RuntimeError(f"{where} is missing: run python -m piecevalue_ext.modelcheck first")
    try:
        doc = json.loads(where.read_text())
        checks_ok = doc["ok"] is True and all(doc["checks"][n]["ok"] is True for n in CHECK_NAMES)
        clean, digests = doc["code_commit"]["dirty"] is False, doc["source_sha256"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"{where} is not a valid model check: {exc!r}") from None
    if not checks_ok:
        raise RuntimeError(f"{where}: a check did not pass")
    if not clean:
        raise RuntimeError(f"{where} was written from a dirty or unknown working tree")
    now = source_digests(root)
    if changed := sorted(f for f in set(now) | set(digests) if now.get(f) != digests.get(f)):
        raise RuntimeError(f"source files changed since the model check: {', '.join(changed)}")
    for repeat in (check_extraction, check.check_main_study_untouched):
        now = check._guard(repeat, root)
        if now["ok"] is not True:
            raise RuntimeError(f"files changed since the checks: {'; '.join(now['problems'][:10])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.modelcheck")
    r = ap.add_subparsers(dest="cmd", required=True).add_parser("run", help="run checks 1 to 4")
    r.add_argument("--tests-passed", type=int, default=None, metavar="N",
                   help="tests passed in a full run of uv run pytest without failures")
    r.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        doc = run(args.root, args.tests_passed)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for name, c in doc["checks"].items():
        print(f"{'ok  ' if c['ok'] else 'FAIL'} {name}")
        if "max_relative_difference" in c:
            print(f"     {c['compared']} compared, largest relative difference "
                  f"{c['max_relative_difference']}")
        for p in c["problems"][:10]:
            print(f"     problem: {p}")
    if doc["code_commit"]["dirty"] is not False:
        print("written from a dirty or unknown tree: the report builder will not accept it")
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

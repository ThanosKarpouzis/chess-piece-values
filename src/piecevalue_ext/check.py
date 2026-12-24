"""Extraction exit test of the extension (docs/spec-low-ratings.md sections 3 and 7).

Writes ``extension/low-ratings/extraction-check.json`` and exits nonzero unless every check
passes. Reads only otherwise. It covers spec check 1, the first half of check 4, and the
consistency of files, manifest, plan and player numbers. It reports row, filter, class and
player counts only: no result or material statistic is computed.

The first complete passing run pins the SHA-256 of every final games file in that report, and
later runs compare with it. The manifest digests leave out the player columns, so a username
digest altered in scratch before ``finalise`` is not detected. A rerun after a commit updates
the size figures in the report.

Usage: uv run python -m piecevalue_ext.check run [--shard-file PATH] [--allow-incomplete]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from piecevalue.extract import GAME_INDEX_STRIDE, plan_path
from piecevalue_ext import common
from piecevalue_ext.size import check_size, git, require_toplevel

CLASSES = (0, 1)  # blitz, rapid
UNCHANGED_FILES = ("uv.lock", "scripts/check_month.py")
# Present or expected later in extension/low-ratings/, beside the games and positions files.
ALLOWED_FILES = ("manifest.jsonl", "extraction-check.json", "model-check.json", "report.json",
                 "report-check.json")
NOTE = ("Spec check 4 also needs the full test suite (uv run pytest), which is run separately "
        "and is not covered by this file.")


def _caps() -> dict[str, int | None]:
    return {str(b.id): b.cap for b in common.LOW_BANDS}


def _read(path: Path) -> pa.Table:
    with pq.ParquetFile(path) as f:
        return f.read()


# --------------------------------------------------------------------------- files


def _table_problems(name: str, table: pa.Table, schema: pa.Schema) -> list[str]:
    out = [] if table.schema.equals(schema) else [f"{name}: schema differs"]
    return out + [f"{name}: {table.column(c).null_count} nulls in {c}" for c in table.column_names
                  if c != "clock" and table.column(c).null_count]


def _key_problems(name: str, *keys: np.ndarray) -> list[str]:
    """Rows must be sorted by ``keys`` without repeats."""
    order = np.lexsort(keys[::-1])
    out = []
    if not np.array_equal(order, np.arange(len(order))):  # lexsort is stable
        out.append(f"{name}: not sorted")
    same = np.ones(max(len(order) - 1, 0), dtype=bool)
    for k in keys:
        same &= np.diff(k[order]) == 0
    if same.any():
        out.append(f"{name}: {int(same.sum())} duplicate keys")
    return out


def _selection_problems(line: dict, selected: Counter) -> list[str]:
    """Manifest filter counts against each other and against the games file."""
    entries = {(e["band"], e["cls"]): e for e in line["filters_band_class"]
               if e["band"] in common.LOW_BAND_IDS}
    want = {(b, c) for b in common.LOW_BAND_IDS for c in CLASSES}
    n = sum(e["band"] in common.LOW_BAND_IDS for e in line["filters_band_class"])
    if set(entries) != want or n != len(want):
        return ["filters_band_class does not list each new band and class once"]
    out = []
    for key in sorted(want | set(selected)):
        if selected[key] != entries.get(key, {}).get("selected"):
            out.append(f"band {key[0]} class {key[1]}: {selected[key]} games in the file, "
                       f"manifest selected {entries.get(key, {}).get('selected')}")
    for band in common.LOW_BANDS:
        total = sum(entries[band.id, c]["selected"] for c in CLASSES)
        capped = band.cap is not None and total >= band.cap
        if band.cap is not None and total > band.cap:
            out.append(f"band {band.id}: {total} games exceed the cap of {band.cap}")
        for c in CLASSES:
            e = entries[band.id, c]
            if e["selected"] != e["examined"] - e["clock"] - e["replay"]:
                out.append(f"band {band.id} class {c}: selected is not examined less clock and "
                           "replay failures")
            if e["examined"] > e["eligible"] or (not capped and e["examined"] != e["eligible"]):
                out.append(f"band {band.id} class {c}: {e['examined']} of {e['eligible']} "
                           "eligible games examined without reaching a cap")
    return out


def _shard_problems(root: Path, line: dict, totals: dict[str, Counter]) -> list[str]:
    """Problems of one shard's files against its manifest line; adds its rows to ``totals``."""
    shard = line["shard"]
    paths = {"games": common.games_path(root, shard), "positions": common.positions_path(root, shard)}
    out = []
    if line["month"] != common.MONTH:
        out.append(f"month is {line['month']!r}")
    if line["rows_path"] != {k: p.relative_to(root).as_posix() for k, p in paths.items()}:
        out.append("rows_path differs from the expected paths")
    missing = [k for k, p in paths.items() if not p.is_file()]
    if missing:
        return out + [f"{k} file missing" for k in missing]
    if common.sha256_file(paths["positions"]) != line.get("positions_sha256"):
        out.append("positions file digest differs from the manifest")
    if line["file_bytes"]["positions"] != paths["positions"].stat().st_size:
        out.append("positions file size differs from the manifest")
    games, positions = _read(paths["games"]), _read(paths["positions"])
    bad = (_table_problems("games", games, common.GAMES_SCHEMA)
           + _table_problems("positions", positions, common.POSITIONS_SCHEMA))
    if bad:
        return out + bad
    if common.games_digest(games) != line.get("games_digest"):
        out.append("games content differs from the manifest's games_digest")
    g = {c: games.column(c).to_numpy() for c in ("game", "band", "cls")}
    p = {c: positions.column(c).to_numpy() for c in ("game", "ply")}
    if line["rows_written"] != {"games": games.num_rows, "positions": positions.num_rows}:
        out.append("row counts differ from the manifest")
    out += _key_problems("games", g["game"]) + _key_problems("positions", p["game"], p["ply"])
    if (g["game"] // GAME_INDEX_STRIDE != shard).any():
        out.append("games of another shard present")
    if not np.isin(g["band"], common.LOW_BAND_IDS).all():
        out.append("games of another band present")
    if orphans := int((~np.isin(p["game"], g["game"])).sum()):
        out.append(f"{orphans} positions without a game")
    band_of = dict(zip(g["game"].tolist(), g["band"].tolist()))
    n_games = Counter(g["band"].tolist())
    n_positions = Counter(band_of.get(x) for x in p["game"].tolist())
    for name, found in (("games", n_games), ("positions", n_positions)):
        if line[f"{name}_per_band"] != {str(b): found[b] for b in common.LOW_BAND_IDS}:
            out.append(f"{name} per band differ from the manifest")
    selected = Counter(zip(g["band"].tolist(), g["cls"].tolist()))
    out += _selection_problems(line, selected)
    totals["games"] += n_games
    totals["positions"] += n_positions
    totals["selected"] += selected
    return out


def _unexpected(root: Path, shards: list[int]) -> list[str]:
    base = common.ext_dir(root)
    allowed = {base / name for name in ALLOWED_FILES}
    for s in shards:
        allowed |= {common.games_path(root, s), common.positions_path(root, s)}
    return [f"unexpected file {f.relative_to(root).as_posix()}" for f in sorted(base.rglob("*"))
            if f.is_symlink() or not (f.is_dir() or f in allowed
                                      or f.is_relative_to(base / "replicates"))]


def check_files(root: Path, plan: dict, lines: list[dict], allow_incomplete: bool = False,
                pinned: dict[str, str] | None = None) -> dict:
    """Files, manifest lines and plan agree, row by row where it matters; reports the totals.

    ``pinned`` holds the games files' SHA-256 of an earlier complete check, which must hold still.
    """
    problems, warnings = [], []
    permutation = plan["permutation"]
    if sorted(permutation) != list(range(common.N_SHARDS)):
        problems.append(f"the plan does not list shards 0 to {common.N_SHARDS - 1} once each")
    shards = [ln["shard"] for ln in lines]
    if missing := [s for s in permutation if s not in shards]:
        (warnings if allow_incomplete else problems).append(f"shards without a manifest line: {missing}")
    if shards != [s for s in permutation if s in shards]:
        problems.append("manifest lines are not one per shard in the plan's permutation order")
    totals = {k: Counter() for k in ("games", "positions", "selected")}
    eligible = Counter()
    for line in lines:
        try:
            problems += [f"shard {line['shard']}: {p}" for p in _shard_problems(root, line, totals)]
            for e in line["filters_band_class"]:
                eligible[e["band"], e["cls"]] += e["eligible"]
        except Exception as exc:  # malformed line or unreadable file: report it, check the rest
            problems.append(f"shard {line.get('shard')}: {type(exc).__name__}: {exc}")
    problems += _unexpected(root, shards)
    digests = {str(s): common.sha256_file(common.games_path(root, s))
               for s in sorted(set(shards)) if common.games_path(root, s).is_file()}
    if pinned is not None:
        problems += [f"shard {s}: games file differs from the one of the earlier complete check"
                     for s in sorted(set(pinned) | set(digests), key=int) if pinned.get(s) != digests.get(s)]
    bands = common.LOW_BAND_IDS
    return {
        "ok": not problems, "problems": problems, "warnings": warnings,
        "manifest_lines": len(lines),
        "games_sha256": digests,
        "totals": {
            "games_per_band": {str(b): totals["games"][b] for b in bands},
            "positions_per_band": {str(b): totals["positions"][b] for b in bands},
            "selected_per_band_class": {str(b): {str(c): totals["selected"][b, c] for c in CLASSES}
                                        for b in bands},
            "eligible_per_band_class": {str(b): {str(c): eligible[b, c] for c in CLASSES}
                                        for b in bands},
        },
    }


# --------------------------------------------------------------------------- other checks


def check_provenance(plan: dict, lines: list[dict]) -> dict:
    """Pinned inputs, study settings and clean code for every shard."""
    problems = [] if lines else ["no manifest lines"]
    if plan["revision"] != common.REVISION:
        problems.append("the plan's revision is not the pinned revision")
    for line in lines:
        s = line.get("shard")
        commit = line.get("code_commit") or {}
        for name, ok in (
            ("input_sha256", line.get("input_sha256") == plan["shard_sha256"][str(s)]),
            ("input_bytes", line.get("input_bytes") == plan["shard_bytes"][str(s)]),
            ("revision", line.get("revision") == plan["revision"]),
            ("study_settings", line.get("study_settings") is True),
            ("allow_dirty", line.get("allow_dirty") is False),
            ("code_commit", bool(commit.get("commit")) and commit.get("dirty") is False),
            ("cap_per_band", line.get("cap_per_band") == _caps()),
        ):
            if not ok:
                problems.append(f"shard {s}: {name} is not as required")
    return {"ok": not problems, "problems": problems, "revision": plan["revision"],
            "code_commits": sorted({str((ln.get("code_commit") or {}).get("commit")) for ln in lines})}


def check_players(root: Path) -> dict:
    """Each band's player numbers are exactly 0..N-1 (spec section 3, "Player index")."""
    problems, n_players = [], {}
    seen = {b: [] for b in common.LOW_BAND_IDS}
    for path in sorted((common.ext_dir(root) / "games").glob("*.parquet")):
        t = _read(path)
        if not t.schema.equals(common.GAMES_SCHEMA):  # also rules out a digest column
            problems.append(f"{path.name}: schema differs")
            continue
        band = t.column("band").to_numpy()
        for b in seen:
            seen[b] += [np.unique(t.column(c).to_numpy()[band == b])
                        for c in ("white_player", "black_player")]
    for b, parts in seen.items():
        ids = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int32)
        n_players[str(b)] = len(ids)
        if not len(ids) or not np.array_equal(ids, np.arange(len(ids))):
            problems.append(f"band {b}: player numbers are not 0 to N-1 (N = {len(ids)})")
    return {"ok": not problems, "problems": problems, "players_per_band": n_players}


def check_main_study_untouched(root: Path) -> dict:
    """Spec check 4, first half: the main study's files equal those of the approved commit."""
    require_toplevel(root)
    paths = (*common.MAIN_STUDY_PATHS, *UNCHANGED_FILES)
    listed = {
        "changed": git(root, "diff", "--name-only", "-z", "--no-renames", "--no-ext-diff",
                       f"{common.MAIN_STUDY_COMMIT}^{{commit}}", "--", *paths),
        "untracked": git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *paths),
    }
    problems = [f"{what}: {f.decode(errors='replace')}" for what, out in listed.items()
                for f in out.split(b"\0") if f]
    return {"ok": not problems, "problems": problems, "compared_with": common.MAIN_STUDY_COMMIT,
            "paths": list(paths)}


def check_git_files(root: Path) -> dict:
    """Git holds nothing of scratch, and extension/ holds nothing beside low-ratings/."""
    require_toplevel(root)
    scratch = git(root, "ls-files", "-z", "--", "scratch")
    ext = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "extension")
    problems = [f"tracked scratch file {f.decode(errors='replace')}" for f in scratch.split(b"\0") if f]
    problems += [f"file outside extension/low-ratings: {f.decode(errors='replace')}"
                 for f in ext.split(b"\0") if f and not f.startswith(b"extension/low-ratings/")]
    return {"ok": not problems, "problems": problems}


def check_below_400(lines: list[dict]) -> dict:
    """The category under 400 is empty by design (spec section 2)."""
    total = sum(line["below_400"] for line in lines)
    return {"ok": bool(lines) and total == 0, "total": total}


def _same_rows(root: Path, shard_file) -> dict:
    from piecevalue_ext.extract import same_rows_check
    return same_rows_check(root, shard_file, workers=4)


def _eligible_counts(root: Path) -> dict:
    from piecevalue_ext.extract import eligible_counts_match
    return eligible_counts_match(root)


# --------------------------------------------------------------------------- run


def _guard(check, *args) -> dict:
    """A check that cannot be completed has failed."""
    try:
        return check(*args)
    except Exception as exc:
        return {"ok": False, "problems": [f"not completed: {type(exc).__name__}: {exc}"]}


def _pinned(root: Path) -> dict[str, str] | None:
    """Games file digests pinned by an earlier complete check; an unreadable report is an error."""
    path = common.check_path(root)
    if not path.exists():
        return None
    try:
        pinned = json.loads(path.read_text(encoding="utf-8"))["pinned_games_sha256"]
        if pinned is None or (len(pinned) == common.N_SHARDS and all(
                re.fullmatch("[0-9]+", s) and re.fullmatch("[0-9a-f]{64}", d) for s, d in pinned.items())):
            return pinned
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    raise RuntimeError(f"{path} is not a valid report; restore it from git, or delete it if it was never "
                       "committed")


def run(root, shard_file=None, allow_incomplete: bool = False) -> dict:
    """Run every check, write the report and return it. Trial runs are never ok overall.

    Pinned digests are carried over even when this run fails, so a failure cannot replace them.
    """
    root = common.plain_path(root)
    pinned = _pinned(root)

    def with_inputs(check, *args):
        plan = json.loads(plan_path(root, common.MONTH).read_text(encoding="utf-8"))
        return check(plan, common.read_manifest(root), *args)

    checks = {
        "files": _guard(with_inputs, lambda plan, lines: check_files(
            root, plan, lines, allow_incomplete, pinned)),
        "provenance": _guard(with_inputs, check_provenance),
        "players": _guard(check_players, root),
        "below_400": _guard(with_inputs, lambda plan, lines: check_below_400(lines)),
        "main_study_untouched": _guard(check_main_study_untouched, root),
        "git_files": _guard(check_git_files, root),
        "size": _guard(check_size, root),
        "eligible_counts": _guard(_eligible_counts, root),
        "same_rows": _guard(_same_rows, root, shard_file),
    }
    checks_ok = all(c.get("ok") is True for c in checks.values())
    ok = checks_ok and not allow_incomplete
    if pinned is None and ok:
        pinned = checks["files"]["games_sha256"]
    report = {
        "month": common.MONTH,
        "ok": ok,
        "allow_incomplete": allow_incomplete,
        "checks_ok": checks_ok,
        "note": NOTE,
        "totals": checks["files"].pop("totals", None),
        "pinned_games_sha256": pinned,
        "checks": checks,
    }
    _write_json(common.check_path(root), report)
    return report


def _write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _print_summary(report: dict) -> None:
    for name, c in report["checks"].items():
        print(f"{'ok  ' if c.get('ok') is True else 'FAIL'} {name}")
        for kind in ("problems", "warnings"):
            for p in (c.get(kind) or [])[:10]:
                print(f"     {kind[:-1]}: {p}")
    print(json.dumps({"totals": report["totals"], "ok": report["ok"],
                      "players_per_band": report["checks"]["players"].get("players_per_band"),
                      "size_bytes": report["checks"]["size"].get("total_bytes"),
                      "allow_incomplete": report["allow_incomplete"]}, indent=2))
    print(report["note"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.check")
    r = ap.add_subparsers(dest="cmd", required=True).add_parser("run", help="run the exit test")
    r.add_argument("--shard-file", type=Path, default=None,
                   help="local copy of shard 44 for check 1a (downloaded if not given)")
    r.add_argument("--allow-incomplete", action="store_true",
                   help="trial run: missing shards are a warning, and the result is never ok")
    r.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        report = run(args.root, args.shard_file, args.allow_incomplete)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_summary(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

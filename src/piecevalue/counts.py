"""Counts table: positions aggregated by model covariates (spec section 5.5)."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from piecevalue.dbconfig import DUCKDB_CONFIG

MAIN_MONTH = "2025-09"  # the reference mix is computed once, from the main month

KEYS = (
    "band", "cls", "phase", "stm", "dP", "dN", "dB", "dR", "dQ", "BP",
    "rd_bin", "clock_bin", "result",
)

SCHEMA = pa.schema(
    [
        pa.field("band", pa.int8(), nullable=False),
        pa.field("cls", pa.int8(), nullable=False),
        pa.field("phase", pa.int8(), nullable=False),
        pa.field("stm", pa.int8(), nullable=False),
        pa.field("dP", pa.int8(), nullable=False),
        pa.field("dN", pa.int8(), nullable=False),
        pa.field("dB", pa.int8(), nullable=False),
        pa.field("dR", pa.int8(), nullable=False),
        pa.field("dQ", pa.int8(), nullable=False),
        pa.field("BP", pa.int8(), nullable=False),
        pa.field("rd_bin", pa.int16(), nullable=False),
        pa.field("clock_bin", pa.int8(), nullable=True),
        pa.field("result", pa.float32(), nullable=False),
        pa.field("n", pa.int64(), nullable=False),
    ]
)

_ORDER = ", ".join(f"{k} ASC NULLS LAST" for k in KEYS)

_BUILD_SQL = f"""
SELECT
    g.band::TINYINT AS band,
    g.cls::TINYINT AS cls,
    p.phase::TINYINT AS phase,
    p.stm::TINYINT AS stm,
    p.dP::TINYINT AS dP, p.dN::TINYINT AS dN, p.dB::TINYINT AS dB,
    p.dR::TINYINT AS dR, p.dQ::TINYINT AS dQ, p.BP::TINYINT AS BP,
    floor(g.rating_diff::DOUBLE / 25.0)::SMALLINT AS rd_bin,
    CASE
        WHEN p.clock IS NULL THEN NULL
        WHEN p.clock::DOUBLE < -1 THEN 0
        WHEN p.clock::DOUBLE < -0.25 THEN 1
        WHEN p.clock::DOUBLE <= 0.25 THEN 2
        WHEN p.clock::DOUBLE <= 1 THEN 3
        ELSE 4
    END::TINYINT AS clock_bin,
    g.result::FLOAT AS result,
    count(*)::BIGINT AS n
FROM read_parquet(?) AS p
JOIN read_parquet(?) AS g ON p.game = g.game
GROUP BY ALL
ORDER BY {_ORDER}
"""

_COMBINE_SQL = f"""
SELECT {", ".join(KEYS)}, sum(n)::BIGINT AS n
FROM read_parquet(?)
GROUP BY ALL
ORDER BY {_ORDER}
"""


@contextlib.contextmanager
def _connect(tmp_dir=None):
    """DuckDB connection with extract's settings and a private temp directory.

    The temp directory is made inside tmp_dir when given, else in the system temp dir.
    """
    tmp = tempfile.mkdtemp(prefix="piecevalue-duckdb-", dir=None if tmp_dir is None else str(tmp_dir))
    con = duckdb.connect(config={**DUCKDB_CONFIG, "temp_directory": tmp})
    try:
        yield con
    finally:
        con.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _fetch(sql: str, params: list, tmp_dir=None) -> pa.Table:
    with _connect(tmp_dir) as con:
        tbl = con.sql(sql, params=params).to_arrow_table()
    return tbl.select(SCHEMA.names).cast(SCHEMA)


def build_counts(games_path, positions_path, tmp_dir=None) -> pa.Table:
    """Counts table from one games file and one positions file."""
    return _fetch(_BUILD_SQL, [str(positions_path), str(games_path)], tmp_dir)


def _write_atomic(table: pa.Table, out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_counts(games_path, positions_path, out_path, tmp_dir=None) -> int:
    """Build and write one chunk's counts file; returns the number of rows."""
    table = build_counts(games_path, positions_path, tmp_dir)
    with _connect(tmp_dir) as con:
        n_pos = con.sql(
            "SELECT count(*) FROM read_parquet(?)", params=[str(positions_path)]
        ).fetchall()[0][0]
    n_counted = sum(table.column("n").to_pylist())
    if n_counted != n_pos:
        raise ValueError(
            f"counts cover {n_counted} of {n_pos} position rows "
            "(positions without a matching game?)"
        )
    _write_atomic(table, out_path)
    return table.num_rows


def combine_counts(paths, out_path, tmp_dir=None) -> int:
    """Sum n over identical keys across chunk files; returns the number of rows."""
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("no input files")
    table = _fetch(_COMBINE_SQL, [paths], tmp_dir)
    _write_atomic(table, out_path)
    return table.num_rows


class ReferenceMixError(Exception):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_SHARD_RE = re.compile(r"shard-([0-9]+)\.parquet")


def _shard_set(directory: Path) -> dict[int, Path]:
    out = {}
    for p in directory.glob("shard-*.parquet"):  # s5-shard-* does not match
        m = _SHARD_RE.fullmatch(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def _pq_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def reference_mix(root, month: str, allow_incomplete: bool = False,
                  allow_dirty: bool = False) -> dict:
    """Reference mix (spec 6.1) over the month's main-sample positions, all bands.

    Raises ReferenceMixError when an integrity check fails.
    """
    from piecevalue import extract  # lazy: extract imports this module

    root = Path(root)
    if month != MAIN_MONTH:
        raise ReferenceMixError(
            f"the reference mix is computed from the main month {MAIN_MONTH} only, not {month}"
        )
    commit = extract.code_commit()
    if commit["dirty"] is not False and not allow_dirty:
        raise ReferenceMixError(
            f"code is dirty or its state is unknown ({commit}); commit first or pass --allow-dirty"
        )
    manifest = extract.read_manifest(root, month)
    if not manifest:
        raise ReferenceMixError(f"no manifest lines for {month}")
    man_shards = [int(r["shard"]) for r in manifest]
    if len(set(man_shards)) != len(man_shards):
        raise ReferenceMixError("duplicate shards in the manifest")
    expected = set(man_shards)
    dirs = {
        "games": root / "data" / "games" / month,
        "positions": root / "data" / "positions" / month,
        "counts": root / "data" / "counts" / month,
    }
    found = {k: _shard_set(d) for k, d in dirs.items()}
    for kind, fs in found.items():
        missing, extra = sorted(expected - set(fs)), sorted(set(fs) - expected)
        if missing:
            raise ReferenceMixError(f"{kind}: shard files missing for manifest shards {missing}")
        if extra:
            raise ReferenceMixError(f"{kind}: shard files not in the manifest: {extra}")
    for rec in manifest:
        s = int(rec["shard"])
        for kind in ("games", "positions"):
            have, want = _pq_rows(found[kind][s]), rec["rows_written"][kind]
            if have != want:
                raise ReferenceMixError(
                    f"shard {s}: {kind} file has {have} rows, manifest says {want}"
                )
    plan_file = root / "manifests" / f"{month}-plan.json"
    quota = json.loads(plan_file.read_text(encoding="utf-8"))["quota"]
    per_band_games = {b: 0 for b in range(8)}
    for rec in manifest:
        for b, n in rec["games_per_band"].items():
            per_band_games[int(b)] += int(n)
    short = {b: n for b, n in per_band_games.items() if n != quota}
    if short and not allow_incomplete:
        raise ReferenceMixError(
            f"bands not at quota {quota}: {short}; pass --allow-incomplete to proceed"
        )

    games_files = [str(found["games"][s]) for s in sorted(expected)]
    pos_files = [str(found["positions"][s]) for s in sorted(expected)]
    with _connect() as con:
        n_pos_files = con.sql(
            "SELECT count(*) FROM read_parquet(?)", params=[pos_files]
        ).fetchall()[0][0]
        dup = con.sql(
            "SELECT count(*) FROM (SELECT game FROM read_parquet(?) GROUP BY game "
            "HAVING count(*) > 1)", params=[games_files]
        ).fetchall()[0][0]
        if dup:
            raise ReferenceMixError(f"{dup} game ids occur more than once in the games files")
        joined = con.sql(
            "SELECT count(*), "
            "count(*) FILTER (WHERE g.cls = 1), "
            "count(*) FILTER (WHERE p.phase = 1), "
            "count(*) FILTER (WHERE p.phase = 2), "
            "count(*) FILTER (WHERE p.phase = 0), "
            "count(*) FILTER (WHERE g.cls IN (0, 1)) "
            "FROM read_parquet(?) p JOIN read_parquet(?) g ON p.game = g.game",
            params=[pos_files, games_files],
        ).fetchall()[0]
        by_band = con.sql(
            "SELECT g.band, count(*) FROM read_parquet(?) p "
            "JOIN read_parquet(?) g ON p.game = g.game GROUP BY g.band ORDER BY g.band",
            params=[pos_files, games_files],
        ).fetchall()
        n_counts = con.sql(
            "SELECT coalesce(sum(n), 0)::BIGINT FROM read_parquet(?)",
            params=[[str(found["counts"][s]) for s in sorted(expected)]],
        ).fetchall()[0][0]
    n_pos, n_rapid, n_mid, n_light, n_heavy, n_cls_ok = (int(x) for x in joined)
    if n_pos != n_pos_files:
        raise ReferenceMixError(
            f"{n_pos_files - n_pos} position rows do not join to exactly one game "
            f"({n_pos} of {n_pos_files} joined)"
        )
    if n_cls_ok != n_pos:
        raise ReferenceMixError("position rows whose game has a class outside 0, 1")
    if n_heavy + n_mid + n_light != n_pos:
        raise ReferenceMixError("position rows with a phase outside 0, 1, 2")
    if n_pos != int(n_counts):
        raise ReferenceMixError(
            f"positions ({n_pos}) differ from the sum of n in the counts files ({int(n_counts)})"
        )
    if n_pos == 0:
        raise ReferenceMixError("no positions")
    return {
        "month": month,
        "wR": n_rapid / n_pos,
        "wM": n_mid / n_pos,
        "wL": n_light / n_pos,
        "n_positions": n_pos,
        "n_rapid": n_rapid,
        "n_mid": n_mid,
        "n_light": n_light,
        "n_positions_per_band": {str(int(b)): int(n) for b, n in by_band},
        "games_per_band": {str(b): n for b, n in per_band_games.items()},
        "quota": quota,
        "allow_incomplete": bool(allow_incomplete),
        "allow_dirty": bool(allow_dirty),
        "role": "main",
        "shards": sorted(expected),
        "sha256": {
            "games": {Path(f).name: _sha256(Path(f)) for f in games_files},
            "positions": {Path(f).name: _sha256(Path(f)) for f in pos_files},
        },
        "definition": (
            "wR, wM, wL: shares of rapid (cls = 1), middle-phase (phase = 1) and light-phase "
            "(phase = 2) positions over all selected main-sample positions of the month, all "
            "bands together; used unchanged for the holdout (spec 6.1)"
        ),
        "code_commit": commit,
        "library_versions": extract.library_versions(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def write_reference_mix(root, month: str, allow_incomplete: bool = False,
                        allow_dirty: bool = False, force: bool = False) -> dict:
    out = Path(root) / "manifests" / f"{month}-reference-mix.json"
    if out.exists() and not force:
        raise ReferenceMixError(f"{out} exists; pass --force to overwrite")
    result = reference_mix(root, month, allow_incomplete, allow_dirty)
    result["force"] = bool(force)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue.counts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("combine", help="combine a month's chunk counts files")
    c.add_argument("--month", required=True, help="YYYY-MM")
    c.add_argument("--root", default="data/counts", help=argparse.SUPPRESS)
    r = sub.add_parser("reference", help="reference mix wR, wM, wL for a month (spec 6.1)")
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--root", default=".", help=argparse.SUPPRESS)
    r.add_argument("--allow-incomplete", action="store_true",
                   help="proceed although a band is below its quota")
    r.add_argument("--allow-dirty", action="store_true",
                   help="proceed although the code differs from HEAD")
    r.add_argument("--force", action="store_true",
                   help="overwrite an existing reference-mix file")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", args.month):
        ap.error("--month must look like YYYY-MM")
    if args.cmd == "reference":
        try:
            result = write_reference_mix(
                args.root, args.month, args.allow_incomplete, args.allow_dirty, args.force
            )
        except ReferenceMixError as exc:
            print(f"reference mix failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    root = Path(args.root)
    files = sorted((root / args.month).glob("shard-*.parquet"))
    if not files:
        print(f"no shard-*.parquet files in {root / args.month}", file=sys.stderr)
        return 1
    rows = combine_counts(files, root / f"{args.month}.parquet")
    print(f"{args.month}: {len(files)} files -> {rows} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

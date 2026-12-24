"""Extraction of the bands 400-599 and 600-799 from the 62 shards of 2025-09.

Implements docs/spec-low-ratings.md section 3 and check 1 of section 7. The filters,
selection order, replay, position draws and features are the main study's
(docs/spec.md sections 2, 4 and 5); the shard query is written anew because the original
fixes the 800 floor and the eight bands. The generic parts (download, clock and replay
examination, selection, table building) are imported from ``piecevalue.extract`` unchanged.

``run`` handles one shard at a time in the main study's permutation order: positions file,
pending games file (scratch only, with username digests), then one manifest line, last.
``finalise`` numbers the players and writes the games files once, after the last shard.
``check-same`` is check 1. The main study's plan and manifests are only read.

All input is untrusted, as in the main extractor: header strings and movetext come from a
public dump, SQL values are bound as parameters, write paths are built from integer shard
numbers, and input size, memory, scratch disk and run time are bounded. Nothing logged,
printed or written to the manifest holds a username, a digest of one, or a game result.

Usage:
    uv run python -m piecevalue_ext.extract run --shards N [--prefetch K]
        [--keep-download PATH] [--allow-dirty]
    uv run python -m piecevalue_ext.extract finalise
    uv run python -m piecevalue_ext.extract check-same [--shard-file PATH] [--out FILE]

Worker processes use the `forkserver` start method, so a script that calls `run` or
`same_rows_check` with workers > 1 must do so under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from piecevalue import extract as main_study
from piecevalue import features
from piecevalue.dbconfig import DUCKDB_CONFIG
from piecevalue_ext import common
from piecevalue_ext.common import LOW_BAND_IDS, LOW_BANDS, MAIN_BAND_IDS, MONTH, N_SHARDS

log = logging.getLogger("piecevalue_ext.extract")

CAPS = {b.id: b.cap for b in LOW_BANDS}  # games per shard; None takes every eligible game
CLASSES = tuple(range(main_study.N_CLASSES))
MAX_PREFETCH = 2
# Peak scratch: 1 + MAX_PREFETCH shard files of about 1 GB plus DuckDB's spill space.
SCRATCH_LIMIT_BYTES = 5_000_000_000
DUCKDB_TEMP_BYTES = 1_500_000_000
JOIN_SECONDS = 3.0  # wait for downloads still running when a run fails
CHECK_SHARD = 44  # check 1: the first shard of the permutation, main study's band 800-999
CHECK_BAND = 0

# ---------------------------------------------------------------------------
# SQL. Only constants of the study appear as literals; the file path and every
# data-dependent value are bound parameters.


def _band_of(col: str) -> str:
    """Band of one rating: the extension's below 800, the main study's 0..7 from 800 up."""
    low = " ".join(f"WHEN {col} BETWEEN {b.low} AND {b.high} THEN {b.id}" for b in LOW_BANDS)
    return f"CASE {low} WHEN {col} >= 800 THEN least((CAST({col} AS BIGINT) - 800) // 200, 7) END"


_HEADER_SQL = rf"""
CREATE OR REPLACE TEMP TABLE hdr AS
WITH src AS (
    SELECT
        file_row_number AS row,
        Site, White, Black, Result, Termination, WhiteTitle, BlackTitle,
        WhiteElo, BlackElo, WhiteRatingDiff, TimeControl, UTCDate, UTCTime
    FROM read_parquet($path, file_row_number = true)
), parsed AS (
    SELECT *,
        CASE WHEN regexp_full_match(TimeControl, '[0-9]{{1,6}}\+[0-9]{{1,6}}')
             THEN CAST(split_part(TimeControl, '+', 1) AS BIGINT)
                  + 40 * CAST(split_part(TimeControl, '+', 2) AS BIGINT)
        END AS d,
        {_band_of("WhiteElo")} AS wb,
        {_band_of("BlackElo")} AS bb
    FROM src
)
SELECT
    row, Site, White, Black, Result, WhiteElo, BlackElo, UTCDate, UTCTime,
    WhiteRatingDiff IS NOT NULL AS ok_rated,
    coalesce(Result IN ('1-0', '0-1', '1/2-1/2'), false) AS ok_result,
    CASE WHEN d BETWEEN 179 AND 478 THEN 0 WHEN d BETWEEN 479 AND 1498 THEN 1 END AS cls,
    CASE WHEN wb = bb THEN wb END AS band,
    -- A missing Termination is not 'Normal', so it is removed by the termination filter.
    coalesce(Termination = 'Normal', false) AS ok_term,
    coalesce(Termination = 'Time forfeit', false) AS is_forfeit,
    coalesce(WhiteTitle = 'BOT', false) OR coalesce(BlackTitle = 'BOT', false) AS is_bot,
    coalesce(regexp_full_match(Site, 'https://lichess\.org/[A-Za-z0-9]{{8}}'), false) AS ok_site
FROM parsed
"""

_SHARD_COUNTS_SQL = """
SELECT
    count(*) AS total,
    count(*) FILTER (WHERE NOT ok_rated) AS rated,
    count(*) FILTER (WHERE ok_rated AND NOT ok_result) AS result,
    count(*) FILTER (WHERE ok_rated AND ok_result AND cls IS NULL) AS time_control,
    count(*) FILTER (WHERE ok_rated AND ok_result AND cls IS NOT NULL AND band IS NULL) AS band,
    count(*) FILTER (WHERE ok_rated AND ok_result AND cls IS NOT NULL AND band IS NOT NULL) AS remaining,
    count(*) FILTER (WHERE WhiteElo < 400 OR BlackElo < 400) AS below_400,
    min(UTCDate + UTCTime) AS utc_first,
    max(UTCDate + UTCTime) AS utc_last
FROM hdr
"""

_PASS4 = "ok_rated AND ok_result AND cls IS NOT NULL AND band IS NOT NULL"

_BAND_CLASS_COUNTS_SQL = f"""
SELECT
    band, cls,
    count(*) AS passed_shard_filters,
    count(*) FILTER (WHERE NOT ok_term) AS termination,
    count(*) FILTER (WHERE is_forfeit) AS time_forfeit,
    count(*) FILTER (WHERE ok_term AND is_bot) AS bot,
    count(*) FILTER (WHERE ok_term AND NOT is_bot AND NOT ok_site) AS invalid_site,
    count(*) FILTER (WHERE ok_term AND NOT is_bot AND ok_site) AS eligible
FROM hdr
WHERE {_PASS4}
GROUP BY band, cls
"""
COUNT_FIELDS = ("passed_shard_filters", "termination", "time_forfeit", "bot", "invalid_site", "eligible")

_CANDIDATES_SQL = f"""
SELECT
    row, cls, Site,
    CAST(WhiteElo AS BIGINT) - CAST(BlackElo AS BIGINT) AS rating_diff,
    Result, White, Black,
    CAST(WhiteElo AS BIGINT) + CAST(BlackElo AS BIGINT) AS rating_sum
FROM hdr
WHERE {_PASS4} AND ok_term AND NOT is_bot AND ok_site AND band = $band
"""


# ---------------------------------------------------------------------------
# Plan, manifest and scratch


def read_plan(root) -> dict:
    """The main study's plan for the month (read only), checked against the code."""
    path = main_study.plan_path(Path(root), MONTH)
    plan = json.loads(path.read_text(encoding="utf-8"))
    want = {"month": MONTH, "revision": common.REVISION, "n_shards": N_SHARDS,
            "seed": main_study.month_seed(MONTH), "permutation": main_study.permutation(MONTH, N_SHARDS)}
    diff = [k for k, v in want.items() if plan.get(k) != v]
    if diff:
        raise RuntimeError(f"{path} does not match the code on {diff}")
    keys = {str(s) for s in range(N_SHARDS)}
    sha, size = plan.get("shard_sha256"), plan.get("shard_bytes")
    if not (isinstance(sha, dict) and set(sha) == keys
            and all(isinstance(v, str) and main_study.SHA256_RE.fullmatch(v) for v in sha.values())):
        raise RuntimeError(f"{path} lacks a valid SHA-256 for every shard")
    if not (isinstance(size, dict) and set(size) == keys
            and all(type(v) is int and 0 < v <= main_study.MAX_DOWNLOAD_BYTES for v in size.values())):
        raise RuntimeError(f"{path} lacks a valid size for every shard")
    return plan


def _records(root) -> dict[int, dict]:
    """Manifest records by shard; a duplicate, foreign or out-of-range line is an error."""
    out: dict[int, dict] = {}
    for rec in common.read_manifest(root):
        s = main_study.validate_shard(rec.get("shard"), N_SHARDS)
        if s in out or rec.get("month") != MONTH or rec.get("revision") != common.REVISION:
            raise RuntimeError(f"{common.manifest_path(root)}: duplicate or foreign line for shard {s}")
        out[s] = rec
    return out


def _append_manifest(root, record: dict) -> None:
    """Append one line in a single fsync'd write; a short write is undone."""
    path = common.manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        before = os.fstat(fd).st_size
        if os.write(fd, line) != len(line):
            os.ftruncate(fd, before)
            raise OSError(f"{path}: short write; line removed")
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_dir(path.parent)


def _refuse_dirty_lines(records: dict[int, dict]) -> None:
    bad = [s for s, rec in records.items() if rec.get("allow_dirty") is not False
           or (rec.get("code_commit") or {}).get("dirty") is not False]
    if bad:
        raise RuntimeError(f"the manifest has lines written from a dirty or unknown tree: shards {bad}")


def _fsync_dir(path: Path) -> None:
    """Make renames and new entries in a directory durable."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_temp(table: pa.Table, path: Path) -> Path:
    """Write table next to path under a temporary name, flushed to disk; the caller renames it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _write_parquet(table: pa.Table, path: Path) -> int:
    os.replace(_write_temp(table, path), path)
    _fsync_dir(path.parent)
    return path.stat().st_size


@contextlib.contextmanager
def _workspace(root):
    """An exclusive temporary directory under scratch, removed in every case.

    A lock file allows one process at a time, so any directory found at the start was left
    by a killed one and is removed. The directory ignores itself in git before anything else
    is written to it, because it holds username digests in parquet files.
    """
    scratch = common.scratch_dir(root)
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / ".gitignore").write_text("*\n", encoding="utf-8")
    with open(scratch / "lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another extension run holds {scratch / 'lock'}") from None
        for old in scratch.glob("work-*"):
            log.warning("removing leftover %s", old)
            shutil.rmtree(old, ignore_errors=True)
        work = Path(tempfile.mkdtemp(prefix="work-", dir=scratch))
        try:
            yield work
        finally:
            shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# Input files


def _identity(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _verify_local(src: Path, shard: int, plan: dict) -> str:
    """Check a local copy's name, size and SHA-256 against the plan; returns the digest."""
    name = main_study.shard_file_name(shard, N_SHARDS)
    if not src.is_file():
        raise FileNotFoundError(f"shard file not found: {src}")
    if src.name != name:
        raise ValueError(f"file name {src.name!r} does not match the expected shard file {name!r}")
    main_study._check_parquet_magic(src)
    if src.stat().st_size != plan["shard_bytes"][str(shard)]:
        raise RuntimeError(f"{src}: size {src.stat().st_size} != expected {plan['shard_bytes'][str(shard)]}")
    sha = main_study._sha256_file(src)
    if sha != plan["shard_sha256"][str(shard)]:
        raise RuntimeError(f"{src}: SHA-256 {sha} != expected {plan['shard_sha256'][str(shard)]}")
    return sha


class _Input(threading.Thread):
    """Gets one verified shard file in the background; result() waits and re-raises.

    A daemon thread: the main study's download cannot be cancelled, so a failed run waits only
    JOIN_SECONDS for those in progress. Once their directory is gone they cannot create
    another file, and they end with the process.
    """

    def __init__(self, shard: int, plan: dict, work: Path, local: Path | None = None):
        super().__init__(daemon=True, name=f"shard-{shard}")
        self.shard, self.plan, self.local = shard, plan, local
        self.dir = work / f"input-{shard:05d}"
        self.dir.mkdir()
        # The resolved path is read; the name is checked as given.
        self.src = common.plain_path(local or self.dir / main_study.shard_file_name(shard, N_SHARDS))
        self.identity = None
        self.sha, self.seconds, self.error = "", 0.0, None
        self.start()

    def run(self):
        t0 = time.monotonic()
        try:
            if self.local is not None:
                self.identity = _identity(self.src)  # before the digest is computed
                self.sha = _verify_local(self.local, self.shard, self.plan)
            else:
                url = main_study.shard_url(MONTH, self.shard, N_SHARDS)
                log.info("downloading %s", url)
                _, self.sha = main_study.download(
                    url, self.src, expected_size=self.plan["shard_bytes"][str(self.shard)],
                    expected_sha256=self.plan["shard_sha256"][str(self.shard)])
                self.identity = _identity(self.src)
        except BaseException as exc:
            self.error = exc
        self.seconds = time.monotonic() - t0

    def result(self) -> "_Input":
        self.join()
        if self.error is not None:
            raise RuntimeError(f"shard {self.shard}: input failed: {self.error}") from self.error
        return self

    def check_unchanged(self) -> None:
        """Refuse the rows read from src if the file changed since it was verified."""
        if _identity(self.src) != self.identity:
            raise RuntimeError(f"shard {self.shard}: {self.src} changed after it was verified")

    def discard(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# One shard


def _load_candidates(con, band: int) -> list[tuple]:
    """Eligible games of a band in the order and item layout of the main study's `_select`."""
    plen = len(main_study.SITE_PREFIX)
    items = [
        (features.game_hash(site[plen:]), int(row), int(cls), int(rd), result, wname, bname, int(rsum))
        for row, cls, site, rd, result, wname, bname, rsum
        in con.execute(_CANDIDATES_SQL, {"band": band}).fetchall()
    ]
    return sorted(items, key=lambda it: it[:2])


def _digest(name, game: int) -> bytes:
    """SHA-256 of the lower-cased username. Selected games must name both players."""
    if not isinstance(name, str) or not name:
        raise RuntimeError(f"game {game}: missing or empty username")
    return hashlib.sha256(name.lower().encode("utf-8")).digest()


def _pending_table(shard: int, games: pa.Table, selected: dict[int, list[tuple]]) -> pa.Table:
    """The main study's games table with its player columns replaced by username digests."""
    names = {shard * main_study.GAME_INDEX_STRIDE + it[1]: (it[5], it[6])
             for sel in selected.values() for it, _, _ in sel}
    ids = games["game"].to_pylist()
    cols = {f.name: games[f.name] for f in common.PENDING_SCHEMA if f.name in games.column_names}
    for k, col in enumerate(("white_sha", "black_sha")):
        cols[col] = pa.array([_digest(names[g][k], g) for g in ids], pa.binary(32))
    table = pa.table(cols, schema=common.PENDING_SCHEMA)
    table.validate(full=True)
    return table


def extract_bands(src: Path, shard: int, caps: dict[int, int | None], work: Path, workers: int) -> dict:
    """Filter, select and replay one verified shard file for the bands in caps.

    caps maps a band to its games per shard, None for every eligible game. Returns the
    pending games table, the positions table and the counts of the manifest line.
    """
    path = str(src)
    seconds = {}
    with tempfile.TemporaryDirectory(prefix="duckdb-", dir=work) as tmp:
        con = duckdb.connect(config={**DUCKDB_CONFIG, "temp_directory": tmp,
                                     "max_temp_directory_size": f"{DUCKDB_TEMP_BYTES}B"})
        try:
            t0 = time.monotonic()
            n_rows = main_study._check_input(con, path)
            con.execute(_HEADER_SQL, {"path": path})
            cur = con.execute(_SHARD_COUNTS_SQL)
            sc = dict(zip([d[0] for d in cur.description], cur.fetchone()))
            utc = [main_study._iso(sc.pop(k)) for k in ("utc_first", "utc_last")]
            sc = {k: int(v) for k, v in sc.items()}
            if sc["total"] != n_rows:
                raise RuntimeError(f"row count {sc['total']} != parquet metadata {n_rows}")
            counts = {(int(r[0]), int(r[1])): dict(zip(COUNT_FIELDS, map(int, r[2:])))
                      for r in con.execute(_BAND_CLASS_COUNTS_SQL).fetchall()}
            cands = {b: _load_candidates(con, b) for b in caps}
            seconds["filter"] = time.monotonic() - t0

            t0 = time.monotonic()
            sel = {(b, c): dict.fromkeys(
                ("examined", "clock", "replay", "replay_too_long", "replay_unexpected_error",
                 "selected", "rating_sum", "rating_n"), 0) for b in caps for c in CLASSES}
            # Without a cap the limit is the number of candidates, so all of them are examined.
            limits = {b: len(cands[b]) if cap is None else cap for b, cap in caps.items()}
            with main_study._Examiner(workers) as ex:
                selected = main_study._select(con, path, cands, limits, ex, sel)
            seconds["replay"] = time.monotonic() - t0
        finally:
            con.close()
    for b, cap in caps.items():
        examined = sum(sel[(b, c)]["examined"] for c in CLASSES)
        if len(selected[b]) < limits[b] and examined != len(cands[b]):
            raise RuntimeError(f"band {b}: only {examined} of {len(cands[b])} candidates examined")
    games, positions, games_pb, positions_pb = main_study._build_tables(shard, selected)
    empty = dict.fromkeys(COUNT_FIELDS, 0)
    return {
        "pending": _pending_table(shard, games, selected),
        "positions": positions,
        "utc_first": utc[0],
        "utc_last": utc[1],
        "below_400": sc.pop("below_400"),
        "filters_shard": sc,
        "filters_band_class": [
            {"band": b, "cls": c, **counts.get((b, c), empty), **sel.get((b, c), {})}
            for b in (*MAIN_BAND_IDS, *LOW_BAND_IDS) for c in CLASSES],
        "games_per_band": games_pb,
        "positions_per_band": positions_pb,
        "seconds": seconds,
    }


def _process(root: Path, inp: _Input, caps: dict, work: Path, workers: int, commit: dict,
             allow_dirty: bool, record: dict | None) -> dict:
    """Extract one shard and write its files. record is its manifest line, if it has one.

    With a manifest line only the pending file, lost with scratch, is written again, after
    the new rows are found equal to the committed ones. Without one, everything is written
    and the manifest line is appended last.
    """
    shard = inp.shard
    out = extract_bands(inp.src, shard, caps, work, workers)
    inp.check_unchanged()
    pending, positions = out.pop("pending"), out.pop("positions")
    pos_path, pend_path = common.positions_path(root, shard), common.pending_path(root, shard)
    rows = {"games": pending.num_rows, "positions": positions.num_rows}
    if record is not None:
        got = {"input_sha256": inp.sha, "rows_written": rows,
               "games_digest": common.games_digest(pending), **{
            k: out[k] for k in ("games_per_band", "positions_per_band", "filters_band_class")}}
        diff = [k for k, v in got.items() if record.get(k) != v]
        if (not pos_path.exists() or common.sha256_file(pos_path) != record.get("positions_sha256")
                or not pq.read_table(pos_path).equals(positions)):
            diff.append("positions file")
        if diff:
            raise RuntimeError(f"shard {shard}: re-extraction differs from the committed {diff}")
        _write_parquet(pending, pend_path)
        log.info("shard %d: pending games restored, manifest line kept", shard)
    else:
        t0 = time.monotonic()
        pos_bytes = _write_parquet(positions, pos_path)
        _write_parquet(pending, pend_path)
        seconds = {"download": inp.seconds, **out.pop("seconds"), "write": time.monotonic() - t0}
        _append_manifest(root, {
            "month": MONTH,
            "shard": shard,
            "revision": common.REVISION,
            "input_sha256": inp.sha,
            "input_bytes": inp.identity[2],
            **out,
            "cap_per_band": {str(b): cap for b, cap in caps.items()},
            "rows_written": rows,
            "rows_path": {"games": common.games_path(root, shard).relative_to(root).as_posix(),
                          "positions": pos_path.relative_to(root).as_posix()},
            "file_bytes": {"positions": pos_bytes},
            "positions_sha256": common.sha256_file(pos_path),
            "games_digest": common.games_digest(pending),
            "seconds": {k: round(v, 3) for k, v in seconds.items()},
            "code_commit": commit,
            "allow_dirty": bool(allow_dirty),
            "study_settings": caps == CAPS,
            "seeds_note": main_study.SEEDS_NOTE,
            "library_versions": main_study.library_versions(),
        })
        log.info("shard %d done: %d games, %d positions", shard, rows["games"], rows["positions"])
    return {"shard": shard, **rows, "restored": record is not None}


def run(n: int, *, root: Path | str = ".", prefetch: int = MAX_PREFETCH, keep_download=None,
        caps: dict[int, int | None] | None = None, workers: int = main_study.WORKERS,
        allow_dirty: bool = False) -> list[dict]:
    """Process the next n shards in permutation order that are not done.

    A shard is done if it has a manifest line and its pending or final games file. Up to
    prefetch following shards download while one is processed. With the study's caps (a real
    run) a dirty working tree is refused unless allow_dirty is set, and so is a manifest with
    lines from a dirty tree. Any failure stops the run; the shards finished before it stay done.
    """
    root = common.plain_path(root)
    caps = dict(CAPS if caps is None else caps)
    if n < 1:
        raise ValueError("--shards must be at least 1")
    if not 0 <= prefetch <= MAX_PREFETCH:
        raise ValueError(f"--prefetch must be 0..{MAX_PREFETCH} (peak scratch disk)")
    if keep_download is not None and n != 1:
        raise ValueError("--keep-download needs --shards 1")
    plan = read_plan(root)
    largest = sorted(plan["shard_bytes"].values())[-(1 + prefetch):]
    if sum(largest) + DUCKDB_TEMP_BYTES > SCRATCH_LIMIT_BYTES:
        raise RuntimeError("peak scratch disk could exceed 5 GB; lower --prefetch")
    commit = main_study.code_commit()
    if caps == CAPS and commit["dirty"] is not False and not allow_dirty:
        raise RuntimeError(
            f"working tree is dirty or unknown ({commit}); commit the code first or pass --allow-dirty")

    out: list[dict] = []
    with _workspace(root) as work:
        records = _records(root)
        cap_field = {str(b): cap for b, cap in caps.items()}
        if any(rec.get("cap_per_band") != cap_field for rec in records.values()):
            raise RuntimeError("the manifest has lines with other caps; refusing to mix settings")
        if not allow_dirty:
            _refuse_dirty_lines(records)
        todo = []
        for s in plan["permutation"]:
            final = common.games_path(root, s).exists()
            if final and s not in records:
                raise RuntimeError(f"shard {s} has a final games file but no manifest line")
            if s not in records or not (final or common.pending_path(root, s).exists()):
                todo.append(s)
        todo = todo[:n]
        if not todo:
            log.info("nothing to process")
        inputs: dict[int, _Input] = {}
        try:
            for i, s in enumerate(todo):
                for t in todo[i: i + 1 + prefetch]:
                    if t not in inputs:
                        inputs[t] = _Input(t, plan, work, Path(keep_download) if keep_download else None)
                inp = inputs[s].result()
                out.append(_process(root, inp, caps, work, workers, commit, allow_dirty, records.get(s)))
                inp.discard()
        except BaseException:
            until = time.monotonic() + JOIN_SECONDS
            for inp in inputs.values():
                inp.discard()
            for inp in inputs.values():
                inp.join(max(0.0, until - time.monotonic()))
            raise
    return out


# ---------------------------------------------------------------------------
# Final games files


def _read_pending(root, shard: int, rec: dict) -> pa.Table:
    """A shard's pending games, checked against its manifest line."""
    table = pq.read_table(common.pending_path(root, shard))
    if table.schema != common.PENDING_SCHEMA:
        raise RuntimeError(f"shard {shard}: unexpected schema in the pending file")
    table.validate(full=True)
    games = table["game"].to_pylist()
    lo = shard * main_study.GAME_INDEX_STRIDE
    if games != sorted(set(games)) or (games and not lo <= games[0] <= games[-1] < lo + main_study.GAME_INDEX_STRIDE):
        raise RuntimeError(f"shard {shard}: pending games are not sorted, unique and of this shard")
    per_band = Counter(table["band"].to_pylist())
    if ({str(b): per_band.pop(b, 0) for b in LOW_BAND_IDS} != rec["games_per_band"] or per_band
            or table.num_rows != rec["rows_written"]["games"]):
        raise RuntimeError(f"shard {shard}: pending games do not match the manifest line")
    if common.games_digest(table) != rec.get("games_digest"):
        raise RuntimeError(f"shard {shard}: pending games differ from the manifest's games_digest")
    return table


def _number_players(tables: dict[int, pa.Table]) -> dict[int, pa.Table]:
    """Replace digests by each player's 0-based rank among its band's distinct digests."""
    players: dict[int, set] = {b: set() for b in LOW_BAND_IDS}
    for t in tables.values():
        for col in ("white_sha", "black_sha"):
            for b, sha in zip(t["band"].to_pylist(), t[col].to_pylist()):
                players[b].add(sha)
    rank = {b: {sha: i for i, sha in enumerate(sorted(p))} for b, p in players.items()}
    out = {}
    for s, t in tables.items():
        cols = {f.name: t[f.name] for f in common.GAMES_SCHEMA if f.name in t.column_names}
        for side in ("white", "black"):
            cols[f"{side}_player"] = pa.array(
                [rank[b][sha] for b, sha in zip(t["band"].to_pylist(), t[f"{side}_sha"].to_pylist())],
                pa.int32())
        out[s] = pa.table(cols, schema=common.GAMES_SCHEMA)
        out[s].validate(full=True)
    return out


def finalise(root: Path | str = ".") -> dict:
    """Number the players and write the final games files, once, after the last shard.

    Every file is written under a temporary name before the first is renamed. Files that
    exist already must have the content computed again from the pending files; they are kept,
    so an interrupted call can be repeated. Pending and positions files must have the digests of
    the manifest, and no manifest line may come from a dirty tree.
    """
    root = common.plain_path(root)
    with _workspace(root):
        records = _records(root)
        shards = range(N_SHARDS)
        no_line = [s for s in shards if s not in records]
        if no_line:
            raise RuntimeError(f"{len(no_line)} shards have no manifest line: {no_line}")
        other = [s for s in shards if records[s].get("study_settings") is not True]
        if other:
            raise RuntimeError(f"shards not extracted with the study's caps: {other}")
        _refuse_dirty_lines(records)
        lost = [s for s in shards if not common.pending_path(root, s).exists()]
        if lost:
            raise RuntimeError(
                f"{len(lost)} shards have no pending games file: {lost}. If the final games files are "
                "incomplete, delete them (they are not committed yet) and repeat `run`")
        altered = [s for s in shards if not common.positions_path(root, s).is_file()
                   or common.sha256_file(common.positions_path(root, s)) != records[s].get("positions_sha256")]
        if altered:
            raise RuntimeError(f"positions files missing or unlike the manifest's digest: shards {altered}")
        final = _number_players({s: _read_pending(root, s, records[s]) for s in shards})
        missing = []
        for s in shards:
            path = common.games_path(root, s)
            if not path.exists():
                missing.append(s)
            elif not pq.read_table(path).equals(final[s]):
                raise RuntimeError(f"{path} exists with other content; games files are written once")
        temps: dict[Path, Path] = {}
        try:
            for s in missing:
                path = common.games_path(root, s)
                temps[path] = _write_temp(final[s], path)
            for path, tmp in temps.items():
                os.replace(tmp, path)
                _fsync_dir(path.parent)
        finally:
            for tmp in temps.values():
                tmp.unlink(missing_ok=True)
        return {"games_per_band": {str(b): sum(records[s]["games_per_band"][str(b)] for s in shards)
                                   for b in LOW_BAND_IDS},
                "files": len(final)}


# ---------------------------------------------------------------------------
# Check 1: same extraction as the main study


def _differences(what: str, got: pa.Table, want: pa.Table, columns: list[str]) -> list[str]:
    if got.num_rows != want.num_rows:
        return [f"{what}: {got.num_rows} rows, committed {want.num_rows}"]
    return [f"{what}: column {c} differs" for c in columns if not got[c].equals(want[c])]


def same_rows_check(root, shard_file=None, workers: int = main_study.WORKERS, *,
                    cap: int = main_study.CAP) -> dict:
    """Check 1a: this extractor on shard 44, band 800-999, against the main study's rows.

    Runs `extract_bands`, as `run` does, with the main study's band and cap. Without
    shard_file the shard is downloaded to scratch. Nothing is written outside scratch.
    """
    root = common.plain_path(root)
    plan = read_plan(root)
    with _workspace(root) as work:
        inp = _Input(CHECK_SHARD, plan, work, Path(shard_file) if shard_file else None).result()
        got = extract_bands(inp.src, CHECK_SHARD, {CHECK_BAND: cap}, work, workers)
        inp.check_unchanged()
    paths = main_study.output_paths(root, MONTH, CHECK_SHARD)
    games = pq.read_table(paths["games"])
    games = games.filter(pc.equal(games["band"], CHECK_BAND)).sort_by("game")
    positions = pq.read_table(paths["positions"])
    positions = positions.filter(pc.is_in(positions["game"], value_set=games["game"].combine_chunks()))
    positions = positions.sort_by([("game", "ascending"), ("ply", "ascending")])
    problems = [] if games.num_rows else ["games: no committed rows to compare with"]
    problems += _differences("games", got["pending"], games,
                             ["game", "band", "cls", "rating_diff", "result", "n_plies"])
    problems += _differences("positions", got["positions"], positions, common.POSITIONS_SCHEMA.names)
    return {"ok": not problems, "problems": problems, "shard": CHECK_SHARD,
            "games": got["pending"].num_rows, "positions": got["positions"].num_rows}


def eligible_counts_match(root) -> dict:
    """Check 1b: header counts of the eight main bands equal the main study's manifest.

    Covers every shard of the main manifest, band and class; a shard the extension has not
    extracted yet is a problem, so the check fails until all are there.
    """
    want = {int(r["shard"]): r for r in main_study.read_manifest(Path(root), MONTH)}
    have = _records(root)
    problems = [] if want else ["the main study's manifest has no shards"]
    checked = []

    def table(rec):
        return {(e["band"], e["cls"]): {k: e.get(k) for k in COUNT_FIELDS}
                for e in rec["filters_band_class"] if e["band"] in MAIN_BAND_IDS}

    for s, rec in want.items():
        if s not in have:
            problems.append(f"shard {s}: not checked, no extension manifest line")
            continue
        checked.append(s)
        w, h = table(rec), table(have[s])
        for b in MAIN_BAND_IDS:
            for c in CLASSES:
                a, e = w.get((b, c)), h.get((b, c))
                if a is None or e is None:
                    problems.append(f"shard {s} band {b} class {c}: counts missing")
                    continue
                problems += [f"shard {s} band {b} class {c}: {k} {e[k]}, main study {a[k]}"
                             for k in COUNT_FIELDS if a[k] is None or a[k] != e[k]]
    return {"ok": not problems, "shards_checked": checked, "problems": problems}


def check_same(root, shard_file=None, workers: int = main_study.WORKERS) -> dict:
    """Check 1 of the extension specification, both parts."""
    rows, counts = same_rows_check(root, shard_file, workers), eligible_counts_match(root)
    return {"ok": rows["ok"] and counts["ok"], "same_rows": rows, "eligible_counts": counts}


# ---------------------------------------------------------------------------


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.extract")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process the next shards")
    r.add_argument("--shards", type=int, default=1, help="number of shards to process")
    r.add_argument("--prefetch", type=int, default=MAX_PREFETCH,
                   help=f"shards downloaded ahead, 0..{MAX_PREFETCH}")
    r.add_argument("--keep-download", default=None,
                   help="existing local file of the next shard to use instead of downloading (kept)")
    r.add_argument("--allow-dirty", action="store_true",
                   help="run although the code differs from the recorded commit (recorded)")
    f = sub.add_parser("finalise", help="number the players and write the games files")
    c = sub.add_parser("check-same", help="check 1: same extraction as the main study")
    c.add_argument("--shard-file", default=None, help="local copy of shard 44 (downloaded if absent)")
    c.add_argument("--out", default=None, help="also write the result to this JSON file")
    for p in (r, f, c):
        p.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(args.root)
    old = signal.signal(signal.SIGTERM, _interrupt)  # so that a killed run cleans up
    try:
        if args.cmd == "run":
            for rec in run(args.shards, root=root, prefetch=args.prefetch,
                           keep_download=args.keep_download, allow_dirty=args.allow_dirty):
                print(json.dumps(rec))
        elif args.cmd == "finalise":
            print(json.dumps(finalise(root)))
        else:
            if args.out and Path(args.out).resolve().is_relative_to(common.ext_dir(root).resolve()):
                raise ValueError("check-same does not write under extension/low-ratings/")
            res = check_same(root, args.shard_file)
            text = json.dumps(res, indent=2)
            if args.out:
                Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(text)
            return 0 if res["ok"] else 1
    except (ValueError, OSError, RuntimeError, duckdb.Error) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted; finished shards are kept")
        return 130
    finally:
        signal.signal(signal.SIGTERM, old)
    return 0


if __name__ == "__main__":
    sys.exit(main())

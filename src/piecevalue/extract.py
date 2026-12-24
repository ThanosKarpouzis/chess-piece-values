"""Shard extraction: download, filter, select, replay and write one chunk.

Implements docs/spec.md sections 2, 4, 5.5 and 9 (chunk procedure). One shard of the
Hugging Face dataset `Lichess/standard-chess-games` is one chunk: it is downloaded
over https at a pinned revision and checked against the SHA-256 recorded in the
month's plan file, filtered with DuckDB (header columns first, movetext only for the
games examined), replayed in worker processes, and written as a games and a positions
parquet file, then a counts file, then one manifest line.

All input is untrusted: header strings and movetext come from a public dump. SQL
values are always bound as parameters, nothing is evaluated, every write path is
built from a validated month string and an integer shard index, and input size,
memory, scratch disk and run time are bounded.

Usage:
    uv run python -m piecevalue.extract run --month 2025-09 --shards 1 \
        [--scratch DIR] [--keep-download PATH] [--allow-dirty]

Worker processes use the `forkserver` start method, so a script that calls
`run_chunk` or `run` with workers > 1 must do so under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import logging
import math
import multiprocessing as mp
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from piecevalue import counts as counts_mod
from piecevalue import features
from piecevalue.dbconfig import DUCKDB_CONFIG

log = logging.getLogger("piecevalue.extract")

REVISION = "de4e636eddf568a9394cc01fb0b9e1da04a6babf"
DATASET = "Lichess/standard-chess-games"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve"
TREE_URL = f"https://huggingface.co/api/datasets/{DATASET}/tree"
N_SHARDS = {"2025-09": 62, "2024-09": 372}
# Whether a month's games and positions rows are committed. When False (or the month is not
# listed) the row files go under data/local/, which is git-ignored; counts go to data/counts/.
ROWS_COMMITTED = {"2025-09": True, "2024-09": True}
CAP = 15_625
QUOTA = 250_000
N_BANDS = 8
N_CLASSES = 2
WORKERS = 4
GAME_INDEX_STRIDE = 10_000_000
SITE_PREFIX = "https://lichess.org/"
MAX_DOWNLOAD_BYTES = 3 * 1024**3  # a shard is about 1 GB; peak scratch must stay under 5 GB
DOWNLOAD_DEADLINE_S = 15 * 60  # whole download, all attempts
MAX_TREE_BYTES = 16 * 1024**2  # one page of the dataset tree listing
MAX_TREE_PAGES = 100
MAX_MOVETEXT_CHARS = 100_000  # far above any real game; longer movetext counts as a replay failure
MAX_PLIES = 32_767  # int16 columns
POOL_TIMEOUT_S = 1800  # one batch of replays; a dead or stuck worker fails the chunk
OTHER_EXC_ABORT_MIN = 3  # abort if unexpected replay errors in a band exceed
OTHER_EXC_ABORT_SHARE = 0.001  # max(OTHER_EXC_ABORT_MIN, share x examined games)
ALLOWED_HOST = "huggingface.co"
ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")
REQUIRED_COLUMNS = (
    "Site", "White", "Black", "Result", "WhiteTitle", "BlackTitle", "WhiteElo", "BlackElo",
    "WhiteRatingDiff", "UTCDate", "UTCTime", "Termination", "TimeControl", "movetext",
)

MONTH_RE = re.compile(r"([0-9]{4})-([0-9]{2})")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
SEEDS_NOTE = (
    "shard permutation: numpy.random.default_rng(int(month without dash)).permutation(n_shards); "
    "position draws: numpy.random.default_rng(game_hash(game id)); selection order: game_hash ascending"
)


def _f(name, typ, nullable=False):
    return pa.field(name, typ, nullable=nullable)


GAMES_SCHEMA = pa.schema(
    [
        _f("game", pa.int64()),
        _f("band", pa.int8()),
        _f("cls", pa.int8()),
        _f("rating_diff", pa.int32()),
        _f("result", pa.float32()),
        _f("n_plies", pa.int16()),
        _f("white_player", pa.int64(), True),
        _f("black_player", pa.int64(), True),
    ]
)
POSITIONS_SCHEMA = pa.schema(
    [
        _f("game", pa.int64()),
        _f("ply", pa.int16()),
        _f("plies_to_end", pa.int16()),
        _f("dP", pa.int8()),
        _f("dN", pa.int8()),
        _f("dB", pa.int8()),
        _f("dR", pa.int8()),
        _f("dQ", pa.int8()),
        _f("BP", pa.int8()),
        _f("phase", pa.int8()),
        _f("stm", pa.int8()),
        _f("clock", pa.float32(), True),
        _f("promoted", pa.bool_()),
        _f("anchor", pa.bool_()),
    ]
)
_POS_KEYS = [f.name for f in POSITIONS_SCHEMA][1:]
_RESULT_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}

# ---------------------------------------------------------------------------
# SQL. Only constants of the study appear as literals; the file path and every
# data-dependent value are bound parameters.

_HEADER_SQL = r"""
CREATE OR REPLACE TEMP TABLE hdr AS
WITH src AS (
    SELECT
        file_row_number AS row,
        Site, White, Black, Result, Termination, WhiteTitle, BlackTitle,
        WhiteElo, BlackElo, WhiteRatingDiff, TimeControl, UTCDate, UTCTime
    FROM read_parquet($path, file_row_number = true)
), parsed AS (
    SELECT *,
        CASE WHEN regexp_full_match(TimeControl, '[0-9]{1,6}\+[0-9]{1,6}')
             THEN CAST(split_part(TimeControl, '+', 1) AS BIGINT)
                  + 40 * CAST(split_part(TimeControl, '+', 2) AS BIGINT)
        END AS d,
        CASE WHEN WhiteElo >= 800 THEN least((CAST(WhiteElo AS BIGINT) - 800) // 200, 7) END AS wb,
        CASE WHEN BlackElo >= 800 THEN least((CAST(BlackElo AS BIGINT) - 800) // 200, 7) END AS bb
    FROM src
)
SELECT
    row, Site, White, Black, Result, Termination, WhiteElo, BlackElo, UTCDate, UTCTime,
    WhiteRatingDiff IS NOT NULL AS ok_rated,
    coalesce(Result IN ('1-0', '0-1', '1/2-1/2'), false) AS ok_result,
    CASE WHEN d BETWEEN 179 AND 478 THEN 0 WHEN d BETWEEN 479 AND 1498 THEN 1 END AS cls,
    CASE WHEN wb = bb THEN wb END AS band,
    -- A missing Termination is not 'Normal', so it is removed by the termination filter.
    coalesce(Termination = 'Normal', false) AS ok_term,
    coalesce(Termination = 'Time forfeit', false) AS is_forfeit,
    coalesce(WhiteTitle = 'BOT', false) OR coalesce(BlackTitle = 'BOT', false) AS is_bot,
    coalesce(regexp_full_match(Site, 'https://lichess\.org/[A-Za-z0-9]{8}'), false) AS ok_site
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
    min(UTCDate + UTCTime) AS utc_first,
    max(UTCDate + UTCTime) AS utc_last
FROM hdr
"""

_PASS4 = "ok_rated AND ok_result AND cls IS NOT NULL AND band IS NOT NULL"

_BAND_CLASS_COUNTS_SQL = f"""
SELECT
    band, cls,
    count(*) AS passed,
    count(*) FILTER (WHERE NOT ok_term) AS termination,
    count(*) FILTER (WHERE is_forfeit) AS time_forfeit,
    count(*) FILTER (WHERE ok_term AND is_bot) AS bot,
    count(*) FILTER (WHERE ok_term AND NOT is_bot AND NOT ok_site) AS invalid_site,
    count(*) FILTER (WHERE ok_term AND NOT is_bot AND ok_site) AS eligible,
    count(*) FILTER (WHERE is_forfeit AND is_bot) AS s5_bot,
    count(*) FILTER (WHERE is_forfeit AND NOT is_bot AND NOT ok_site) AS s5_invalid_site,
    count(*) FILTER (WHERE is_forfeit AND NOT is_bot AND ok_site) AS s5_eligible
FROM hdr
WHERE {_PASS4}
GROUP BY band, cls
"""

# Rows of the main sample (Termination 'Normal') or of the S5 sample (time forfeits).
_CANDIDATES_SQL = f"""
SELECT
    row, band, cls, Site,
    CAST(WhiteElo AS BIGINT) - CAST(BlackElo AS BIGINT) AS rating_diff,
    Result,
    CASE WHEN band = $top THEN White END AS white_name,
    CASE WHEN band = $top THEN Black END AS black_name,
    CAST(WhiteElo AS BIGINT) + CAST(BlackElo AS BIGINT) AS rating_sum
FROM hdr
WHERE {_PASS4} AND NOT is_bot AND ok_site AND ok_term = $main AND is_forfeit = $s5
"""

# Movetext longer than $maxlen is not fetched; the game counts as a replay failure.
_MOVETEXT_SQL = """
SELECT
    file_row_number AS row,
    coalesce(contains(movetext, '[%clk'), false) AS has_clk,
    coalesce(length(movetext) > $maxlen, false) AS too_long,
    CASE WHEN length(movetext) <= $maxlen THEN movetext END AS movetext
FROM read_parquet($path, file_row_number = true)
WHERE file_row_number IN (SELECT r FROM want_rows)
"""


# ---------------------------------------------------------------------------
# Validation and paths


def validate_month(month: str) -> str:
    if not isinstance(month, str):
        raise ValueError("month must be a string YYYY-MM")
    m = MONTH_RE.fullmatch(month)
    if not m or not (2013 <= int(m.group(1)) <= 2100 and 1 <= int(m.group(2)) <= 12):
        raise ValueError(f"invalid month {month!r}; expected YYYY-MM")
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"


def validate_shard(shard, n_shards: int) -> int:
    if isinstance(shard, bool) or not isinstance(shard, (int, np.integer)):
        raise ValueError(f"shard must be an integer, got {shard!r}")
    s = int(shard)
    if not 0 <= s < n_shards:
        raise ValueError(f"shard {s} out of range 0..{n_shards - 1}")
    return s


def n_shards_of(month: str) -> int:
    month = validate_month(month)
    if month not in N_SHARDS:
        raise ValueError(f"unknown shard total for {month}; known months: {sorted(N_SHARDS)}")
    return N_SHARDS[month]


def month_seed(month: str) -> int:
    return int(validate_month(month).replace("-", ""))


def permutation(month: str, n_shards: int) -> list[int]:
    return [int(x) for x in np.random.default_rng(month_seed(month)).permutation(n_shards)]


def shard_file_name(shard: int, n_shards: int) -> str:
    return f"train-{shard:05d}-of-{n_shards:05d}.parquet"


def shard_url(month: str, shard: int, n_shards: int) -> str:
    month = validate_month(month)
    shard = validate_shard(shard, n_shards)
    year, mon = month.split("-")
    return f"{BASE_URL}/{REVISION}/data/year={year}/month={mon}/{shard_file_name(shard, n_shards)}"


def tree_url(month: str) -> str:
    year, mon = validate_month(month).split("-")
    return f"{TREE_URL}/{REVISION}/data/year={year}/month={mon}"


def output_paths(root: Path, month: str, shard: int) -> dict[str, Path]:
    month = validate_month(month)
    name = f"shard-{int(shard):05d}.parquet"
    rows = root / "data" if ROWS_COMMITTED.get(month, False) else root / "data" / "local"
    return {
        "games": rows / "games" / month / name,
        "positions": rows / "positions" / month / name,
        "s5_games": rows / "games" / month / f"s5-{name}",
        "s5_positions": rows / "positions" / month / f"s5-{name}",
        "counts": root / "data" / "counts" / month / name,
    }


def manifest_path(root: Path, month: str) -> Path:
    return root / "manifests" / f"{validate_month(month)}.jsonl"


def plan_path(root: Path, month: str) -> Path:
    return root / "manifests" / f"{validate_month(month)}-plan.json"


# ---------------------------------------------------------------------------
# Provenance


def code_commit() -> dict:
    """HEAD commit and whether the code that runs differs from it.

    dirty counts modified tracked files and untracked files under src/ and scripts/, and
    changes to pyproject.toml and uv.lock. None means git could not tell.
    """
    repo = Path(__file__).resolve().parents[2]
    out = {"commit": "unknown", "dirty": None}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=30
        )
        if head.returncode == 0:
            out["commit"] = head.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "src", "scripts", "pyproject.toml", "uv.lock"],
            cwd=repo, capture_output=True, text=True, timeout=30,
        )
        if st.returncode == 0:
            out["dirty"] = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def library_versions() -> dict:
    return {
        "python": platform.python_version(),
        "chess": chess.__version__,
        "duckdb": duckdb.__version__,
        "pyarrow": pa.__version__,
        "numpy": np.__version__,
    }


# ---------------------------------------------------------------------------
# Network: https to Hugging Face hosts only


def host_allowed(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme.lower() == "https" and (
        host == ALLOWED_HOST or host.endswith(ALLOWED_HOST_SUFFIXES)
    )


class _AllowedHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not host_allowed(newurl):
            raise urllib.error.HTTPError(newurl, code, "redirect to a host not allowed", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url: str, timeout: float):
    """Open url over verified https; redirects and the final URL must be allowed hosts."""
    if not host_allowed(url):
        raise ValueError(f"URL not allowed (https to Hugging Face hosts only): {url}")
    ctx = ssl.create_default_context()  # verifies certificates and host names
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx), _AllowedHostRedirect()
    )
    req = urllib.request.Request(url, headers={"User-Agent": "piecevalue-extract"})
    resp = opener.open(req, timeout=timeout)
    if not host_allowed(resp.geturl()):
        resp.close()
        raise RuntimeError("final URL is not an allowed https host")
    return resp


class DownloadDeadline(RuntimeError):
    pass


_RETRYABLE = (urllib.error.URLError, OSError, RuntimeError, TimeoutError, http.client.HTTPException)


def download(url: str, dest: Path, *, expected_size: int | None = None,
             expected_sha256: str | None = None, retries: int = 3,
             max_bytes: int = MAX_DOWNLOAD_BYTES, deadline_s: float = DOWNLOAD_DEADLINE_S) -> tuple[int, str]:
    """Stream url to dest; returns (size, sha256 hex).

    Checks Content-Length, the final size, the expected size and SHA-256 if given, and the
    parquet magic. Retries; the whole download, all attempts, must finish within deadline_s.
    """
    if not host_allowed(url):
        raise ValueError(f"URL not allowed (https to Hugging Face hosts only): {url}")
    deadline = time.monotonic() + deadline_s
    tmp = dest.with_name(dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DownloadDeadline(f"download deadline of {deadline_s:.0f} s exceeded")
            digest = hashlib.sha256()
            with _open_url(url, timeout=min(120.0, remaining)) as resp:
                cl = resp.headers.get("Content-Length")
                if cl is None or not cl.isdigit():
                    raise RuntimeError(f"missing or invalid Content-Length: {cl!r}")
                expected = int(cl)
                if not 0 < expected <= max_bytes:
                    raise RuntimeError(f"Content-Length {expected} outside 1..{max_bytes}")
                if expected_size is not None and expected != expected_size:
                    raise RuntimeError(f"Content-Length {expected} != expected size {expected_size}")
                got = 0
                with open(tmp, "wb") as f:
                    while True:
                        if time.monotonic() > deadline:
                            raise DownloadDeadline(f"download deadline of {deadline_s:.0f} s exceeded")
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        got += len(buf)
                        if got > expected:
                            raise RuntimeError("received more bytes than Content-Length")
                        digest.update(buf)
                        f.write(buf)
            size = tmp.stat().st_size
            if size != expected:
                raise RuntimeError(f"size {size} != Content-Length {expected}")
            sha = digest.hexdigest()
            if expected_sha256 is not None and sha != expected_sha256:
                raise RuntimeError(f"SHA-256 {sha} != expected {expected_sha256}")
            _check_parquet_magic(tmp)
            os.replace(tmp, dest)
            return size, sha
        except DownloadDeadline:
            if tmp.exists():
                tmp.unlink()
            raise
        except _RETRYABLE as exc:
            last_exc = exc
            log.warning("download attempt %d/%d failed: %s", attempt, retries, exc)
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(min(5 * attempt, max(0.0, deadline - time.monotonic())))
    raise RuntimeError(f"download failed after {retries} attempts: {last_exc}")


def _read_limited(resp, limit: int) -> bytes:
    data = resp.read(limit + 1)
    if len(data) > limit:
        raise RuntimeError(f"response larger than {limit} bytes")
    return data


def fetch_shard_digests(month: str, n_shards: int) -> dict:
    """Expected LFS SHA-256 and size of every shard of the month at the pinned revision.

    Reads the dataset tree listing (paginated through Link rel="next") and requires exactly
    n_shards entries, one per shard file. Returns {"sha256": {shard: hex}, "bytes": {shard: n}}
    with shard keys as strings.
    """
    month = validate_month(month)
    year, mon = month.split("-")
    name_re = re.compile(
        rf"data/year={year}/month={mon}/train-([0-9]{{5}})-of-([0-9]{{5}})\.parquet"
    )
    url: str | None = tree_url(month)
    entries = []
    pages = 0
    while url is not None:
        pages += 1
        if pages > MAX_TREE_PAGES:
            raise RuntimeError("tree listing has too many pages")
        last_exc = None
        for attempt in range(1, 4):
            try:
                with _open_url(url, timeout=60) as resp:
                    body = _read_limited(resp, MAX_TREE_BYTES)
                    link = resp.headers.get("Link") or ""
                break
            except _RETRYABLE as exc:
                last_exc = exc
                log.warning("tree listing attempt %d/3 failed: %s", attempt, exc)
                time.sleep(2 * attempt)
        else:
            raise RuntimeError(f"tree listing failed: {last_exc}")
        page = json.loads(body)
        if not isinstance(page, list):
            raise RuntimeError("tree listing is not a JSON list")
        entries.extend(page)
        m = LINK_NEXT_RE.search(link)
        url = m.group(1) if m else None
        if url is not None and not host_allowed(url):
            raise RuntimeError("tree listing next page is not an allowed https host")
    if len(entries) != n_shards:
        raise RuntimeError(f"tree listing has {len(entries)} entries, expected {n_shards}")
    sha, size = {}, {}
    for e in entries:
        if not isinstance(e, dict):
            raise RuntimeError("tree entry is not an object")
        m = name_re.fullmatch(str(e.get("path", "")))
        lfs = e.get("lfs")
        if not m or int(m.group(2)) != n_shards or not isinstance(lfs, dict):
            raise RuntimeError(f"unexpected tree entry: {str(e.get('path'))[:200]!r}")
        s = int(m.group(1))
        oid, n = lfs.get("oid"), lfs.get("size")
        if not isinstance(oid, str) or not SHA256_RE.fullmatch(oid):
            raise RuntimeError(f"shard {s}: invalid lfs.oid")
        if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= MAX_DOWNLOAD_BYTES:
            raise RuntimeError(f"shard {s}: invalid lfs.size")
        if str(s) in sha or not 0 <= s < n_shards:
            raise RuntimeError(f"shard {s}: duplicate or out of range")
        sha[str(s)], size[str(s)] = oid, n
    return {"sha256": sha, "bytes": size}


def _check_parquet_magic(path: Path) -> None:
    size = path.stat().st_size
    if size < 12:
        raise RuntimeError(f"{path} is too small to be parquet")
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(-4, os.SEEK_END)
        tail = f.read(4)
    if head != b"PAR1" or tail != b"PAR1":
        raise RuntimeError(f"{path} is not a parquet file")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(1 << 20):
            h.update(buf)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Plan and manifest


def read_manifest(root: Path, month: str) -> list[dict]:
    """Manifest records. A torn last line (no trailing newline, not valid JSON) is ignored."""
    path = manifest_path(root, month)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    torn = lines.pop()  # "" when the file ends with a newline
    out = []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path}:{i}: corrupt manifest line: {exc}") from None
    if torn.strip():
        try:
            out.append(json.loads(torn))
        except json.JSONDecodeError:
            log.warning("%s: ignoring a torn last line without a newline (%d bytes)", path, len(torn))
    return out


def _repair_manifest_tail(path: Path) -> None:
    """Before appending: end a complete last line with a newline, or cut a torn one."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    tail = data[cut:]
    try:
        json.loads(tail)
        with open(path, "ab") as f:
            f.write(b"\n")
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.warning("%s: removing a torn last line (%d bytes)", path, len(tail))
        with open(path, "r+b") as f:
            f.truncate(cut)


def ensure_plan(root: Path, month: str, n_shards: int, cap: int, quota: int) -> dict:
    """Write the month's plan file if missing; otherwise check it matches and return it.

    A new plan fetches every shard's expected SHA-256 and size (fetch_shard_digests).
    """
    path = plan_path(root, month)
    perm = permutation(month, n_shards)
    want = {"month": month, "revision": REVISION, "n_shards": n_shards,
            "seed": month_seed(month), "permutation": perm, "cap": cap, "quota": quota}
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k, v in want.items() if plan.get(k) != v]
        if diff:
            raise RuntimeError(f"{path} does not match this run on {diff}; refusing to mix settings")
        sha = plan.get("shard_sha256")
        if not isinstance(sha, dict) or len(sha) != n_shards:
            raise RuntimeError(f"{path} has no shard digests for all {n_shards} shards")
        return plan
    digests = fetch_shard_digests(month, n_shards)
    plan = dict(want)
    plan.update({
        "s5_shards": perm[:2],
        "shard_sha256": digests["sha256"],
        "shard_bytes": digests["bytes"],
        "code_commit": code_commit(),
        "seeds_note": SEEDS_NOTE,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    log.info("wrote plan %s", path)
    return plan


def append_manifest(root: Path, month: str, record: dict) -> None:
    path = manifest_path(root, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_manifest_tail(path)
    line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Replay worker


def _examine(item: tuple) -> tuple:
    """Clock check, replay and position rows for one game.

    item is (movetext or None, hash, has_clk, too_long). Returns ("clock",), ("too_long",),
    ("replay",), ("other", message) or ("ok", n_plies, rows).
    """
    movetext, h, has_clk, too_long = item
    if not has_clk:
        return ("clock",)
    if too_long:
        return ("too_long",)
    if not isinstance(movetext, str):
        return ("clock",)
    try:
        r = features.replay(movetext)
        if r.n_plies > MAX_PLIES:
            return ("replay",)
        rows = [features.position_row(r, t, a) for t, a in features.select_positions(r, h)]
    except ValueError:
        return ("replay",)
    except Exception as exc:  # untrusted input must not crash the chunk; tallied and capped
        return ("other", f"{type(exc).__name__}: {exc}"[:200].encode("ascii", "replace").decode())
    return ("ok", r.n_plies, rows)


class _Examiner:
    """Maps _examine over items in order, in a process pool or in-process (workers=1).

    A worker that dies raises BrokenProcessPool, and a batch that takes longer than
    POOL_TIMEOUT_S raises TimeoutError; either fails the chunk.
    """

    def __init__(self, workers: int):
        self.workers = workers
        self.ex = None

    def __enter__(self):
        if self.workers > 1:
            self.ex = ProcessPoolExecutor(max_workers=self.workers,
                                          mp_context=mp.get_context("forkserver"))
        return self

    def __exit__(self, exc_type, *exc):
        if self.ex is None:
            return
        if exc_type is not None:
            for p in list(getattr(self.ex, "_processes", {}).values()):
                p.terminate()
        self.ex.shutdown(wait=exc_type is None, cancel_futures=True)

    def map(self, items: list) -> list:
        if not items:
            return []
        if self.ex is None:
            return [_examine(it) for it in items]
        chunk = max(1, min(256, math.ceil(len(items) / (self.workers * 8))))
        return list(self.ex.map(_examine, items, chunksize=chunk, timeout=POOL_TIMEOUT_S))


# ---------------------------------------------------------------------------
# Selection


def _fetch_movetext(con, path: str, rows: list[int]) -> dict[int, tuple]:
    con.register("want_rows", pa.table({"r": pa.array(rows, pa.int64())}))
    try:
        res = con.execute(_MOVETEXT_SQL, {"path": path, "maxlen": MAX_MOVETEXT_CHARS}).fetchall()
    finally:
        con.unregister("want_rows")
    return {int(r): (m, bool(c), bool(t)) for r, c, t, m in res}


def _select(con, path: str, cands: dict[int, list[tuple]], caps: dict[int, int],
            examiner: _Examiner, sel_counts: dict) -> dict[int, list[tuple]]:
    """Examine each band's candidates in hash order until its cap passes clock and replay.

    cands[band] is sorted by (hash, row); each item is (hash, row, cls, rating_diff, result,
    white_name, black_name, rating_sum). Examination runs in batches across all bands; results within a
    band are consumed in hash order and the batch remainder past the cap is discarded, so the
    outcome equals a strictly sequential pass. sel_counts[(band, cls)] gets examined, clock,
    replay (with subcounts) and selected. Returns band -> list of (item, n_plies, rows).
    """
    pos = {b: 0 for b in cands}
    out: dict[int, list[tuple]] = {b: [] for b in cands}
    other = {b: 0 for b in cands}
    while True:
        batches = {}
        for b, items in cands.items():
            need = caps.get(b, 0) - len(out[b])
            if need <= 0 or pos[b] >= len(items):
                continue
            size = need + math.ceil(need * 0.02) + 16
            batches[b] = items[pos[b]: pos[b] + size]
        if not batches:
            break
        rows = [it[1] for bl in batches.values() for it in bl]
        mt = _fetch_movetext(con, path, rows)
        flat = []
        for bl in batches.values():
            for it in bl:
                movetext, has_clk, too_long = mt.get(it[1], (None, False, False))
                flat.append((movetext, it[0], has_clk, too_long))
        results = examiner.map(flat)
        k = 0
        for b, bl in batches.items():
            res_b = results[k: k + len(bl)]
            k += len(bl)
            for j, (it, res) in enumerate(zip(bl, res_b)):
                c = sel_counts[(b, it[2])]
                c["examined"] += 1
                kind = res[0]
                if kind == "clock":
                    c["clock"] += 1
                elif kind in ("replay", "too_long", "other"):
                    c["replay"] += 1
                    if kind == "too_long":
                        c["replay_too_long"] += 1
                    elif kind == "other":
                        c["replay_unexpected_error"] += 1
                        other[b] += 1
                        log.warning("band %d row %d: unexpected replay error %s", b, it[1], res[1])
                else:
                    c["selected"] += 1
                    c["rating_sum"] += it[7]
                    c["rating_n"] += 1
                    out[b].append((it, res[1], res[2]))
                    if len(out[b]) >= caps[b]:
                        pos[b] += j + 1
                        break
            else:
                pos[b] += len(bl)
            examined_b = sum(sel_counts[(b, cl)]["examined"] for cl in range(N_CLASSES))
            if other[b] > max(OTHER_EXC_ABORT_MIN, OTHER_EXC_ABORT_SHARE * examined_b):
                raise RuntimeError(
                    f"band {b}: {other[b]} unexpected replay errors in {examined_b} games; "
                    "aborting the chunk (likely a bug, not bad input)"
                )
    return out


def _player_index(name) -> int | None:
    if not isinstance(name, str) or not name:
        return None
    return int.from_bytes(hashlib.sha256(name.lower().encode("utf-8")).digest()[:8], "big", signed=True)


def _build_tables(shard: int, selected: dict[int, list[tuple]]) -> tuple[pa.Table, pa.Table, dict, dict]:
    """Games and positions tables, rows sorted by game index (positions by game, then ply).

    Selection is hash-ordered; only the file order is by game index.
    """
    g = {f.name: [] for f in GAMES_SCHEMA}
    p = {f.name: [] for f in POSITIONS_SCHEMA}
    games_per_band = {str(b): len(selected[b]) for b in sorted(selected)}
    positions_per_band = {str(b): sum(len(x[2]) for x in selected[b]) for b in sorted(selected)}
    flat = sorted(((b, x) for b in selected for x in selected[b]), key=lambda bx: bx[1][0][1])
    for b, ((h, row, cls, rd, result, wname, bname, _rsum), n_plies, rows) in flat:
        game = shard * GAME_INDEX_STRIDE + row
        g["game"].append(game)
        g["band"].append(b)
        g["cls"].append(cls)
        g["rating_diff"].append(rd)
        g["result"].append(_RESULT_SCORE[result])
        g["n_plies"].append(n_plies)
        g["white_player"].append(_player_index(wname) if b == N_BANDS - 1 else None)
        g["black_player"].append(_player_index(bname) if b == N_BANDS - 1 else None)
        for r in sorted(rows, key=lambda r: r["ply"]):
            p["game"].append(game)
            for key in _POS_KEYS:
                p[key].append(r[key])
    games = pa.table({k: pa.array(v, GAMES_SCHEMA.field(k).type) for k, v in g.items()},
                     schema=GAMES_SCHEMA)
    positions = pa.table({k: pa.array(v, POSITIONS_SCHEMA.field(k).type) for k, v in p.items()},
                         schema=POSITIONS_SCHEMA)
    games.validate(full=True)
    positions.validate(full=True)
    return games, positions, games_per_band, positions_per_band


def _write_parquet(table: pa.Table, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path.stat().st_size


def _load_candidates(con, main: bool) -> dict[int, list[tuple]]:
    rows = con.execute(
        _CANDIDATES_SQL, {"top": N_BANDS - 1, "main": main, "s5": not main}
    ).fetchall()
    cands: dict[int, list[tuple]] = {b: [] for b in range(N_BANDS)}
    plen = len(SITE_PREFIX)
    for row, band, cls, site, rd, result, wname, bname, rsum in rows:
        h = features.game_hash(site[plen:])
        cands[int(band)].append((h, int(row), int(cls), int(rd), result, wname, bname, int(rsum)))
    for b in cands:
        cands[b].sort(key=lambda it: (it[0], it[1]))
    return cands


def _empty_sel_counts() -> dict:
    return {(b, c): {"examined": 0, "clock": 0, "replay": 0, "replay_too_long": 0,
                     "replay_unexpected_error": 0, "selected": 0,
                     # sum of WhiteElo + BlackElo over selected games, and their number
                     # (players / 2): the band's mean rating (spec sections 3 and 6.2)
                     "rating_sum": 0, "rating_n": 0}
            for b in range(N_BANDS) for c in range(N_CLASSES)}


def _iso(ts) -> str | None:
    return None if ts is None else ts.isoformat()


def _check_input(con, path: str) -> int:
    """Required columns present and row count within the game-index stride; returns rows."""
    names = {r[0] for r in con.execute("SELECT name FROM parquet_schema($path)", {"path": path}).fetchall()}
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    if missing:
        raise RuntimeError(f"input lacks columns {missing}")
    n = con.execute("SELECT sum(num_rows) FROM parquet_file_metadata($path)", {"path": path}).fetchone()[0]
    n = int(n or 0)
    if n > GAME_INDEX_STRIDE:
        raise RuntimeError(f"input has {n} rows, more than the game-index stride {GAME_INDEX_STRIDE}")
    return n


# ---------------------------------------------------------------------------
# Chunk


def remaining_quota(root: Path, month: str, quota: int) -> dict[int, int]:
    taken = {b: 0 for b in range(N_BANDS)}
    for rec in read_manifest(root, month):
        for b, n in rec.get("games_per_band", {}).items():
            taken[int(b)] += int(n)
    return {b: max(0, quota - taken[b]) for b in range(N_BANDS)}


def run_chunk(month: str, shard: int, *, root: Path | str = ".", scratch: Path | str | None = None,
              keep_download: Path | str | None = None, cap: int = CAP, quota: int = QUOTA,
              workers: int = WORKERS, n_shards: int | None = None,
              allow_dirty: bool = False) -> dict | None:
    """Process one shard. Returns the manifest record, or None if nothing was done.

    Nothing is done if the shard already has a manifest line, or if every band is at quota
    and the shard is not one of the month's two S5 shards. With the study's cap and quota
    (a real run), a dirty working tree is refused unless allow_dirty is set.

    With workers > 1 the caller's script must run under `if __name__ == "__main__":`
    (forkserver start method).
    """
    month = validate_month(month)
    n_shards = n_shards_of(month) if n_shards is None else int(n_shards)
    shard = validate_shard(shard, n_shards)
    if not (isinstance(cap, int) and cap > 0 and isinstance(quota, int) and quota > 0):
        raise ValueError("cap and quota must be positive integers")
    root = Path(root)
    plan = ensure_plan(root, month, n_shards, cap, quota)
    if any(int(rec.get("shard", -1)) == shard for rec in read_manifest(root, month)):
        log.info("%s shard %d already has a manifest line; skipped", month, shard)
        return None
    is_s5 = shard in plan["permutation"][:2]
    if not is_s5 and all(v == 0 for v in remaining_quota(root, month, quota).values()):
        log.info("%s: every band is at quota; shard %d not processed", month, shard)
        return None

    real_run = cap == CAP and quota == QUOTA
    commit = code_commit()
    if real_run and commit["dirty"] is not False and not allow_dirty:
        raise RuntimeError(
            f"working tree is dirty or unknown ({commit}); commit the code first or pass --allow-dirty"
        )
    expected_sha = plan["shard_sha256"].get(str(shard))
    expected_bytes = plan.get("shard_bytes", {}).get(str(shard))
    if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
        raise RuntimeError(f"plan has no valid SHA-256 for shard {shard}")

    timings = {"download": 0.0, "filter": 0.0, "replay": 0.0, "write": 0.0}
    sizes: dict[str, int | None] = {}
    rows_written: dict[str, int | None] = {}
    notes: list[str] = []
    base = Path(scratch) if scratch is not None else Path(tempfile.gettempdir()) / "piecevalue"
    base.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="chunk-", dir=base))
    try:
        t0 = time.monotonic()
        if keep_download is not None:
            src = Path(keep_download)
            if not src.is_file():
                raise FileNotFoundError(f"--keep-download file not found: {src}")
            if src.name != shard_file_name(shard, n_shards):
                raise ValueError(
                    f"--keep-download file name {src.name!r} does not match the expected shard file "
                    f"{shard_file_name(shard, n_shards)!r}"
                )
            _check_parquet_magic(src)
            if expected_bytes is not None and src.stat().st_size != expected_bytes:
                raise RuntimeError(f"{src}: size {src.stat().st_size} != expected {expected_bytes}")
            sha = _sha256_file(src)
            if sha != expected_sha:
                raise RuntimeError(f"{src}: SHA-256 {sha} != expected {expected_sha}")
            notes.append("input from --keep-download; not downloaded, not deleted")
        else:
            src = workdir / shard_file_name(shard, n_shards)
            url = shard_url(month, shard, n_shards)
            log.info("downloading %s", url)
            _, sha = download(url, src, expected_size=expected_bytes, expected_sha256=expected_sha)
        sizes["input"] = src.stat().st_size
        timings["download"] = time.monotonic() - t0
        return _process(month, shard, src, sha, root, workdir, plan, cap, quota, workers,
                        timings, sizes, rows_written, notes, commit, allow_dirty, real_run)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _process(month, shard, src, sha, root, workdir, plan, cap, quota, workers, timings, sizes,
             rows_written, notes, commit, allow_dirty, real_run) -> dict:
    path = str(src)
    paths = output_paths(root, month, shard)
    remaining = remaining_quota(root, month, quota)
    caps = {b: min(cap, remaining[b]) for b in range(N_BANDS)}
    is_s5 = shard in plan["permutation"][:2]

    tmpdir = workdir / "duckdb-tmp"
    tmpdir.mkdir()
    con = duckdb.connect(config={**DUCKDB_CONFIG, "temp_directory": str(tmpdir)})
    try:
        t0 = time.monotonic()
        n_rows = _check_input(con, path)
        con.execute(_HEADER_SQL, {"path": path})
        cur = con.execute(_SHARD_COUNTS_SQL)
        sc = dict(zip([d[0] for d in cur.description], cur.fetchone()))
        utc_first, utc_last = _iso(sc.pop("utc_first")), _iso(sc.pop("utc_last"))
        shard_counts = {k: int(v) for k, v in sc.items()}
        if shard_counts["total"] != n_rows:
            raise RuntimeError(f"row count {shard_counts['total']} != parquet metadata {n_rows}")

        cur = con.execute(_BAND_CLASS_COUNTS_SQL)
        bc_cols = [d[0] for d in cur.description]
        bc = {(int(r[0]), int(r[1])): dict(zip(bc_cols[2:], (int(x) for x in r[2:])))
              for r in cur.fetchall()}
        main_c = _load_candidates(con, main=True)
        s5_c = _load_candidates(con, main=False) if is_s5 else None
        timings["filter"] = time.monotonic() - t0

        t0 = time.monotonic()
        sel_main, sel_s5 = _empty_sel_counts(), _empty_sel_counts()
        with _Examiner(workers) as ex:
            selected = _select(con, path, main_c, caps, ex, sel_main)
            selected_s5 = (_select(con, path, s5_c, {b: cap for b in range(N_BANDS)}, ex, sel_s5)
                           if is_s5 else None)
        timings["replay"] = time.monotonic() - t0
    finally:
        con.close()

    t0 = time.monotonic()
    games, positions, games_pb, pos_pb = _build_tables(shard, selected)
    sizes["games"] = _write_parquet(games, paths["games"])
    sizes["positions"] = _write_parquet(positions, paths["positions"])
    rows_written["games"], rows_written["positions"] = games.num_rows, positions.num_rows
    s5_games_pb = s5_pos_pb = None
    if is_s5:
        g5, p5, s5_games_pb, s5_pos_pb = _build_tables(shard, selected_s5)
        sizes["s5_games"] = _write_parquet(g5, paths["s5_games"])
        sizes["s5_positions"] = _write_parquet(p5, paths["s5_positions"])
        rows_written["s5_games"], rows_written["s5_positions"] = g5.num_rows, p5.num_rows
    rows_written["counts"] = int(counts_mod.write_counts(paths["games"], paths["positions"],
                                                         paths["counts"], tmp_dir=workdir))
    sizes["counts"] = paths["counts"].stat().st_size
    timings["write"] = time.monotonic() - t0

    per_bc = []
    for b in range(N_BANDS):
        for c in range(N_CLASSES):
            base = bc.get((b, c), {})
            sm = sel_main[(b, c)]
            entry = {
                "band": b, "cls": c,
                "passed_shard_filters": base.get("passed", 0),
                "termination": base.get("termination", 0),
                "time_forfeit": base.get("time_forfeit", 0),
                "bot": base.get("bot", 0),
                "invalid_site": base.get("invalid_site", 0),
                "eligible": base.get("eligible", 0),
                **sm,
            }
            if is_s5:
                entry["s5"] = {
                    "bot": base.get("s5_bot", 0),
                    "invalid_site": base.get("s5_invalid_site", 0),
                    "eligible": base.get("s5_eligible", 0),
                    **sel_s5[(b, c)],
                }
            per_bc.append(entry)

    record = {
        "month": month,
        "shard": shard,
        "revision": REVISION,
        "input_sha256": sha,
        "utc_first": utc_first,
        "utc_last": utc_last,
        "filters_shard": shard_counts,
        "filters_band_class": per_bc,
        "cap_per_band": {str(b): caps[b] for b in range(N_BANDS)},
        "games_per_band": games_pb,
        "positions_per_band": pos_pb,
        "s5": is_s5,
        "s5_games_per_band": s5_games_pb,
        "s5_positions_per_band": s5_pos_pb,
        "rows_written": rows_written,
        "rows_path": {k: paths[k].relative_to(root).as_posix()
                      for k in ("games", "positions", "s5_games", "s5_positions", "counts")
                      if k in rows_written},
        "file_bytes": sizes,
        "seconds": {k: round(v, 3) for k, v in timings.items()},
        "code_commit": commit,
        "allow_dirty": bool(allow_dirty),
        "study_settings": real_run,
        "seeds_note": SEEDS_NOTE,
        "library_versions": library_versions(),
        "notes": notes,
    }
    append_manifest(root, month, record)
    log.info("%s shard %d done: %s games, %s positions", month, shard,
             rows_written["games"], rows_written["positions"])
    return record


def run(month: str, n: int, *, root: Path | str = ".", scratch=None, keep_download=None,
        cap: int = CAP, quota: int = QUOTA, workers: int = WORKERS,
        n_shards: int | None = None, allow_dirty: bool = False) -> list[dict]:
    """Process the next n shards in permutation order that have no manifest line.

    Stops when every band is at quota, except for the month's two S5 shards while they
    have no manifest line (their S5 sample has no quota).
    """
    month = validate_month(month)
    n_shards = n_shards_of(month) if n_shards is None else int(n_shards)
    root = Path(root)
    if n < 1:
        raise ValueError("--shards must be at least 1")
    if keep_download is not None and n != 1:
        raise ValueError("--keep-download needs --shards 1")
    plan = ensure_plan(root, month, n_shards, cap, quota)
    s5_shards = set(plan["permutation"][:2])
    out: list[dict] = []
    started = 0
    for s in plan["permutation"]:
        if started >= n:
            break
        done = {int(rec["shard"]) for rec in read_manifest(root, month)}
        if s in done:
            continue
        if s not in s5_shards and all(v == 0 for v in remaining_quota(root, month, quota).values()):
            if not (s5_shards - done):
                log.info("%s: month complete (every band at quota, S5 done)", month)
                break
            continue
        started += 1
        rec = run_chunk(month, s, root=root, scratch=scratch, keep_download=keep_download,
                        cap=cap, quota=quota, workers=workers, n_shards=n_shards,
                        allow_dirty=allow_dirty)
        if rec is not None:
            out.append(rec)
    if started == 0:
        log.info("%s: nothing to process", month)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue.extract")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process the next shards of a month")
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--shards", type=int, default=1, help="number of shards to process")
    r.add_argument("--scratch", default=None, help="scratch directory for downloads")
    r.add_argument("--keep-download", default=None,
                   help="existing local shard file to use instead of downloading (kept)")
    r.add_argument("--allow-dirty", action="store_true",
                   help="run although the code differs from the recorded commit (recorded)")
    r.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        recs = run(args.month, args.shards, root=Path(args.root), scratch=args.scratch,
                   keep_download=args.keep_download, allow_dirty=args.allow_dirty)
    except (ValueError, OSError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    for rec in recs:
        print(json.dumps({"shard": rec["shard"], "games": rec["rows_written"]["games"],
                          "positions": rec["rows_written"]["positions"],
                          "seconds": rec["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

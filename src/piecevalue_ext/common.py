"""Bands, paths, schemas and manifest reading shared by the extension's modules.

Implements the constants of docs/spec-low-ratings.md section 3. Everything the extension
writes goes under ``extension/low-ratings/``; unfinished games files and player hashes stay
under the git-ignored ``scratch/low-ratings/``. Nothing here writes to the main study's
``data/``, ``manifests/`` or ``reports/``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from piecevalue.extract import POSITIONS_SCHEMA, REVISION  # noqa: F401  (re-exported)
from piecevalue.extract import _sha256_file as sha256_file  # noqa: F401

MONTH = "2025-09"
N_SHARDS = 62
# The approved specification on main; the main study's files are compared with it (check 4).
MAIN_STUDY_COMMIT = "57334dfec4dd32926881b81040c38a81a5eae43a"
MAIN_STUDY_PATHS = ("data", "manifests", "reports", "src/piecevalue", "src/piecevalue_check")
BUDGET_BYTES = 150_000_000


@dataclass(frozen=True)
class Band:
    id: int
    label: str
    low: int  # lowest rating, inclusive
    high: int  # highest rating, inclusive
    cap: int | None  # games per shard; None takes every eligible game


# Band numbers as in spec section 5, so they never collide with the main study's 0..7.
LOW_BANDS = (
    Band(100, "400-599", 400, 599, None),
    Band(101, "600-799", 600, 799, 4_033),
)
LOW_BAND_IDS = tuple(b.id for b in LOW_BANDS)
MAIN_BAND_IDS = tuple(range(8))

# As the main study's games table, except that the player columns hold the player's number:
# the 0-based rank of the lower-cased username's SHA-256 among the band's players.
GAMES_SCHEMA = pa.schema(
    [
        pa.field("game", pa.int64(), nullable=False),
        pa.field("band", pa.int8(), nullable=False),
        pa.field("cls", pa.int8(), nullable=False),
        pa.field("rating_diff", pa.int32(), nullable=False),
        pa.field("result", pa.float32(), nullable=False),
        pa.field("n_plies", pa.int16(), nullable=False),
        pa.field("white_player", pa.int32(), nullable=False),
        pa.field("black_player", pa.int32(), nullable=False),
    ]
)
# Unfinished games files (scratch only): full SHA-256 digests instead of numbers.
PENDING_SCHEMA = pa.schema(
    [f for f in GAMES_SCHEMA if not f.name.endswith("_player")]
    + [
        pa.field("white_sha", pa.binary(32), nullable=False),
        pa.field("black_sha", pa.binary(32), nullable=False),
    ]
)


# The columns covered by games_digest, with their fixed little-endian types.
DIGEST_COLUMNS = (("game", "<i8"), ("band", "<i1"), ("cls", "<i1"), ("rating_diff", "<i4"),
                  ("result", "<f4"), ("n_plies", "<i2"))


def games_digest(table: pa.Table) -> str:
    """SHA-256 of the six non-player columns, the same for a pending and a final games file.

    Serialisation: the ASCII line "piecevalue_ext games v1", a newline, the row count as a
    little-endian int64, then each column of DIGEST_COLUMNS in turn as its values' fixed-width
    little-endian bytes, rows sorted by game. It does not depend on the parquet encoding.
    """
    table = table.sort_by("game")
    h = hashlib.sha256(b"piecevalue_ext games v1\n" + table.num_rows.to_bytes(8, "little"))
    for name, typ in DIGEST_COLUMNS:
        col = table[name]
        if col.null_count or col.type != GAMES_SCHEMA.field(name).type:
            raise ValueError(f"games column {name} has nulls or another type")
        h.update(col.to_numpy().astype(typ).tobytes())
    return h.hexdigest()


def plain_path(path) -> Path:
    """The resolved path, refused if DuckDB would read it as a file pattern."""
    out = Path(path).resolve()
    if any(c in "*?[]{}" for c in str(out)):
        raise ValueError(f"path contains one of * ? [ ] {{ }}: {out}")
    return out


def ext_dir(root) -> Path:
    return Path(root) / "extension" / "low-ratings"


def shard_name(shard: int) -> str:
    return f"shard-{int(shard):05d}.parquet"


def games_path(root, shard: int) -> Path:
    return ext_dir(root) / "games" / shard_name(shard)


def positions_path(root, shard: int) -> Path:
    return ext_dir(root) / "positions" / shard_name(shard)


def manifest_path(root) -> Path:
    return ext_dir(root) / "manifest.jsonl"


def check_path(root) -> Path:
    return ext_dir(root) / "extraction-check.json"


def scratch_dir(root) -> Path:
    return Path(root) / "scratch" / "low-ratings"


def pending_path(root, shard: int) -> Path:
    return scratch_dir(root) / "pending-games" / shard_name(shard)


def read_manifest(root) -> list[dict]:
    """Manifest records in file order; any invalid or unterminated line is an error."""
    path = manifest_path(root)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise RuntimeError(f"{path}: last line is not terminated; restore the file from git")
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path}:{i}: corrupt manifest line: {exc}") from None
    return out

"""Data loader of the extension (docs/spec-low-ratings.md section 7, "Code").

``load_band(root, band)`` returns the main study's ``BandData``: bands 100 and 101 from
``extension/low-ratings/``, bands 0..7 from the committed 2025-09 main sample, so that check 2
fits band 800-999 through this loader. Columns, dtypes and row order equal those of
``piecevalue.model.load_band``, whose design matrix and rules work on the result unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa

from piecevalue.counts import _connect
from piecevalue.extract import GAME_INDEX_STRIDE
from piecevalue.model import BandData
from piecevalue_ext import common

_SHARD_SQL = f"(g.game // {GAME_INDEX_STRIDE})::INTEGER AS shard"
# The extension stores players as int32 numbers, the main study as nullable int64 hashes.
_GAME_SQL = (
    "g.band, g.cls, g.rating_diff, g.result, g.n_plies, "
    "g.white_player::BIGINT AS white_player, g.black_player::BIGINT AS black_player"
)
_POSITION_SQL = (
    "p.ply, p.plies_to_end, p.dP, p.dN, p.dB, p.dR, p.dQ, p.BP, p.phase, p.stm, p.clock, "
    "p.promoted, p.anchor"
)


def shard_files(root, band: int) -> dict[int, tuple[Path, Path]]:
    """{shard: (games file, positions file)} of the sample that holds ``band``.

    Raises ``ValueError`` if a shard has one file without the other or, for the new bands, if
    the shards on disk are not those of the manifest.
    """
    low = band in common.LOW_BAND_IDS
    found: dict[str, dict[int, Path]] = {}
    for kind in ("games", "positions"):
        d = common.ext_dir(root) / kind if low else Path(root) / "data" / kind / common.MONTH
        found[kind] = {int(p.stem[len("shard-"):]): p
                       for p in d.glob("shard-[0-9][0-9][0-9][0-9][0-9].parquet")}
    games, positions = found["games"], found["positions"]
    if set(games) != set(positions):
        raise ValueError(f"band {band}: games and positions shards differ: "
                         f"{sorted(set(games) ^ set(positions))}")
    if low:
        listed = {int(rec["shard"]) for rec in common.read_manifest(root)}
        if listed != set(games):
            raise ValueError(f"band {band}: shards in files and manifest differ: "
                             f"{sorted(listed ^ set(games))}")
    return {s: (games[s], positions[s]) for s in sorted(games)}


def _count(con, sql: str) -> int:
    return con.sql(f"SELECT count(*) FROM ({sql})").fetchall()[0][0]


def _to_pandas(tbl: pa.Table) -> pd.DataFrame:
    df = tbl.to_pandas()
    for c in ("white_player", "black_player"):  # exact integers, null where not stored
        df[c] = tbl.column(c).to_pandas(types_mapper={pa.int64(): pd.Int64Dtype()}.get)
    return df


def load_band(root, band: int, shards=None, drop_null_clock: bool = True) -> BandData:
    """Positions of one band joined to their games; 2025-09, main sample.

    ``shards`` restricts to those shard numbers. Null-clock positions are counted and, by
    default, removed. Raises ``ValueError`` if no file matches, a game id or a (game, ply) pair
    repeats, a position has no game, games and positions shards differ or, for bands 100 and
    101, files and manifest differ or a game of another band is present.
    """
    band = int(band)
    low = band in common.LOW_BAND_IDS
    if not low and band not in common.MAIN_BAND_IDS:
        raise ValueError(f"band must be in {common.MAIN_BAND_IDS + common.LOW_BAND_IDS}, not {band}")
    files = shard_files(common.plain_path(root), band)
    if shards is not None:
        want = sorted({int(s) for s in shards})
        missing = [s for s in want if s not in files]
        if missing:
            raise ValueError(f"band {band}: no files for shards {missing}")
        files = {s: files[s] for s in want}
    if not files:
        raise ValueError(f"band {band}: no shard files")
    with _connect() as con:
        con.read_parquet([str(g) for g, _ in files.values()]).create_view("games")
        con.read_parquet([str(p) for _, p in files.values()]).create_view("positions")
        for what, sql in (
            ("game ids occur more than once in the games files",
             "SELECT game FROM games GROUP BY game HAVING count(*) > 1"),
            ("positions have no game in the games files",
             "SELECT 1 FROM positions p ANTI JOIN games g ON p.game = g.game"),
            ("(game, ply) pairs occur more than once in the positions",
             "SELECT 1 FROM positions GROUP BY game, ply HAVING count(*) > 1"),
        ):
            if n := _count(con, sql):
                raise ValueError(f"{n} {what}")
        if low:
            ids = ", ".join(map(str, common.LOW_BAND_IDS))
            if n := _count(con, f"SELECT 1 FROM games WHERE (band IN ({ids})) IS NOT TRUE"):
                raise ValueError(f"{n} games are in a band other than {ids}")
        games = con.sql(f"SELECT g.game, {_SHARD_SQL}, {_GAME_SQL} FROM games g "
                        f"WHERE g.band = {band} ORDER BY g.game").to_arrow_table()
        pos = con.sql(f"SELECT g.game, {_SHARD_SQL}, {_POSITION_SQL}, {_GAME_SQL} "
                      "FROM positions p JOIN games g ON p.game = g.game "
                      f"WHERE g.band = {band} ORDER BY g.game, p.ply").to_arrow_table()
    positions = _to_pandas(pos)
    null = positions["clock"].isna().to_numpy()
    n_null = int(null.sum())
    if drop_null_clock and n_null:
        positions = positions.loc[~null].reset_index(drop=True)
    return BandData(month=common.MONTH, band=band, sample="low-ratings" if low else "main",
                    shards=tuple(files), positions=positions, games=_to_pandas(games),
                    n_null_clock=n_null, n_excluded_null_clock=n_null if drop_null_clock else 0)

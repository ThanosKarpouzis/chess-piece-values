"""Tests for piecevalue_ext.load: equality with the main loader, and synthetic new bands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pandas.testing import assert_frame_equal

from piecevalue import bootstrap, model
from piecevalue.extract import GAME_INDEX_STRIDE as STRIDE
from piecevalue_ext import common
from piecevalue_ext.load import load_band

REPO = Path(__file__).resolve().parents[2]


def games_table(shard: int, bands: list[int], classes: list[int] | None = None,
                white: list[int] | None = None, black: list[int] | None = None) -> pa.Table:
    n = len(bands)
    cols = {
        "game": [shard * STRIDE + i for i in range(n)], "band": bands,
        "cls": classes or [i % 2 for i in range(n)], "rating_diff": [10 * i for i in range(n)],
        "result": [(i % 3) / 2 for i in range(n)], "n_plies": [40] * n,
        "white_player": white or [0] * n, "black_player": black or [1] * n,
    }
    return pa.table(cols, schema=common.GAMES_SCHEMA)


def positions_table(games: list[int], per_game: int = 2) -> pa.Table:
    n = len(games) * per_game
    cols = {f.name: [0] * n for f in common.POSITIONS_SCHEMA}
    cols |= {"game": [g for g in games for _ in range(per_game)],
             "ply": [10 + j for _ in games for j in range(per_game)],
             "dP": [i % 3 - 1 for i in range(n)], "phase": [i % 3 for i in range(n)],
             "clock": [None if i == 0 else 0.5 for i in range(n)],
             "promoted": [False] * n, "anchor": [False] * n}
    return pa.table(cols, schema=common.POSITIONS_SCHEMA)


def write(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def edit(path: Path, change) -> None:
    write(path, change(pq.ParquetFile(path).read()))


@pytest.fixture
def root(tmp_path):
    """Two shards with games of both new bands; the first position of each has no clock."""
    for s in (7, 3):
        g = games_table(s, [100, 101, 101, 100])
        write(common.games_path(tmp_path, s), g)
        write(common.positions_path(tmp_path, s), positions_table(g.column("game").to_pylist()))
    common.manifest_path(tmp_path).write_text("".join(json.dumps({"shard": s}) + "\n" for s in (7, 3)))
    return tmp_path


@pytest.mark.parametrize("band", [0, 3, 7])
@pytest.mark.parametrize("drop", [True, False])
def test_main_bands_equal_main_loader(band, drop):
    shards = [44, 3]
    ours = load_band(REPO, band, shards=shards, drop_null_clock=drop)
    ref = model.load_band(REPO, "2025-09", band, shards=shards, drop_null_clock=drop)
    assert len(ref.positions) and len(ref.games)
    assert_frame_equal(ours.positions, ref.positions, check_exact=True)
    assert_frame_equal(ours.games, ref.games, check_exact=True)
    for f in ("month", "band", "sample", "shards", "n_null_clock", "n_excluded_null_clock"):
        assert getattr(ours, f) == getattr(ref, f)


def test_main_band_uses_all_main_shards():
    assert load_band(REPO, 0).shards == tuple(model.shard_files(REPO, "2025-09"))


@pytest.mark.parametrize("band", common.LOW_BAND_IDS)
def test_new_bands_load_and_enter_the_main_design(root, band):
    data = load_band(root, band)
    ref = model.load_band(REPO, "2025-09", 0, shards=[44])
    assert data.positions.dtypes.equals(ref.positions.dtypes)
    assert data.games.dtypes.equals(ref.games.dtypes)
    assert tuple(data.positions.columns) == model.POSITION_COLUMNS
    assert tuple(data.games.columns) == model.GAME_COLUMNS
    assert data.shards == (3, 7) and set(data.games["band"]) == {band}
    assert data.games["game"].is_monotonic_increasing and len(data.games) == 4
    n_null = 2 if band == 100 else 0
    assert (data.n_null_clock, data.n_excluded_null_clock) == (n_null, n_null)
    assert len(data.positions) == 8 - n_null
    X, names = model.design_matrix(data.positions)
    assert X.shape == (len(data.positions), 31) and names == model.PRIMARY_COLUMNS
    y = model.response(data.positions)
    assert set(model.sparse_patterns(data.positions["game"], y, (X, names))) == set(model.PATTERNS)
    w = bootstrap.player_resample_counts(data.games["white_player"], data.games["black_player"],
                                         np.random.SeedSequence(1))
    assert len(w) == 4


def test_null_clock_kept_on_request_and_shards_restricted(root):
    data = load_band(root, 100, shards=[7], drop_null_clock=False)
    assert data.shards == (7,) and len(data.positions) == 4
    assert (data.n_null_clock, data.n_excluded_null_clock) == (1, 0)


def _repeat_first(t):
    return pa.concat_tables([t.slice(0, 1), t])


def _other_band(t):
    return t.set_column(1, common.GAMES_SCHEMA.field("band"), pa.array([100, 101, 5, 100], pa.int8()))


@pytest.mark.parametrize("tamper, message", [
    (lambda r: edit(common.games_path(r, 3), _repeat_first), "game ids occur more than once"),
    (lambda r: edit(common.games_path(r, 3), lambda t: t.slice(1)), "have no game"),
    (lambda r: edit(common.positions_path(r, 3), _repeat_first), r"\(game, ply\) pairs"),
    (lambda r: edit(common.games_path(r, 3), _other_band), "in a band other than"),
    (lambda r: common.positions_path(r, 3).unlink(), "games and positions shards differ"),
    (lambda r: common.manifest_path(r).write_text('{"shard": 3}\n'), "files and manifest differ"),
    (lambda r: [f(r, s).unlink() for f in (common.games_path, common.positions_path)
                for s in (3, 7)] and common.manifest_path(r).unlink(), "no shard files"),
])
def test_integrity_errors(root, tamper, message):
    tamper(root)
    with pytest.raises(ValueError, match=message):
        load_band(root, 100)


def test_bad_arguments(root):
    with pytest.raises(ValueError, match="no files for shards"):
        load_band(root, 100, shards=[1])
    for band in (-1, 8, 99, 102):
        with pytest.raises(ValueError, match="band must be"):
            load_band(root, band)

"""Tests for piecevalue_ext.fits: equality with the main study on band 0, and synthetic new bands."""

from __future__ import annotations

import json
import shutil
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import bootstrap as B
from piecevalue import model as M
from piecevalue import sensitivity as S
from piecevalue.extract import GAME_INDEX_STRIDE as STRIDE
from piecevalue_ext import common, fits

REPO = Path(__file__).resolve().parents[2]
MONTH = "2025-09"


def make_tree(root: Path, shards=(3, 7), games_per_shard=500, seed=1) -> Path:
    """A synthetic extension tree: random games of both new bands, some without a position, some
    positions without a clock or with a promoted piece; the committed reference mix."""
    rng = np.random.default_rng(seed)
    for s in shards:
        n = games_per_shard
        games = {
            "game": s * STRIDE + np.arange(n), "band": rng.choice([100, 101], n),
            "cls": rng.integers(0, 2, n), "rating_diff": rng.integers(-150, 151, n),
            "result": rng.choice([0.0, 0.5, 1.0], n, p=[0.45, 0.1, 0.45]), "n_plies": np.full(n, 60),
            "white_player": rng.integers(0, 60, n), "black_player": rng.integers(60, 120, n),
        }
        g = np.repeat(games["game"], rng.integers(0, 4, n))
        m = len(g)
        pos = {f.name: np.zeros(m, dtype=int) for f in common.POSITIONS_SCHEMA} | {
            "game": g, "ply": 10 + np.arange(m), "plies_to_end": np.full(m, 9),
            **{c: rng.integers(-1, 2, m) for c in ("dP", "dN", "dB", "dR", "dQ", "BP")},
            "phase": rng.integers(0, 3, m), "stm": rng.integers(0, 2, m),
            "clock": pa.array(np.round(rng.normal(0, 1, m), 3), mask=rng.random(m) < 0.05),
            "promoted": rng.random(m) < 0.05, "anchor": np.zeros(m, dtype=bool),
        }
        for path, cols, schema in ((common.games_path(root, s), games, common.GAMES_SCHEMA),
                                   (common.positions_path(root, s), pos, common.POSITIONS_SCHEMA)):
            path.parent.mkdir(parents=True, exist_ok=True)
            t = pa.table([pa.array(cols[f.name]).cast(f.type) for f in schema], schema=schema)
            pq.write_table(t, path)
    common.manifest_path(root).write_text("".join(json.dumps({"shard": s}) + "\n" for s in shards))
    (root / "manifests").mkdir()
    shutil.copy(REPO / M.REFERENCE_MIX_PATH, root / M.REFERENCE_MIX_PATH)
    return root


def raw_rows(root, band):
    """(games, positions with cls) of a synthetic band, read without the loader."""
    games = pd.concat([pq.read_table(p).to_pandas()
                       for p in sorted((common.ext_dir(root) / "games").iterdir())])
    pos = pd.concat([pq.read_table(p).to_pandas()
                     for p in sorted((common.ext_dir(root) / "positions").iterdir())])
    games = games[games["band"] == band]
    return games, pos.merge(games[["game", "cls"]], on="game")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return make_tree(tmp_path_factory.mktemp("fits"))


def test_fit_ids_are_the_main_studys():
    assert fits.FIT_IDS == S.FIT_IDS and fits.fit is S.fit
    assert [B.fit_index(fits, f) for f in ("primary", "S2", "S3", "S7")] == [0, 2, 3, 8]
    for fit_id in fits.SUPPORTED_FITS:
        ours, main = fits.get_spec(fit_id), S.get_spec(fit_id)
        for f in fields(S.FitSpec):
            assert f.name == "n_resamples" or getattr(ours, f.name) == getattr(main, f.name)
    assert {f: (fits.get_spec(f).bands(), fits.get_spec(f).n_resamples)
            for f in fits.SUPPORTED_FITS} == {
        "primary": ((100, 101), 1000), "S2": ((101,), 0), "S3": ((100, 101), 0),
        "S7": ((100, 101), 200)}


@pytest.mark.parametrize("fit_id", ["primary", "S2", "S3"])
def test_band_0_equals_main_prepare(fit_id):
    ours, ref = fits.prepare(REPO, fit_id, MONTH, 0), S.prepare(REPO, fit_id, MONTH, 0)
    assert len(ref.y) > 100_000
    for f in fields(S.PreparedFit):
        a, b = getattr(ours, f.name), getattr(ref, f.name)
        if isinstance(b, np.ndarray):
            assert a.dtype == b.dtype, f.name
            np.testing.assert_array_equal(a, b, err_msg=f.name)
        elif f.name == "indicators":
            assert list(a) == list(b)
            for k in b:
                assert a[k].dtype == b[k].dtype
                np.testing.assert_array_equal(a[k], b[k])
        else:
            assert a == b, f.name
    assert B.fingerprint(ours) == B.fingerprint(ref)


@pytest.mark.parametrize("fit_id, band", [
    ("S2", 100), ("S7", 0), ("primary", 1), ("S3", 7), ("primary", 102), ("S1", 100), ("S4", 101),
    ("nope", 100)])
def test_pairs_outside_the_specification_refused(tree, fit_id, band):
    with pytest.raises(ValueError, match="not fitted for band|not part of the extension"):
        fits.prepare(tree, fit_id, MONTH, band)


def test_other_month_refused(tree):
    with pytest.raises(ValueError, match="not fitted for 2024-09"):
        fits.prepare(tree, "primary", "2024-09", 100)


@pytest.mark.parametrize("fit_id, band", [("primary", 100), ("primary", 101), ("S7", 100),
                                          ("S2", 101), ("S3", 100), ("S3", 101)])
def test_new_band_samples(tree, fit_id, band):
    games, pos = raw_rows(tree, band)
    if fit_id == "S2":
        games, pos = games[games["cls"] == 0], pos[pos["cls"] == 0]
    if fit_id == "S3":
        net = pos["dP"] + 3 * pos["dN"] + 3 * pos["dB"] + 5 * pos["dR"] + 9 * pos["dQ"]
        pos = pos[(net.abs() <= 3) & ~pos["promoted"]]
    n_null = int(pos["clock"].isna().sum())
    pos = pos[pos["clock"].notna()]
    if fit_id == "S3":
        games = games[games["game"].isin(pos["game"])]
    assert n_null > 0 and 0 < len(pos)

    p = fits.prepare(tree, fit_id, MONTH, band)
    np.testing.assert_array_equal(p.game_ids, games["game"])
    np.testing.assert_array_equal(p.game_ids[p.row_game], pos["game"])
    np.testing.assert_array_equal(p.y, games.set_index("game")["result"].loc[pos["game"]])
    np.testing.assert_array_equal(p.X[:, p.names.index("dQ")], pos["dQ"])
    np.testing.assert_array_equal(p.base_weight, np.ones(len(games)))
    assert p.n_excluded_null_clock == n_null == p.describe["positions_null_clock"]
    assert p.names == (M.PRIMARY_COLUMNS if fit_id != "S2"
                       else tuple(M.design_matrix(pos.assign(rating_diff=0), class_terms=False)[1]))
    assert (p.describe["games"], p.describe["positions"], p.describe["fit_id"]) == (
        len(games), len(pos), fit_id)
    assert p.describe["sample"] == "low-ratings" and p.describe["shards"] == [3, 7]
    assert p.mix == M.load_reference_mix(REPO)
    if fit_id == "S7":
        np.testing.assert_array_equal(p.white_player, games["white_player"])
        np.testing.assert_array_equal(p.black_player, games["black_player"])
    else:
        assert p.white_player is None and p.black_player is None


def test_player_weights_are_the_product_of_player_counts(tree):
    p = fits.prepare(tree, "S7", MONTH, 101)
    games, _ = raw_rows(tree, 101)
    players = sorted(set(games["white_player"]) | set(games["black_player"]))
    for r in (0, 17):
        rng = np.random.default_rng(np.random.SeedSequence(
            202612206404, spawn_key=(202509, 8, 101, r)))
        count = dict.fromkeys(players, 0)
        for i in rng.integers(0, len(players), size=len(players)):
            count[players[i]] += 1
        want = [count[w] * count[b] for w, b in zip(games["white_player"], games["black_player"])]
        got = B.replicate_weights(p, "player", B.fit_index(fits, "S7"), r)
        assert got.tolist() == want and 0 in want and max(want) > 1


def test_seeds_unlike_each_other_and_the_main_studys():
    def state(fit_id, band, r):
        return tuple(B.replicate_seed(MONTH, B.fit_index(fits, fit_id), band, r).generate_state(4))

    ours = {state(f, b, r) for f, n in (("primary", 1000), ("S7", 200))
            for b in common.LOW_BAND_IDS for r in range(n)}
    assert len(ours) == 2400
    main = {tuple(B.replicate_seed(m, i, b, r).generate_state(4))
            for m in M.MONTHS for i in range(len(S.FIT_IDS)) for b in range(8)
            for r in range(1000 if i == 0 else 200)}
    assert len(main) == 2 * 8 * (1000 + 10 * 200) and not ours & main

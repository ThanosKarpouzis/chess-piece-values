"""Descriptives on a handmade games/positions fixture and synthetic manifests."""

import math

import numpy as np
import pandas as pd
import pytest

from piecevalue_check.descriptives import (band_descriptives, band_ratings_from_manifest,
                                           compute_month, is_missing, missing)

REPORT_KEYS = {
    "band_rating", "draw_rate_all_selected_games", "draw_rate_games_with_positions",
    "draw_rate_labels", "games", "games_by_class", "games_by_pattern",
    "games_with_positions", "label", "positions", "positions_by_class",
    "positions_by_pattern", "positions_by_phase", "positions_excluded_null_clock"}


def _fixture():
    games = pd.DataFrame({
        "game": [1, 2, 3, 4, 5, 6, 7, 8],
        "band": np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8),
        "cls": np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=np.int8),
        "result": np.array([1.0, 0.5, 0.0, 0.5, 0.5, 1.0, 0.5, 1.0], dtype=np.float32),
        "rating_diff": np.zeros(8, dtype=np.int32)})
    nan = float("nan")
    rows = [  # game, dP, dN, dB, dR, dQ, BP, phase, clock
        (1, 0, -1, 0, 1, 0, 0, 0, 0.1),    # exchange
        (1, 0, -1, 0, 1, 0, 1, 1, 0.2),    # exchange and bishop pair
        (2, 0, 1, 1, -1, 0, 0, 2, nan),    # minors vs rook, missing clock
        (3, 0, 0, 0, 2, -1, -1, 0, 0.0),   # queen vs two rooks (mirror), bishop pair
        (6, 0, 0, 0, 0, 0, 0, 1, 0.3),
        (7, 1, 0, 0, 0, 0, 0, 0, 0.0)]
    pos = pd.DataFrame(rows, columns=["game", "dP", "dN", "dB", "dR", "dQ", "BP", "phase", "clock"])
    for c in ("dP", "dN", "dB", "dR", "dQ", "BP", "phase"):
        pos[c] = pos[c].astype(np.int8)
    pos["stm"] = np.int8(1)
    return games, pos


def test_band_descriptives_by_hand():
    games, pos = _fixture()
    b0 = games[games["band"] == 0]
    d = band_descriptives(b0, pos[pos["game"].isin(b0["game"])])
    assert d["games"] == 6 and d["games_with_positions"] == 4 and d["positions"] == 5
    assert d["games_by_class"] == {"blitz": 3, "rapid": 3}
    assert d["positions_by_class"] == {"blitz": 3, "rapid": 2}
    assert d["positions_by_phase"] == {"heavy": 2, "mid": 2, "light": 1}
    assert d["positions_excluded_null_clock"] == 1
    assert d["games_by_pattern"] == {"bishop_pair": 2, "exchange": 1, "minors_vs_rook": 1,
                                     "queen_vs_rooks": 1}
    assert d["positions_by_pattern"] == {"bishop_pair": 2, "exchange": 2, "minors_vs_rook": 1,
                                         "queen_vs_rooks": 1}
    assert d["draw_rate_all_selected_games"] == pytest.approx(3 / 6)
    assert d["draw_rate_games_with_positions"] == pytest.approx(1 / 4)


def test_band_with_no_position_game():
    games, pos = _fixture()
    b1 = games[games["band"] == 1]
    d = band_descriptives(b1, pos[pos["game"].isin(b1["game"])])
    assert d["games"] == 2 and d["games_with_positions"] == 1 and d["positions"] == 1
    assert d["draw_rate_all_selected_games"] == 0.5
    assert d["draw_rate_games_with_positions"] == 1.0     # only game 7 (a draw) has positions
    assert d["games_by_pattern"] == dict.fromkeys(
        ("bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks"), 0)


def test_band_with_no_positions_at_all():
    games, pos = _fixture()
    b1 = games[games["band"] == 1]
    d = band_descriptives(b1, pos.iloc[0:0])
    assert d["positions"] == 0 and d["games_with_positions"] == 0
    assert math.isnan(d["draw_rate_games_with_positions"])
    assert d["draw_rate_all_selected_games"] == 0.5


def _line(entries):
    return {"filters_band_class": [
        {"band": b, "cls": c, "rating_sum": s, "rating_n": n} for b, c, s, n in entries],
        "games_per_band": {}}


def test_band_rating_from_manifest_lines():
    lines = [_line([(0, 0, 3600, 2), (0, 1, 1800, 1), (1, 0, 5000, 2)]),
             _line([(0, 0, 1200, 1)])]
    r = band_ratings_from_manifest(lines)
    assert r[0]["rating_sum"] == 6600 and r[0]["rating_n"] == 4
    assert r[0]["rating"] == pytest.approx(6600 / 8)          # two ratings per game
    assert r[0]["m"] == pytest.approx((825 - 1500) / 1000)
    assert r[1]["rating"] == pytest.approx(1250.0)
    assert set(r[0]) == {"rating_sum", "rating_n", "rating", "m"}


def test_compute_month_keys_and_consistency():
    games, pos = _fixture()
    lines = [{"filters_band_class": [{"band": 0, "cls": 0, "rating_sum": 3600, "rating_n": 2}],
              "games_per_band": {"0": 6, "1": 2}}]
    out = compute_month("2025-09", games=games, positions=pos, lines=lines)
    assert set(out["descriptives"]) == {0, 1}
    assert set(out["descriptives"][0]) == (REPORT_KEYS - {"band_rating"}) | {"status_basis"}
    assert out["games_per_band"] == {0: 6, 1: 2} == out["manifest_games_per_band"]
    assert out["descriptives"][0]["label"] == "800-999"
    assert is_missing(out["descriptives"][0]["draw_rate_labels"])
    sb = out["descriptives"][0]["status_basis"]
    assert sb["reached_quota"] is False and sb["below_half_quota"] is True and sb["quota"] == 250000
    assert out["band_ratings"][0]["rating"] == pytest.approx(900.0)


def test_missing_marker():
    m = missing("because")
    assert is_missing(m) and not is_missing({"a": 1}) and m["reason"] == "because"

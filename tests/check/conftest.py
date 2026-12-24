"""Synthetic data for the checker tests. No committed data is read here."""

import numpy as np
import pandas as pd
import pytest


def simulate_rows(n_games: int, seed: int = 0, max_pos: int = 3, clock_missing: float = 0.0):
    """Games and positions with the stored columns and encodings; y is not set."""
    rng = np.random.default_rng(seed)
    n_pos = rng.integers(1, max_pos + 1, n_games)
    game_ids = np.arange(n_games, dtype=np.int64) * 7 + 10_000_000
    games = pd.DataFrame({
        "game": game_ids,
        "band": rng.integers(0, 8, n_games).astype(np.int8),
        "cls": (rng.random(n_games) < 0.3).astype(np.int8),
        "rating_diff": rng.normal(0, 120, n_games).round().astype(np.int32),
    })
    n = int(n_pos.sum())
    rows = pd.DataFrame({"game": np.repeat(game_ids, n_pos)})
    for c, p in (("dP", 0.5), ("dN", 0.3), ("dB", 0.3), ("dR", 0.25), ("dQ", 0.12)):
        rows[c] = (rng.binomial(2, p, n) - rng.binomial(2, p, n)).astype(np.int8)
    # Plant the three non-pawn patterns and their mirrors.
    k = rng.integers(0, 8, n)
    planted = {1: (0, 1, -1, 0), 2: (0, -1, 2, 0), 3: (1, -2, 0, 0)}
    for code, (q, r, nn, b) in planted.items():
        for sgn, sel in ((1, k == code), (-1, k == code + 3)):
            rows.loc[sel, "dQ"] = sgn * q
            rows.loc[sel, "dR"] = sgn * r
            rows.loc[sel, "dN"] = sgn * nn
            rows.loc[sel, "dB"] = sgn * b
    rows["BP"] = rng.choice([-1, 0, 0, 0, 1], n).astype(np.int8)
    rows["phase"] = rng.integers(0, 3, n).astype(np.int8)
    rows["stm"] = rng.integers(0, 2, n).astype(np.int8)
    clock = (np.round(np.clip(rng.normal(0, 0.8, n), -3, 3) / 0.025) * 0.025).astype(np.float32)
    clock[rng.random(n) < clock_missing] = np.nan
    rows["clock"] = clock
    return rows.merge(games, on="game", how="left")


def fractional_outcome(mu: np.ndarray, rng) -> np.ndarray:
    """y in {0, 0.5, 1} with E[y] = mu exactly: draw probability 0.4 min(mu, 1-mu)."""
    d = 0.4 * np.minimum(mu, 1 - mu)
    u = rng.random(mu.shape)
    pw = mu - d / 2
    return np.where(u < pw, 1.0, np.where(u < pw + d, 0.5, 0.0))


@pytest.fixture
def make_rows():
    return simulate_rows


@pytest.fixture
def outcome():
    return fractional_outcome

"""Tests for piecevalue_ext.combine on synthetic coefficients with hand-computed results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import report as R
from piecevalue_ext import combine

REPO = Path(__file__).resolve().parents[2]
NAMES = M.PRIMARY_COLUMNS
MIX = {"wR": 0.25, "wM": 0.25, "wL": 0.2}
N = 1000
SHARES = {1: 0.25, 2: 0.75}


def coefficients(**values) -> np.ndarray:
    out = np.zeros(len(NAMES))
    for name, v in values.items():
        out[NAMES.index(name)] = v
    return out


BASE = {1: coefficients(dP=0.1, dN=0.3, dB=0.3, dR=0.5, dQ=0.9, BP=0.05, QvRR=0.1),
        2: coefficients(dP=0.3, dN=0.6, dB=0.6, dR=1.0, dQ=1.8, BP=0.09, QvRR=0.1)}


def point(params, insufficient=(), converged=True) -> dict:
    return {"names": list(NAMES), "params": [float(v) for v in params], "converged": converged,
            "sparse": {p: {"n_games": 10 if p in insufficient else 400, "n_games_weighted": 400.0,
                           "white_win": True, "black_win": True, "sufficient": p not in insufficient}
                       for p in M.PATTERNS}}


def replicates(params, converged=None, numbers=None) -> BS.Replicates:
    params = np.asarray(params, dtype=float)
    n = len(params)
    return BS.Replicates(
        month="2025-09", fit_id="primary", band=0, names=NAMES,
        replicate=np.arange(n) if numbers is None else np.asarray(numbers), params=params,
        status={"converged": np.ones(n, bool) if converged is None else converged}, files=[],
        n_expected=n, missing=[], duplicates=[])


def spread(base, name: str, step: float, n: int = N) -> np.ndarray:
    """Replicates equal to ``base`` except ``name``, which runs linearly through its value."""
    out = np.tile(base, (n, 1))
    out[:, NAMES.index(name)] += step * (np.arange(n) - (n - 1) / 2)
    return out


def combined(points=None, reps=None, shares=SHARES, n=N) -> R.BandSet:
    points = points or {b: point(BASE[b]) for b in BASE}
    reps = reps or {b: replicates(np.tile(BASE[b], (n, 1))) for b in BASE}
    return combine.combine_bands(points, reps, shares, MIX, n)


def record(bs, q):
    return R._band_record(bs)["quantities"][q]


# ------------------------------------------------------------------------------- shares


def write_manifest(root, eligible=lambda s, b, c: (b + 1) * (10 if c else 1), shards=range(16)):
    path = combine.main_manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"shard": s, "filters_band_class": [
        {"band": b, "cls": c, "eligible": eligible(s, b, c), "selected": 1}
        for b in range(8) for c in (0, 1)]}) + "\n" for s in shards))


def test_shares_sum_both_classes_and_all_shards(tmp_path):
    write_manifest(tmp_path)
    eligible = combine.eligible_games(tmp_path)
    assert eligible == {b: 16 * 11 * (b + 1) for b in range(8)}
    assert combine.shares(eligible, (1, 2)) == {1: 2 / 5, 2: 3 / 5}
    assert combine.shares(eligible, (5, 6, 7)) == {5: 6 / 21, 6: 7 / 21, 7: 8 / 21}


def test_real_manifest_gives_the_shares_of_the_specification():
    eligible = combine.eligible_games(REPO)
    got = {k: [round(100 * s, 1) for s in combine.shares(eligible, bands).values()]
           for k, bands in combine.WIDE_CATEGORIES.items()}
    assert got == {"1000-1399": [38.8, 61.2], "1400-1799": [48.3, 51.7], "1800+": [59.0, 28.2, 12.8]}


@pytest.mark.parametrize("shards", [range(15), [0, *range(15)]])
def test_manifest_with_missing_or_repeated_shard_is_refused(tmp_path, shards):
    write_manifest(tmp_path, shards=shards)
    with pytest.raises(ValueError, match="16 different shards"):
        combine.eligible_games(tmp_path)


def test_manifest_line_with_a_missing_class_is_refused(tmp_path):
    write_manifest(tmp_path)
    path = combine.main_manifest_path(tmp_path)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    lines[3]["filters_band_class"].pop()
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(ValueError, match="listed once"):
        combine.eligible_games(tmp_path)


@pytest.mark.parametrize("bad", [{1: 0.5, 2: 0.4}, {1: 0.0, 2: 1.0}, {}])
def test_bad_shares_are_refused(bad):
    with pytest.raises(ValueError, match="shares"):
        combined(shares=bad)


# ------------------------------------------------------------------------------- average


def test_coefficients_are_averaged_before_the_ratio():
    bs = combined()
    # dP = .25 x .1 + .75 x .3 = .25; dN = .25 x .3 + .75 x .6 = .525
    assert bs.q["B_P"].point == pytest.approx(0.25)
    assert bs.q["v_N"].point == pytest.approx(2.1)
    assert bs.q["v_N"].point != pytest.approx(0.25 * 3 + 0.75 * 2)  # the average of the ratios
    assert bs.q["v_N"].reps == pytest.approx(np.full(N, 2.1))
    # BP = .25 x .05 + .75 x .09 = .08
    assert bs.q["imb_bishop_pair"].point == pytest.approx(0.32)


def test_replicates_are_matched_by_number_not_by_row():
    reps = {1: spread(BASE[1], "dN", 0.001), 2: spread(BASE[2], "dN", -0.001 / 3)}
    order = np.random.default_rng(0).permutation(N)
    shuffled = replicates(reps[2][order], numbers=order)
    bs = combined(reps={1: replicates(reps[1]), 2: shuffled})
    # .25 x .001 and .75 x -.001/3 cancel in every replicate, only if matched by number
    assert bs.q["v_N"].reps == pytest.approx(np.full(N, 2.1))


def test_interval_of_a_linear_spread():
    bs = combined(reps={b: replicates(spread(BASE[b], "dN", 0.0001)) for b in BASE})
    iv = record(bs, "v_N")["interval"]
    half = 0.0001 * 474.525 / 0.25  # percentiles 2.5 and 97.5 of 0..999 are 499.5 -+ 474.525
    assert (iv["lo"], iv["hi"]) == pytest.approx((2.1 - half, 2.1 + half))


def test_single_band_with_share_one_is_unchanged():
    p, r = point(BASE[1]), replicates(spread(BASE[1], "dP", 0.00001))
    ours = R._band_record(combine.combine_bands({1: p}, {1: r}, {1: 1.0}, MIX, N))
    assert ours == R._band_record(R.band_quantities(p, r, MIX, N))


def test_different_names_are_refused():
    p = point(BASE[1])
    with pytest.raises(ValueError, match="names differ"):
        combine.combine_points({1: p, 2: p | {"names": p["names"][::-1]}}, SHARES)
    r = replicates(np.tile(BASE[1], (3, 1)))
    s = replicates(np.tile(BASE[1], (3, 1)))
    s.names = NAMES[::-1]
    with pytest.raises(ValueError, match="names differ"):
        combine.combine_replicates({1: r, 2: s}, SHARES, 3)


@pytest.mark.parametrize("numbers", [[0, 1, 1], [0, 1, 3]])
def test_repeated_or_missing_replicate_is_refused(numbers):
    r = replicates(np.tile(BASE[1], (3, 1)), numbers=numbers)
    with pytest.raises(ValueError, match="once each"):
        combine.combine_replicates({1: r, 2: r}, SHARES, 3)


# ------------------------------------------------------------------- failures, insufficiency


@pytest.mark.parametrize("second, failed, available", [
    (range(6, 10), 10, True),   # 10 of 1,000 is not more than 1%
    (range(6, 11), 11, False),  # each band alone is within 1%
    (range(0, 6), 6, True),     # the same replicates in both bands count once
])
def test_a_replicate_fails_if_it_fails_in_any_band(second, failed, available):
    conv = {1: np.ones(N, bool), 2: np.ones(N, bool)}
    conv[1][:6] = False
    conv[2][list(second)] = False
    bs = combined(reps={b: replicates(np.tile(BASE[b], (N, 1)), conv[b]) for b in BASE})
    iv = record(bs, "v_Q")["interval"]
    assert (iv["failed"], iv["available"]) == (failed, available)
    assert (iv["lo"] is None) is not available


def test_missing_coefficient_fails_only_the_quantities_that_use_it():
    params = np.tile(BASE[1], (N, 1))
    params[:20, NAMES.index("QvRR")] = np.nan
    bs = combined(reps={1: replicates(params), 2: replicates(np.tile(BASE[2], (N, 1)))})
    assert record(bs, "imb_queen_vs_rooks")["interval"]["failed"] == 20
    assert record(bs, "v_Q")["interval"]["failed"] == 0


@pytest.mark.parametrize("band", [1, 2])
def test_insufficient_in_any_band_is_insufficient(band):
    points = {b: point(BASE[b], ("queen_vs_rooks",) if b == band else ()) for b in BASE}
    bs = combined(points=points)
    for q in ("imb_queen_vs_rooks", "dep_queen_vs_rooks"):
        rec = record(bs, q)
        assert rec["insufficient_data"] and np.isnan(rec["point"])
        assert not rec["interval"]["available"]
        assert rec["interval"]["unavailable_reason"] == "insufficient data"
    assert not record(bs, "imb_exchange")["insufficient_data"]
    assert record(bs, "v_Q")["point"] == pytest.approx(1.575 / 0.25)


def test_point_fit_that_failed_in_one_band_gives_no_value():
    bs = combined(points={1: point(BASE[1]), 2: point(BASE[2], converged=False)})
    rec = record(bs, "v_N")
    assert rec["fit_failed"] and not rec["interval"]["available"]

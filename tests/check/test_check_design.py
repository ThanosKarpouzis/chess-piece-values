"""Design matrix of spec 6.1 on a handmade frame."""

import numpy as np
import pandas as pd
import pytest

from piecevalue_check.design import (build_design, column_names, exch, mvr, net,
                                     phase_bin_from_nonpawn, qvrr)

REPLICATE_COLUMNS = [
    "const", "dP", "dN", "dB", "dR", "dQ", "dP_R", "dN_R", "dB_R", "dR_R", "dQ_R",
    "dP_M", "dN_M", "dB_M", "dR_M", "dQ_M", "dP_L", "dN_L", "dB_L", "dR_L", "dQ_L",
    "BP", "EXCH", "MvR", "QvRR", "dRating", "STM", "Mid", "Light", "Class", "Clock"]


def _frame():
    # dP dN dB dR dQ BP phase stm cls rating_diff clock result
    data = [
        (1, -1, 0, 1, 0, 0, 0, 1, 0, 150, 0.5, 1.0),     # EXCH +1 (N for R)
        (0, 1, 0, -1, 0, 1, 1, 0, 1, -40, -0.25, 0.0),   # EXCH -1 (mirror)
        (2, 0, -1, 1, 0, 0, 2, 1, 1, 0, 0.0, 0.5),       # EXCH +1 (B for R)
        (0, 1, 1, -1, 0, -1, 1, 0, 0, 230, 1.0, 1.0),    # MvR +1
        (-1, -2, 0, 1, 0, 0, 2, 1, 0, -100, np.nan, 0.0),  # MvR -1, missing clock
        (0, 0, 0, -2, 1, 0, 0, 0, 1, 5, 3.0, 0.5),       # QvRR +1
        (0, 0, 0, 2, -1, 0, 2, 1, 0, -5, -3.0, 1.0),     # QvRR -1
        (0, 1, 0, -1, 1, 0, 1, 0, 0, 0, 0.0, 0.0),       # dQ != 0: no pattern
        (0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0.0, 0.5),        # balanced
    ]
    cols = ["dP", "dN", "dB", "dR", "dQ", "BP", "phase", "stm", "cls", "rating_diff",
            "clock", "result"]
    df = pd.DataFrame(data, columns=cols)
    df["clock"] = df["clock"].astype(np.float32)
    df["game"] = np.arange(len(df)) // 2
    return df


def test_column_names_match_replicate_files():
    assert column_names() == REPLICATE_COLUMNS
    no_class = column_names(class_terms=False)
    assert "Class" not in no_class and not any(c.endswith("_R") for c in no_class)
    assert "Clock" not in column_names(clock=False)
    assert "const" not in column_names(const=False)


def test_derivations():
    df = _frame()
    d = build_design(df, clock=False)
    f = d.frame()
    assert list(f.columns) == [c for c in REPLICATE_COLUMNS if c != "Clock"]
    assert f["EXCH"].tolist() == [1, -1, 1, 0, 0, 0, 0, 0, 0]
    assert f["MvR"].tolist() == [0, 0, 0, 1, -1, 0, 0, 0, 0]
    assert f["QvRR"].tolist() == [0, 0, 0, 0, 0, 1, -1, 0, 0]
    # Mutually exclusive
    assert (f[["EXCH", "MvR", "QvRR"]].abs().sum(axis=1) <= 1).all()
    assert f["Mid"].tolist() == [0, 1, 0, 1, 0, 0, 0, 1, 0]
    assert f["Light"].tolist() == [0, 0, 1, 0, 1, 0, 1, 0, 0]
    assert f["Class"].tolist() == df["cls"].tolist()
    assert f["STM"].tolist() == df["stm"].tolist()
    np.testing.assert_allclose(f["dRating"], df["rating_diff"] / 100)
    for p in "PNBRQ":
        np.testing.assert_array_equal(f[f"d{p}_R"], df[f"d{p}"] * df["cls"])
        np.testing.assert_array_equal(f[f"d{p}_M"], df[f"d{p}"] * (df["phase"] == 1))
        np.testing.assert_array_equal(f[f"d{p}_L"], df[f"d{p}"] * (df["phase"] == 2))
    assert (f["const"] == 1).all()
    np.testing.assert_array_equal(d.y, df["result"])
    np.testing.assert_array_equal(d.game, df["game"])
    assert d.n_dropped_clock == 0 and d.row_mask.all()


def test_clock_drops_missing_rows_only_when_used():
    df = _frame()
    with_clock = build_design(df, clock=True)
    assert with_clock.n_dropped_clock == 1
    assert with_clock.X.shape == (8, 31)
    assert not with_clock.row_mask[4]
    np.testing.assert_allclose(with_clock.frame()["Clock"], df["clock"].drop(index=4))
    without = build_design(df, clock=False)
    assert without.X.shape == (9, 30)


def test_no_class_terms():
    d = build_design(_frame(), class_terms=False)
    assert d.names == [c for c in REPLICATE_COLUMNS if not c.endswith("_R") and c != "Class"]
    assert d.X.shape[1] == 25


def test_pattern_helpers_and_net():
    assert exch(0, 1, -1) == 1 and exch(0, -1, 1) == -1 and exch(0, 1, -2) == 0
    assert mvr(0, -1, 2) == 1 and mvr(0, 1, -2) == -1 and mvr(1, -1, 2) == 0
    assert qvrr(1, -2, 0) == 1 and qvrr(-1, 2, 0) == -1 and qvrr(1, -2, 1) == 0
    df = _frame()
    expected = df.dP + 3 * df.dN + 3 * df.dB + 5 * df.dR + 9 * df.dQ
    np.testing.assert_array_equal(net(df), expected)


def test_phase_bins():
    assert phase_bin_from_nonpawn([62, 41, 40, 21, 20, 0]).tolist() == [0, 0, 1, 1, 2, 2]


def test_bad_codes_refused():
    df = _frame()
    df.loc[0, "phase"] = 3
    with pytest.raises(ValueError):
        build_design(df)
    df = _frame()
    df.loc[0, "result"] = 0.25
    with pytest.raises(ValueError):
        build_design(df)


def test_synthetic_frame_shapes(make_rows):
    rows = make_rows(500, seed=2, clock_missing=0.1)
    d = build_design(rows)
    assert d.X.shape[1] == 31
    assert d.X.shape[0] == len(rows) - d.n_dropped_clock
    assert d.n_dropped_clock > 0

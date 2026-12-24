import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import model as M

ROOT = Path(__file__).resolve().parents[1]
MIX = {"wR": 0.5, "wM": 0.25, "wL": 0.25}


# --------------------------------------------------------------------------- synthetic data


def synth_positions(n_games, rng, per_game=2):
    n = n_games * per_game
    game = np.repeat(np.arange(n_games, dtype=np.int64) + 30 * M.GAME_INDEX_STRIDE, per_game)
    gi = np.repeat(np.arange(n_games), per_game)
    cls = rng.integers(0, 2, n_games)[gi]
    rd = np.round(rng.normal(0, 150, n_games)).astype(np.int32)[gi]

    def small(vals, probs):
        return rng.choice(np.array(vals, dtype=np.int8), size=n, p=probs)

    return pd.DataFrame({
        "game": game,
        "dP": small([-3, -2, -1, 0, 1, 2, 3], [.05, .1, .2, .3, .2, .1, .05]),
        "dN": small([-1, 0, 1], [.2, .6, .2]),
        "dB": small([-1, 0, 1], [.2, .6, .2]),
        "dR": small([-2, -1, 0, 1, 2], [.05, .2, .5, .2, .05]),
        "dQ": small([-1, 0, 1], [.15, .7, .15]),
        "BP": small([-1, 0, 1], [.15, .7, .15]),
        "phase": small([0, 1, 2], [.5, .3, .2]),
        "stm": small([0, 1], [.5, .5]),
        "cls": cls.astype(np.int8),
        "rating_diff": rd,
        "clock": np.round(rng.uniform(-3, 3, n) / 0.025) * 0.025,
    })


def true_beta(names, rng):
    b = rng.normal(0, 0.1, len(names))
    base = {"const": 0.05, "dP": 0.5, "dN": 1.4, "dB": 1.5, "dR": 2.2, "dQ": 4.0,
            "BP": 0.3, "EXCH": 0.2, "MvR": -0.3, "QvRR": 0.25, "dRating": 0.4,
            "STM": 0.05, "Clock": 0.3}
    for k, v in base.items():
        b[names.index(k)] = v
    return b


def simulate_y(p, rng):
    """y in {0, 0.5, 1} with E[y] = p: draw probability 0.4 min(p, 1 - p)."""
    delta = 0.4 * np.minimum(p, 1 - p)
    u = rng.random(len(p))
    win = p - delta / 2
    return np.where(u < win, 1.0, np.where(u < win + delta, 0.5, 0.0))


def logistic(z):
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------- design


def test_design_columns_fixed_order():
    names = M.design_columns()
    assert len(names) == 31 and names == M.PRIMARY_COLUMNS
    assert names[:6] == ("const", "dP", "dN", "dB", "dR", "dQ")
    assert names[6:11] == ("dP_R", "dN_R", "dB_R", "dR_R", "dQ_R")
    assert names[11:16] == ("dP_M", "dN_M", "dB_M", "dR_M", "dQ_M")
    assert names[16:21] == ("dP_L", "dN_L", "dB_L", "dR_L", "dQ_L")
    assert names[21:] == ("BP", "EXCH", "MvR", "QvRR", "dRating", "STM", "Mid", "Light",
                          "Class", "Clock")
    no_cls = M.design_columns(class_terms=False)
    assert len(no_cls) == 25 and "Class" not in no_cls and not any(n.endswith("_R") for n in no_cls)
    assert M.design_columns(clock=False) == names[:-1]


@pytest.mark.parametrize("d, expect", [
    # (dN, dB, dR, dQ) -> (EXCH, MvR, QvRR)
    ((-1, 0, 1, 0), (1, 0, 0)),
    ((0, -1, 1, 0), (1, 0, 0)),
    ((1, 0, -1, 0), (-1, 0, 0)),
    ((0, 1, -1, 0), (-1, 0, 0)),
    ((2, 0, -1, 0), (0, 1, 0)),
    ((1, 1, -1, 0), (0, 1, 0)),
    ((-1, -1, 1, 0), (0, -1, 0)),
    ((0, -2, 1, 0), (0, -1, 0)),
    ((0, 0, -2, 1), (0, 0, 1)),
    ((1, -1, -2, 1), (0, 0, 1)),
    ((0, 0, 2, -1), (0, 0, -1)),
    ((-1, 0, 1, 1), (0, 0, 0)),   # exchange pattern but queens unequal
    ((-2, 0, 1, 0), (0, -1, 0)),  # rook against two knights: mirror of MvR
    ((-1, 0, 2, 0), (0, 0, 0)),
    ((0, 0, -1, 1), (0, 0, 0)),
    ((0, 0, 0, 0), (0, 0, 0)),
])
def test_imbalance_indicators_hand_cases(d, expect):
    dN, dB, dR, dQ = d
    ind = M.imbalance_indicators([dN], [dB], [dR], [dQ])
    got = (int(ind["EXCH"][0]), int(ind["MvR"][0]), int(ind["QvRR"][0]))
    assert got == expect


def test_imbalance_indicators_ignore_pawns_and_exclusive():
    rng = np.random.default_rng(1)
    df = synth_positions(5000, rng)
    X, names = M.design_matrix(df)
    idx = {n: i for i, n in enumerate(names)}
    nz = sum((X[:, idx[c]] != 0).astype(int) for c in ("EXCH", "MvR", "QvRR"))
    assert nz.max() == 1
    df2 = df.assign(dP=(df["dP"] + 3).astype(np.int8))
    X2, _ = M.design_matrix(df2)
    for c in ("EXCH", "MvR", "QvRR", "BP"):
        assert np.array_equal(X[:, idx[c]], X2[:, idx[c]])


def test_design_matrix_values_one_row():
    df = pd.DataFrame({"dP": [2], "dN": [-1], "dB": [0], "dR": [1], "dQ": [0], "BP": [-1],
                       "phase": [2], "stm": [1], "cls": [1], "rating_diff": [-250],
                       "clock": [0.5]})
    X, names = M.design_matrix(df)
    row = dict(zip(names, X[0]))
    assert row["const"] == 1 and row["dP"] == 2 and row["dN"] == -1 and row["dR"] == 1
    assert row["dP_R"] == 2 and row["dN_R"] == -1 and row["dR_R"] == 1
    assert row["dP_M"] == 0 and row["dR_M"] == 0
    assert row["dP_L"] == 2 and row["dN_L"] == -1
    assert row["BP"] == -1 and row["EXCH"] == 1 and row["MvR"] == 0 and row["QvRR"] == 0
    assert row["dRating"] == -2.5 and row["STM"] == 1 and row["Mid"] == 0 and row["Light"] == 1
    assert row["Class"] == 1 and row["Clock"] == 0.5


def test_design_matrix_null_clock_raises_unless_no_clock():
    df = pd.DataFrame({"dP": [0, 1], "dN": [0, 0], "dB": [0, 0], "dR": [0, 0], "dQ": [0, 0],
                       "BP": [0, 0], "phase": [0, 1], "stm": [0, 1], "cls": [0, 1],
                       "rating_diff": [0, 10], "clock": [0.1, np.nan]})
    with pytest.raises(ValueError, match="null Clock"):
        M.design_matrix(df)
    X, names = M.design_matrix(df, clock=False)
    assert X.shape == (2, 30)


# --------------------------------------------------------------------------- fitting


def test_recovers_known_coefficients():
    rng = np.random.default_rng(20261220)
    df = synth_positions(100_000, rng)
    X, names = M.design_matrix(df)
    beta = true_beta(list(names), rng)
    y = simulate_y(logistic(X @ beta), rng)
    fit = M.fit_glm(X, y, cov="cluster", groups=df["game"].to_numpy())
    assert fit.converged and 3 <= fit.iterations <= 100 and fit.error is None
    z = (fit.params - beta) / fit.bse
    assert np.abs(z).max() < 5
    assert np.abs(fit.params - beta).max() < 0.1
    # model-based covariance is available too and of the same size here
    fit_m = M.fit_glm(X, y, cov="model")
    assert np.allclose(fit_m.params, fit.params)
    assert np.all(np.abs(np.log(fit_m.bse / fit.bse)) < 0.5)


def test_integer_freq_weights_equal_row_duplication():
    rng = np.random.default_rng(7)
    df = synth_positions(3000, rng)
    X, names = M.design_matrix(df)
    y = simulate_y(logistic(X @ true_beta(list(names), rng)), rng)
    game = df["game"].to_numpy()
    _, inv = np.unique(game, return_inverse=True)
    gw = rng.multinomial(inv.max() + 1, np.full(inv.max() + 1, 1 / (inv.max() + 1)))
    w = gw[inv].astype(float)
    assert (w == 0).any() and (w > 1).any()
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    a = M.fit_glm(X, y, freq_weights=w)
    b = M.fit_glm(X[rep], y[rep])
    assert a.converged and b.converged
    assert a.n_rows == int((w > 0).sum()) and b.n_rows == len(rep)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-7, atol=1e-8)
    # model-based covariance matches as well (frequency weights count as observations)
    a2 = M.fit_glm(X, y, freq_weights=w, cov="model")
    b2 = M.fit_glm(X[rep], y[rep], cov="model")
    np.testing.assert_allclose(a2.bse, b2.bse, rtol=1e-6)


def test_fractional_y_equals_split_draws():
    rng = np.random.default_rng(11)
    df = synth_positions(3000, rng)
    X, names = M.design_matrix(df)
    y = simulate_y(logistic(X @ true_beta(list(names), rng)), rng)
    draws = np.flatnonzero(y == 0.5)
    assert draws.size > 100
    # each draw becomes a win and a loss, each with weight 1/2
    X2 = np.vstack([X, X[draws]])
    y2 = np.concatenate([y, np.zeros(draws.size)])
    y2[draws] = 1.0
    w2 = np.ones(len(y2))
    w2[draws] = 0.5
    w2[len(y):] = 0.5
    a = M.fit_glm(X, y)
    b = M.fit_glm(X2, y2, freq_weights=w2)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-7, atol=1e-8)


def test_fit_glm_input_checks():
    X = np.ones((4, 1))
    y = np.array([0, 1, 0.5, 1.0])
    with pytest.raises(ValueError):
        M.fit_glm(X, y, freq_weights=[1, 1, 1, -1])
    with pytest.raises(ValueError):
        M.fit_glm(X, y, cov="cluster")
    with pytest.raises(ValueError):
        M.fit_glm(X, y, freq_weights=[1, 1, 1, 1], cov="cluster", groups=[0, 0, 1, 1])


# --------------------------------------------------------------------------- derived


def hand_params():
    names = list(M.PRIMARY_COLUMNS)
    b = np.zeros(len(names))
    vals = {
        "dP": 0.4, "dP_R": 0.2, "dP_M": 0.4, "dP_L": 0.8,    # B_P = 0.8
        "dN": 2.0, "dN_R": 0.4, "dN_M": 0.0, "dN_L": 0.4,    # B_N = 2.3
        "dB": 2.2, "dB_R": 0.0, "dB_M": 0.4, "dB_L": 0.4,    # B_B = 2.4
        "dR": 3.6, "dR_R": 0.4, "dR_M": 0.4, "dR_L": 0.0,    # B_R = 3.9
        "dQ": 7.0, "dQ_R": 0.8, "dQ_M": 0.4, "dQ_L": 0.4,    # B_Q = 7.6
        "BP": 0.4, "EXCH": 0.08, "MvR": -0.16, "QvRR": 0.24,
        "const": 9.0, "dRating": 9.0, "Clock": 9.0, "Class": 9.0, "Mid": 9.0,
    }
    for k, v in vals.items():
        b[names.index(k)] = v
    return b, tuple(names)


HAND = {
    "B_P": 0.8, "B_N": 2.3, "B_B": 2.4, "B_R": 3.9, "B_Q": 7.6,
    "v_N": 2.875, "v_B": 3.0, "v_R": 4.875, "v_Q": 9.5,
    "imb_bishop_pair": 0.5,
    "imb_exchange": 2.0375,      # (3.9 - 2.35 + 0.08) / 0.8
    "imb_minors_vs_rook": 0.8,   # (2.3 + 2.4 - 3.9 - 0.16) / 0.8
    "imb_queen_vs_rooks": 0.05,  # (7.6 - 7.8 + 0.24) / 0.8
    "dep_bishop_pair": 0.5, "dep_exchange": 0.1, "dep_minors_vs_rook": -0.2,
    "dep_queen_vs_rooks": 0.3,
    "ratio_B_N": 2.4 / 2.3, "ratio_R_N": 3.9 / 2.3, "ratio_Q_N": 7.6 / 2.3,
}


def test_derived_quantities_hand_checked():
    b, names = hand_params()
    d = M.derived_quantities(b, names, MIX)
    assert tuple(d) == M.DERIVED_NAMES
    assert set(HAND) == set(M.DERIVED_NAMES)
    for k, v in HAND.items():
        assert d[k] == pytest.approx(v, abs=1e-12), k


def test_derived_quantities_vectorised_and_no_class_design():
    b, names = hand_params()
    reps = np.vstack([b, 2 * b, b + 0.01])
    d = M.derived_quantities(reps, names, MIX)
    for r in range(3):
        one = M.derived_quantities(reps[r], names, MIX)
        for k in M.DERIVED_NAMES:
            assert d[k][r] == pytest.approx(one[k], rel=1e-12)
    # without class terms the R slopes are absent: B_P = 0.4 + 0.25*0.4 + 0.25*0.8 = 0.7
    keep = [i for i, n in enumerate(names) if not n.endswith("_R") and n != "Class"]
    d2 = M.derived_quantities(b[keep], tuple(names[i] for i in keep), MIX)
    assert d2["B_P"] == pytest.approx(0.7)
    assert d2["v_N"] == pytest.approx((2.0 + 0.1) / 0.7)


def test_mask_insufficient():
    b, names = hand_params()
    d = M.derived_quantities(b, names, MIX)
    ok = M.PatternCheck(300, 300.0, True, True, True)
    bad = M.PatternCheck(10, 10.0, True, False, False)
    sp = {"bishop_pair": ok, "exchange": bad, "minors_vs_rook": ok, "queen_vs_rooks": ok}
    m = M.mask_insufficient(d, sp)
    assert np.isnan(m["imb_exchange"]) and np.isnan(m["dep_exchange"])
    assert m["imb_bishop_pair"] == d["imb_bishop_pair"] and m["v_R"] == d["v_R"]


# --------------------------------------------------------------------------- sparse rule


def sparse_case(n_games, results=None, positions_per_game=2):
    game = np.repeat(np.arange(n_games), positions_per_game)
    if results is None:
        results = np.resize([1.0, 0.0, 0.5], n_games)
    result = np.repeat(results, positions_per_game)
    # pattern shows at one position of each game only
    ind = np.zeros(len(game))
    ind[::positions_per_game] = 1
    zeros = np.zeros(len(game))
    return game, result, {"BP": ind, "EXCH": zeros, "MvR": -ind, "QvRR": zeros}


def test_sparse_300_vs_299_games():
    s = M.sparse_patterns(*sparse_case(300))
    assert s["bishop_pair"].n_games == 300 and s["bishop_pair"].sufficient
    assert s["minors_vs_rook"].sufficient  # -1 counts as showing the pattern
    assert s["exchange"].n_games == 0 and not s["exchange"].sufficient
    s = M.sparse_patterns(*sparse_case(299))
    assert s["bishop_pair"].n_games == 299 and not s["bishop_pair"].sufficient


def test_sparse_missing_black_or_white_win():
    s = M.sparse_patterns(*sparse_case(1000, results=np.resize([1.0, 0.5], 1000)))
    c = s["bishop_pair"]
    assert c.white_win and not c.black_win and not c.sufficient
    s = M.sparse_patterns(*sparse_case(1000, results=np.resize([0.0, 0.5], 1000)))
    assert not s["bishop_pair"].white_win and not s["bishop_pair"].sufficient


def test_sparse_with_weights_counts_distinct_present_games():
    game, result, ind = sparse_case(301)
    w = np.ones(len(game))
    w[game == 5] = 0
    w[game == 6] = 0
    w[game == 7] = 4
    s = M.sparse_patterns(game, result, ind, freq_weights=w)
    assert s["bishop_pair"].n_games == 299 and not s["bishop_pair"].sufficient
    assert s["bishop_pair"].n_games_weighted == 299 + 3
    # the only Black win removed by weight 0 -> insufficient
    results = np.full(400, 1.0)
    results[10] = 0.0
    game, result, ind = sparse_case(400, results=results)
    w = np.where(game == 10, 0.0, 1.0)
    assert M.sparse_patterns(game, result, ind)["bishop_pair"].sufficient
    assert not M.sparse_patterns(game, result, ind, freq_weights=w)["bishop_pair"].black_win


def test_sparse_accepts_design_matrix():
    rng = np.random.default_rng(3)
    df = synth_positions(2000, rng)
    X, names = M.design_matrix(df)
    y = np.resize([1.0, 0.0, 0.5], len(df))
    s1 = M.sparse_patterns(df["game"], y, (X, names))
    ind = M.imbalance_indicators(df["dN"], df["dB"], df["dR"], df["dQ"])
    ind["BP"] = df["BP"].to_numpy()
    s2 = M.sparse_patterns(df["game"], y, ind)
    assert s1 == s2


# --------------------------------------------------------------------------- reference mix


@pytest.fixture
def mix_root(tmp_path):
    src = json.loads((ROOT / "manifests" / "2025-09-reference-mix.json").read_text())

    def write(doc=None, raw=None):
        p = tmp_path / "manifests" / "2025-09-reference-mix.json"
        p.parent.mkdir(exist_ok=True)
        if raw is not None:
            p.write_bytes(raw)
        else:
            p.write_text(json.dumps(doc))
        return tmp_path

    return src, write


def test_reference_mix_loads_real_file():
    mix = M.load_reference_mix(ROOT)
    raw = (ROOT / "manifests" / "2025-09-reference-mix.json").read_bytes()
    assert mix["sha256"] == hashlib.sha256(raw).hexdigest()
    assert mix["path"] == "manifests/2025-09-reference-mix.json"
    assert 0 < mix["wR"] < 1 and 0 < mix["wM"] < 1 and 0 < mix["wL"] < 1


def test_reference_mix_missing(tmp_path):
    with pytest.raises(M.ReferenceMixFileError, match="missing"):
        M.load_reference_mix(tmp_path)


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d.update(month="2024-09"), "month"),
    (lambda d: d.pop("month"), "month"),
    (lambda d: d.update(role="holdout"), "role"),
    (lambda d: d.update(allow_dirty=True), "allow_dirty"),
    (lambda d: d.pop("allow_dirty"), "allow_dirty"),
    (lambda d: d["code_commit"].update(dirty=True), "dirty"),
    (lambda d: d["code_commit"].update(dirty=None), "dirty"),
    (lambda d: d.pop("code_commit"), "dirty"),
    (lambda d: d.update(allow_incomplete=True), "allow_incomplete"),
    (lambda d: d["games_per_band"].update({"3": 249_999}), "incomplete"),
    (lambda d: d.update(wR=1.5), "wR"),
    (lambda d: d.update(wM=None), "wM"),
    (lambda d: d.update(wM=0.6, wL=0.6), "exceeds"),
])
def test_reference_mix_refusals(mix_root, mutate, match):
    src, write = mix_root
    doc = copy.deepcopy(src)
    mutate(doc)
    root = write(doc)
    with pytest.raises(M.ReferenceMixFileError, match=match):
        M.load_reference_mix(root)


def test_reference_mix_bad_json_and_success_copy(mix_root):
    src, write = mix_root
    with pytest.raises(M.ReferenceMixFileError, match="JSON"):
        M.load_reference_mix(write(raw=b"{not json"))
    root = write(src)
    mix = M.load_reference_mix(root)
    assert mix["wR"] == src["wR"] and mix["wM"] == src["wM"] and mix["wL"] == src["wL"]
    assert issubclass(M.ReferenceMixFileError, M.ReferenceMixError)


# --------------------------------------------------------------------------- loading


GAME_SCHEMA = pa.schema([
    ("game", pa.int64()), ("band", pa.int8()), ("cls", pa.int8()), ("rating_diff", pa.int32()),
    ("result", pa.float32()), ("n_plies", pa.int16()),
    ("white_player", pa.int64()), ("black_player", pa.int64()),
])
POS_SCHEMA = pa.schema([
    ("game", pa.int64()), ("ply", pa.int16()), ("plies_to_end", pa.int16()),
    ("dP", pa.int8()), ("dN", pa.int8()), ("dB", pa.int8()), ("dR", pa.int8()),
    ("dQ", pa.int8()), ("BP", pa.int8()), ("phase", pa.int8()), ("stm", pa.int8()),
    ("clock", pa.float32()), ("promoted", pa.bool_()), ("anchor", pa.bool_()),
])


def write_shard(root, month, name, games, positions):
    for kind, rows, schema in (("games", games, GAME_SCHEMA), ("positions", positions, POS_SCHEMA)):
        d = root / "data" / kind / month
        d.mkdir(parents=True, exist_ok=True)
        cols = {f.name: [r[i] for r in rows] for i, f in enumerate(schema)}
        pq.write_table(pa.table(cols, schema=schema), d / name)


def pos_row(game, ply, clock, dN=0):
    return (game, ply, 30, 0, dN, 0, 0, 0, 0, 1, ply % 2, clock, False, False)


def test_load_band_null_clock_and_s5_separate(tmp_path):
    s = M.GAME_INDEX_STRIDE
    g1, g2, g3 = 3 * s + 1, 3 * s + 2, 3 * s + 3
    write_shard(tmp_path, "2025-09", "shard-00003.parquet",
                [(g1, 7, 0, 10, 1.0, 50, 11, 12), (g2, 7, 1, -5, 0.5, 60, 13, 11),
                 (g3, 2, 0, 0, 0.0, 70, None, None)],
                [pos_row(g1, 20, 0.5), pos_row(g1, 40, None), pos_row(g2, 30, -0.25, dN=1),
                 pos_row(g3, 22, 0.0)])
    g5 = 3 * s + 9
    write_shard(tmp_path, "2025-09", "s5-shard-00003.parquet",
                [(g5, 7, 0, 0, 1.0, 40, 21, 22)], [pos_row(g5, 20, 1.0)])
    d = M.load_band(tmp_path, "2025-09", 7)
    assert d.shards == (3,) and d.sample == "main"
    assert d.n_null_clock == 1 and d.n_excluded_null_clock == 1
    assert list(d.positions["game"]) == [g1, g2]
    assert set(d.positions["shard"]) == {3}
    assert list(d.positions["cls"]) == [0, 1] and list(d.positions["result"]) == [1.0, 0.5]
    assert d.positions["white_player"].tolist() == [11, 13]
    assert list(d.games["game"]) == [g1, g2]
    kept = M.load_band(tmp_path, "2025-09", 7, drop_null_clock=False)
    assert len(kept.positions) == 3 and kept.n_excluded_null_clock == 0
    s5 = M.load_band(tmp_path, "2025-09", 7, sample="s5")
    assert list(s5.positions["game"]) == [g5] and s5.sample == "s5"
    desc = M.describe_band(d)
    assert desc["games"] == 2 and desc["positions"] == 2 and desc["draw_rate"] == 0.5
    assert desc["positions_excluded_null_clock"] == 1
    with pytest.raises(ValueError):
        M.load_band(tmp_path, "2025-09", 7, shards=[4])


def test_load_band_rejects_orphan_positions(tmp_path):
    s = M.GAME_INDEX_STRIDE
    write_shard(tmp_path, "2025-09", "shard-00003.parquet",
                [(3 * s + 1, 7, 0, 10, 1.0, 50, 1, 2)],
                [pos_row(3 * s + 1, 20, 0.5), pos_row(3 * s + 2, 20, 0.5)])
    with pytest.raises(ValueError, match="no game"):
        M.load_band(tmp_path, "2025-09", 7)


# --------------------------------------------------------------------------- real data smoke


def test_smoke_real_shard_band7():
    files = M.shard_files(ROOT, "2025-09")
    if not files:
        pytest.skip("no committed 2025-09 rows")
    shard = min(files)
    t0 = time.perf_counter()
    mix = M.load_reference_mix(ROOT)
    d = M.load_band(ROOT, "2025-09", 7, shards=[shard])
    assert d.n_null_clock == 0
    assert len(d.games) == 15_625 and len(d.positions) > 10_000
    assert d.positions["white_player"].notna().all()
    f = M.fit_model(d.positions, mix, cov="cluster")
    assert f.fit.converged and f.fit.error is None
    assert len(f.fit.params) == 31 and np.isfinite(f.fit.params).all()
    assert np.isfinite(f.fit.bse).all()
    assert tuple(f.derived) == M.DERIVED_NAMES
    assert f.n_games == d.positions["game"].nunique()
    assert time.perf_counter() - t0 < 30


# --------------------------------------------------------------------------- review fixes


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    pytest.skip("no /proc/self/status")


def test_repeated_fits_keep_memory_flat():
    rng = np.random.default_rng(21)
    df = synth_positions(40_000, rng)
    X, names = M.design_matrix(df)
    y = simulate_y(logistic(X @ true_beta(list(names), rng)), rng)
    M.fit_glm(X, y)  # warm-up: allocator and imports
    before = rss_mb()
    for _ in range(5):
        w = rng.integers(0, 3, len(y) // 2).repeat(2).astype(float)
        assert M.fit_glm(X, y, freq_weights=w).converged
    # without releasing statsmodels' reference cycles this grows by about 100 MB per fit
    assert rss_mb() - before < 120


def test_pearson_covariance_matches_x2_scale_fit():
    import statsmodels.api as sm
    rng = np.random.default_rng(5)
    df = synth_positions(20_000, rng)
    X, names = M.design_matrix(df)
    y = simulate_y(logistic(X @ true_beta(list(names), rng)), rng)
    g = df["game"].to_numpy()
    kw = dict(method="IRLS", tol=1e-8, maxiter=100, scale="X2")
    old = sm.GLM(y, X, family=sm.families.Binomial()).fit(**kw)
    old_c = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": g}, **kw)
    new = M.fit_glm(X, y, cov="model")
    new_c = M.fit_glm(X, y, cov="cluster", groups=g)
    np.testing.assert_allclose(new.params, old.params, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(new.bse, old.bse, rtol=1e-7)
    np.testing.assert_allclose(new_c.bse, old_c.bse, rtol=1e-7)
    assert new.scale == pytest.approx(old.scale, rel=1e-9)
    assert new.iterations <= int(old.fit_history["iteration"])
    warm = M.fit_glm(X, y, start_params=new.params)
    assert warm.converged and warm.iterations < new.iterations
    np.testing.assert_allclose(warm.params, new.params, rtol=1e-7, atol=1e-9)


def small_problem(n_games=2000, seed=9):
    rng = np.random.default_rng(seed)
    df = synth_positions(n_games, rng)
    X, names = M.design_matrix(df)
    y = simulate_y(logistic(X @ true_beta(list(names), rng)), rng)
    return df, X, names, y


def test_rank_deficient_duplicate_and_combination():
    _, X, names, y = small_problem()
    dup = np.column_stack([X, X[:, 3]])
    f = M.fit_glm(dup, y, cov="model")
    assert not f.converged and f.error == "rank deficient" and np.isnan(f.params).all()
    comb = np.column_stack([X, X[:, 1] + 2 * X[:, 4]])
    assert M.fit_glm(comb, y).error == "rank deficient"


def test_rank_deficient_fewer_rows_than_columns():
    _, X, names, y = small_problem()
    f = M.fit_glm(X[:20], y[:20])
    assert not f.converged and f.error == "rank deficient"
    w = np.zeros(len(y))
    w[:25] = 2
    assert M.fit_glm(X, y, freq_weights=w).error == "rank deficient"
    assert M.fit_glm(X, y, freq_weights=np.zeros(len(y))).error == "no rows"


def test_zero_phase_interaction_column_gives_nan_slope():
    df, X, names, y = small_problem()
    keep = ~((df["phase"] == 2) & (df["dQ"] != 0)).to_numpy()  # no queen difference in light phase
    X, y = X[keep], y[keep]
    j = names.index("dQ_L")
    assert (X[:, j] == 0).all()
    f = M.fit_glm(X, y, cov="model")
    assert f.converged and f.error is None and f.zero_columns == (j,)
    assert np.isnan(f.params[j]) and np.isnan(f.bse[j])
    assert np.isfinite(np.delete(f.params, j)).all() and np.isfinite(np.delete(f.bse, j)).all()
    d = M.derived_quantities(f.params, names, MIX)
    for q in ("B_Q", "v_Q", "imb_queen_vs_rooks", "ratio_Q_N"):
        assert np.isnan(d[q]), q
    for q in ("B_P", "v_N", "v_R", "imb_exchange", "imb_bishop_pair"):
        assert np.isfinite(d[q]), q
    # same coefficients as fitting without that column
    g = M.fit_glm(np.delete(X, j, axis=1), y)
    np.testing.assert_allclose(np.delete(f.params, j), g.params, rtol=1e-10, atol=1e-12)


def test_zero_imbalance_column_gives_nan_imbalance():
    df, X, names, y = small_problem()
    j = names.index("QvRR")
    keep = X[:, j] == 0
    f = M.fit_glm(X[keep], y[keep])
    assert f.converged and f.zero_columns == (j,)
    d = M.derived_quantities(f.params, names, MIX)
    assert np.isnan(d["imb_queen_vs_rooks"]) and np.isnan(d["dep_queen_vs_rooks"])
    assert np.isfinite(d["v_Q"]) and np.isfinite(d["imb_exchange"])
    reps = np.vstack([f.params, f.params])
    dr = M.derived_quantities(reps, names, MIX)
    assert np.isnan(dr["imb_queen_vs_rooks"]).all() and np.isfinite(dr["v_Q"]).all()


def test_non_finite_input_is_a_failed_fit():
    _, X, names, y = small_problem()
    X2 = X.copy()
    X2[5, 3] = np.nan
    assert M.fit_glm(X2, y).error == "non-finite input"
    y2 = y.copy()
    y2[0] = np.inf
    assert M.fit_glm(X, y2).error == "non-finite input"
    w = np.ones(len(y))
    w[1] = np.nan
    f = M.fit_glm(X, y, freq_weights=w)
    assert f.error == "non-finite input" and not f.converged


def test_separation_flag_and_distinct_warnings():
    rng = np.random.default_rng(2)
    x = rng.normal(size=400)
    X = np.column_stack([np.ones(400), x])
    y = (x > 0).astype(float)
    f = M.fit_glm(X, y)
    assert f.separation
    assert len(f.warnings) == len(set(f.warnings))
    _, X, names, y = small_problem()
    assert not M.fit_glm(X, y).separation


def test_single_thread_env():
    env = M.single_thread_env()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env[k] == "1"


def test_design_checks_phase_stm_and_clock_grid():
    base = {"dP": [0], "dN": [0], "dB": [0], "dR": [0], "dQ": [0], "BP": [0], "phase": [1],
            "stm": [1], "cls": [0], "rating_diff": [0], "clock": [np.float32(0.675)]}
    X, names = M.design_matrix(pd.DataFrame(base))
    assert X[0, names.index("Clock")] == round(0.675 / 0.025) * 0.025
    assert X[0, names.index("Clock")] != float(np.float32(0.675))
    with pytest.raises(ValueError, match="phase"):
        M.design_matrix(pd.DataFrame({**base, "phase": [3]}))
    with pytest.raises(ValueError, match="stm"):
        M.design_matrix(pd.DataFrame({**base, "stm": [2]}))
    with pytest.raises(ValueError, match="BP"):
        M.design_matrix(pd.DataFrame({**base, "BP": [2]}))


def test_sparse_rejects_weights_varying_within_game():
    game, result, ind = sparse_case(10)
    w = np.ones(len(game))
    w[1] = 2  # second position of game 0
    with pytest.raises(ValueError, match="same game"):
        M.sparse_patterns(game, result, ind, freq_weights=w)
    order = np.random.default_rng(0).permutation(len(game))  # unsorted path
    with pytest.raises(ValueError, match="same game"):
        M.sparse_patterns(game[order], result[order], {k: v[order] for k, v in ind.items()},
                          freq_weights=w[order])
    w_ok = np.repeat(np.arange(10.0), 2)
    M.sparse_patterns(game[order], result[order], {k: v[order] for k, v in ind.items()},
                      freq_weights=w_ok[order])


def test_load_band_rejects_duplicate_game_ply(tmp_path):
    s = M.GAME_INDEX_STRIDE
    write_shard(tmp_path, "2025-09", "shard-00003.parquet",
                [(3 * s + 1, 7, 0, 10, 1.0, 50, 1, 2)],
                [pos_row(3 * s + 1, 20, 0.5), pos_row(3 * s + 1, 20, 0.5)])
    with pytest.raises(ValueError, match="game, ply"):
        M.load_band(tmp_path, "2025-09", 7)


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d.update(quota=1000), "quota"),
    (lambda d: d.update(quota=250000.0), "quota"),
    (lambda d: d["games_per_band"].update({"2": 250000.0}), "non-integer"),
    (lambda d: d.update(n_rapid=d["n_rapid"] + 1), "wR differs"),
    (lambda d: d.update(n_light=float(d["n_light"])), "counts"),
    (lambda d: d.pop("n_positions"), "counts"),
    (lambda d: d.update(wM=d["wM"] + 1e-9), "wM differs"),
])
def test_reference_mix_count_refusals(mix_root, mutate, match):
    src, write = mix_root
    doc = copy.deepcopy(src)
    mutate(doc)
    with pytest.raises(M.ReferenceMixFileError, match=match):
        M.load_reference_mix(write(doc))

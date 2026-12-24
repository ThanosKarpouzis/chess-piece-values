import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import model as M
from piecevalue import sensitivity as S

ROOT = Path(__file__).resolve().parents[1]
MONTH = "2025-09"
STRIDE = M.GAME_INDEX_STRIDE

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


def logistic(z):
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------- synthetic tree


def write_table(root, kind, month, name, df, schema):
    d = root / "data" / kind / month
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), d / name)


def synth_games(rng, shard, offset, n_per_band, bands=(2, 7)):
    rows = []
    i = offset
    for band in bands:
        for _ in range(n_per_band):
            top = band == M.N_BANDS - 1
            rows.append({
                "game": shard * STRIDE + i, "band": band, "cls": int(rng.random() < 0.35),
                "rating_diff": int(np.round(rng.normal(0, 250))),
                "result": float(rng.choice([0.0, 0.5, 1.0], p=[0.45, 0.1, 0.45])),
                "n_plies": int(rng.integers(30, 120)),
                "white_player": int(rng.integers(0, 40)) if top else None,
                "black_player": int(rng.integers(40, 80)) if top else None,
            })
            i += 1
    return pd.DataFrame(rows).sort_values("game").reset_index(drop=True)


def synth_positions(rng, games):
    rows = []
    for g in games["game"]:
        n = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
        for j in range(n):
            rows.append({
                "game": g, "ply": 16 + 14 * j, "plies_to_end": 20,
                "dP": int(rng.integers(-4, 5)), "dN": int(rng.integers(-1, 2)),
                "dB": int(rng.integers(-1, 2)), "dR": int(rng.choice([-2, -1, 0, 0, 1, 2])),
                "dQ": int(rng.choice([-1, 0, 0, 0, 1])), "BP": int(rng.integers(-1, 2)),
                "phase": int(rng.integers(0, 3)), "stm": j % 2,
                "clock": None if rng.random() < 0.03 else float(np.round(rng.uniform(-3, 3) / .025) * .025),
                "promoted": bool(rng.random() < 0.1), "anchor": False,
            })
    return pd.DataFrame(rows, columns=[f.name for f in POS_SCHEMA]).astype({"clock": "float64"})


def band_class_lines(shard, main, s5, rng):
    """A manifest line consistent with the files: selected = games written per band x class."""
    entries = []
    for band in range(M.N_BANDS):
        for cls in (0, 1):
            sel = int(((main["band"] == band) & (main["cls"] == cls)).sum())
            s5_sel = int(((s5["band"] == band) & (s5["cls"] == cls)).sum())
            entries.append({
                "band": band, "cls": cls, "selected": sel,
                "eligible": sel + int(rng.integers(0, 3 * sel + 2)),
                "s5": {"selected": s5_sel, "eligible": s5_sel + int(rng.integers(0, 2 * s5_sel + 2))},
            })
    return {"shard": shard, "month": MONTH, "filters_band_class": entries}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """Main shards 3, 5, 7; S5 shards 3 and 5 (plan ``s5_shards``); bands 2 and 7."""
    root = tmp_path_factory.mktemp("tree")
    rng = np.random.default_rng(11)
    (root / "manifests").mkdir()
    shutil.copy(ROOT / "manifests" / "2025-09-reference-mix.json", root / "manifests")
    lines, main, s5 = [], {}, {}
    for shard in (3, 5, 7):
        main[shard] = synth_games(rng, shard, 0, 400)
        write_table(root, "games", MONTH, f"shard-{shard:05d}.parquet", main[shard], GAME_SCHEMA)
        write_table(root, "positions", MONTH, f"shard-{shard:05d}.parquet",
                    synth_positions(rng, main[shard]), POS_SCHEMA)
        s5[shard] = synth_games(rng, shard, 100_000, 150) if shard != 7 else main[shard].iloc[:0]
        if shard != 7:
            write_table(root, "games", MONTH, f"s5-shard-{shard:05d}.parquet", s5[shard], GAME_SCHEMA)
            write_table(root, "positions", MONTH, f"s5-shard-{shard:05d}.parquet",
                        synth_positions(rng, s5[shard]), POS_SCHEMA)
        lines.append(band_class_lines(shard, main[shard], s5[shard], rng))
    (root / "manifests" / f"{MONTH}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (root / "manifests" / f"{MONTH}-plan.json").write_text(json.dumps({"month": MONTH, "s5_shards": [3, 5]}))
    return root, lines


def read_rows(root, sample="main", shards=None):
    files = M.shard_files(root, MONTH, sample)
    if shards is not None:
        files = {s: f for s, f in files.items() if s in shards}
    g = pd.concat([pd.read_parquet(a) for a, _ in files.values()], ignore_index=True)
    p = pd.concat([pd.read_parquet(b) for _, b in files.values()], ignore_index=True)
    return g, p.merge(g, on="game")


def check_consistent(prep):
    G = len(prep.game_ids)
    assert (np.diff(prep.game_ids) > 0).all()
    assert prep.row_game.min() >= 0 and prep.row_game.max() < G
    assert prep.X.shape == (len(prep.y), len(prep.names) - (2 if prep.fit_id == "S1" else 0))
    assert prep.X.dtype == np.float64
    assert len(prep.game_result) == len(prep.base_weight) == G
    # y of each row equals its game's result
    assert (prep.game_result[prep.row_game] == prep.y).all()
    assert set(prep.indicators) == {"BP", "EXCH", "MvR", "QvRR"}


# --------------------------------------------------------------------------- specs


def test_fit_ids_and_specs():
    assert S.FIT_IDS == ("primary", "S1", "S2", "S3", "S4", "S5-without", "S5-with", "S6",
                         "S7", "S8-blitz", "S8-rapid")
    assert S.get_spec("primary").n_resamples == 1000
    assert all(S.get_spec(f).n_resamples == 200 for f in S.FIT_IDS[1:])
    assert S.get_spec("S1").estimator == "ordered_logit"
    assert {S.get_spec(f).estimator for f in S.FIT_IDS if f != "S1"} == {"glm"}
    assert S.get_spec("S7").resample_unit == "player"
    assert not S.get_spec("S2").class_terms and not S.get_spec("S8-rapid").class_terms
    assert not S.get_spec("S4").clock
    assert S.get_spec("S5-with").months() == ("2025-09",)
    assert S.get_spec("S6").months() == ("2025-09", "2024-09")
    assert S.get_spec("S6").bands(None, "2024-09") == (7,)
    assert S.get_spec("S2").bands(None, "2025-09") == tuple(range(8))
    with pytest.raises(ValueError):
        S.get_spec("S9")
    with pytest.raises(ValueError):
        S.get_spec("S5-with").bands(None, "2024-09")


# --------------------------------------------------------------------------- row and term selection


def test_primary_includes_games_without_positions(tree):
    root, _ = tree
    prep = S.prepare(root, "primary", MONTH, 7)
    check_consistent(prep)
    games, rows = read_rows(root)
    g7 = games[games["band"] == 7]
    r7 = rows[rows["band"] == 7]
    assert prep.names == M.PRIMARY_COLUMNS
    assert sorted(prep.game_ids) == sorted(g7["game"])
    assert len(prep.game_ids) > r7["game"].nunique()  # some games gave no position
    assert len(prep.y) == r7["clock"].notna().sum()
    assert prep.n_excluded_null_clock == r7["clock"].isna().sum() > 0
    assert (prep.base_weight == 1).all()
    assert prep.white_player is None and prep.black_player is None
    assert prep.describe["games"] == len(g7)
    assert prep.mix["sha256"] == M.load_reference_mix(ROOT)["sha256"]


def test_s1_names_and_columns(tree):
    root, _ = tree
    p0 = S.prepare(root, "primary", MONTH, 2)
    p1 = S.prepare(root, "S1", MONTH, 2)
    check_consistent(p1)
    assert p1.names == M.PRIMARY_COLUMNS[1:] + ("cut_0_draw", "cut_draw_1")
    assert np.array_equal(p1.X, p0.X[:, 1:])
    assert np.array_equal(p1.game_ids, p0.game_ids)


def test_s2_blitz_only_no_class_terms(tree):
    root, _ = tree
    prep = S.prepare(root, "S2", MONTH, 2)
    check_consistent(prep)
    games, rows = read_rows(root)
    g = games[(games["band"] == 2) & (games["cls"] == 0)]
    r = rows[(rows["band"] == 2) & (rows["cls"] == 0) & rows["clock"].notna()]
    assert prep.names == M.design_columns(class_terms=False)
    assert "Class" not in prep.names and "dP_R" not in prep.names
    assert sorted(prep.game_ids) == sorted(g["game"])
    assert len(prep.y) == len(r)


def test_s3_position_filter_and_game_set(tree):
    root, _ = tree
    prep = S.prepare(root, "S3", MONTH, 2)
    check_consistent(prep)
    _, rows = read_rows(root)
    r = rows[rows["band"] == 2]
    net = r["dP"] + 3 * r["dN"] + 3 * r["dB"] + 5 * r["dR"] + 9 * r["dQ"]
    keep = (net.abs() <= 3) & ~r["promoted"]
    assert keep.sum() < len(r)
    r = r[keep & r["clock"].notna()]
    assert prep.names == M.PRIMARY_COLUMNS
    assert len(prep.y) == len(r)
    # games: exactly those with at least one S3 position
    assert sorted(prep.game_ids) == sorted(r["game"].unique())
    assert np.array_equal(np.unique(prep.row_game), np.arange(len(prep.game_ids)))
    net_x = prep.X[:, 1:6] @ np.array([1, 3, 3, 5, 9])
    assert (np.abs(net_x) <= 3).all()


def test_s4_keeps_null_clocks_and_drops_clock(tree):
    root, _ = tree
    prep = S.prepare(root, "S4", MONTH, 7)
    check_consistent(prep)
    games, rows = read_rows(root)
    assert prep.names == M.design_columns(clock=False)
    assert len(prep.y) == (rows["band"] == 7).sum()
    assert prep.n_excluded_null_clock == 0
    assert len(prep.game_ids) == (games["band"] == 7).sum()


def expected_s5_weights(lines, shards):
    acc = {}
    for line in lines:
        if line["shard"] not in shards:
            continue
        for e in line["filters_band_class"]:
            for sample, src in (("main", e), ("s5", e["s5"])):
                a = acc.setdefault((e["band"], e["cls"], sample), [0, 0])
                a[0] += src["eligible"]
                a[1] += src["selected"]
    return {k: e / s for k, (e, s) in acc.items() if s}


def test_s5_base_weights_and_forfeit_games(tree):
    root, lines = tree
    wo = S.prepare(root, "S5-without", MONTH, 2)
    wi = S.prepare(root, "S5-with", MONTH, 2)
    check_consistent(wo)
    check_consistent(wi)
    main, main_rows = read_rows(root, "main", shards={3, 5})
    s5, s5_rows = read_rows(root, "s5")
    main, s5 = main[main["band"] == 2], s5[s5["band"] == 2]
    # S5-without: main-sample games of the two S5 shards only (shard 7 left out)
    assert sorted(wo.game_ids) == sorted(main["game"])
    assert set(wo.game_ids // STRIDE) == {3, 5}
    # S5-with adds exactly the forfeit games
    assert sorted(set(wi.game_ids) - set(wo.game_ids)) == sorted(s5["game"])
    assert set(wo.game_ids) <= set(wi.game_ids)
    n_rows_s5 = (s5_rows["band"] == 2).sum() - s5_rows.loc[s5_rows["band"] == 2, "clock"].isna().sum()
    assert len(wi.y) - len(wo.y) == n_rows_s5
    # base weights: eligible / selected per band x class x sample, summed over the two shards
    exp = expected_s5_weights(lines, {3, 5})
    cls_of = dict(zip(main["game"], main["cls"])) | dict(zip(s5["game"], s5["cls"]))
    forfeit = set(s5["game"])
    want = np.array([exp[(2, cls_of[g], "s5" if g in forfeit else "main")] for g in wi.game_ids])
    assert np.allclose(wi.base_weight, want, rtol=0, atol=1e-15)
    assert len(np.unique(want)) == 4  # two classes x two samples
    # S5-without uses the same normal-sample weights
    pos = np.searchsorted(wi.game_ids, wo.game_ids)
    assert np.array_equal(wo.base_weight, wi.base_weight[pos])
    # the default fit uses the base weights
    a, b = S.fit(wi), S.fit(wi, wi.base_weight)
    assert a.converged and np.array_equal(a.params, b.params)
    assert not np.allclose(a.params, S.fit(wi, np.ones(len(wi.game_ids))).params)
    with pytest.raises(ValueError, match="not fitted"):
        S.prepare(root, "S5-with", "2024-09", 2)


def test_s5_counts_from_manifest_lines():
    lines = [
        {"shard": 4, "filters_band_class": [
            {"band": 0, "cls": 0, "eligible": 30, "selected": 10, "s5": {"eligible": 8, "selected": 4}},
            {"band": 0, "cls": 1, "eligible": 5, "selected": 5, "s5": {"eligible": 0, "selected": 0}}]},
        {"shard": 9, "filters_band_class": [
            {"band": 0, "cls": 0, "eligible": 10, "selected": 10, "s5": {"eligible": 4, "selected": 4}},
            {"band": 0, "cls": 1, "eligible": 15, "selected": 5, "s5": {"eligible": 3, "selected": 1}}]},
        {"shard": 1, "filters_band_class": [
            {"band": 0, "cls": 0, "eligible": 999, "selected": 1}]},
    ]
    c = S.s5_counts(lines, [4, 9])
    assert c[(0, 0, "main")] == (40, 20) and c[(0, 0, "s5")] == (12, 8)
    assert c[(0, 1, "main")] == (20, 10) and c[(0, 1, "s5")] == (3, 1)
    w = S.s5_base_weights(c)
    assert w[(0, 0, "main")] == 2.0 and w[(0, 0, "s5")] == 1.5 and w[(0, 1, "s5")] == 3.0
    with pytest.raises(ValueError, match="manifest lines"):
        S.s5_counts(lines, [4, 5])
    with pytest.raises(ValueError, match="no S5 counts"):
        S.s5_counts(lines, [1])
    with pytest.raises(ValueError, match="manifest lines"):
        S.s5_counts(lines + [lines[0]], [4])


def test_s5_refuses_files_inconsistent_with_manifest(tree, tmp_path):
    root, lines = tree
    shutil.copytree(root, tmp_path / "t")
    bad = json.loads(json.dumps(lines))
    bad[0]["filters_band_class"][4]["selected"] += 1  # band 2, class 0, shard 3
    (tmp_path / "t" / "manifests" / f"{MONTH}.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in bad))
    with pytest.raises(ValueError, match="selected in the manifest"):
        S.prepare(tmp_path / "t", "S5-without", MONTH, 2)


def test_s6_rating_difference_filter(tree):
    root, _ = tree
    prep = S.prepare(root, "S6", MONTH, 7)
    check_consistent(prep)
    games, _ = read_rows(root)
    g = games[(games["band"] == 7) & (games["rating_diff"].abs() < 200)]
    assert 0 < len(g) < (games["band"] == 7).sum()
    assert sorted(prep.game_ids) == sorted(g["game"])
    assert (np.abs(prep.X[:, prep.names.index("dRating")]) < 2).all()
    with pytest.raises(ValueError, match="not fitted"):
        S.prepare(root, "S6", MONTH, 2)


def test_s7_player_arrays(tree):
    root, _ = tree
    prep = S.prepare(root, "S7", MONTH, 7)
    check_consistent(prep)
    games, _ = read_rows(root)
    g = games[games["band"] == 7].set_index("game").loc[prep.game_ids]
    assert prep.white_player.dtype == np.int64 and prep.black_player.dtype == np.int64
    assert np.array_equal(prep.white_player, g["white_player"].to_numpy())
    assert np.array_equal(prep.black_player, g["black_player"].to_numpy())
    assert len(prep.game_ids) == len(g)
    assert S.prepare(root, "primary", MONTH, 7).white_player is None


def test_s8_class_subsets(tree, monkeypatch):
    root, _ = tree
    monkeypatch.setattr(S, "S8_MIN_GAMES", 1)
    games, _ = read_rows(root)
    for fid, c in (("S8-blitz", 0), ("S8-rapid", 1)):
        prep = S.prepare(root, fid, MONTH, 2)
        check_consistent(prep)
        assert prep.names == M.design_columns(class_terms=False)
        assert sorted(prep.game_ids) == sorted(games[(games["band"] == 2) & (games["cls"] == c)]["game"])


def write_counts_only(root, month, band_cls_n):
    rows = []
    i = 0
    for (band, cls), n in band_cls_n.items():
        rows.append(pd.DataFrame({
            "game": 3 * STRIDE + i + np.arange(n), "band": band, "cls": cls, "rating_diff": 0,
            "result": 0.5, "n_plies": 40, "white_player": None, "black_player": None}))
        i += n
    write_table(root, "games", month, "shard-00003.parquet", pd.concat(rows), GAME_SCHEMA)
    write_table(root, "positions", month, "shard-00003.parquet",
                pd.DataFrame(columns=[f.name for f in POS_SCHEMA]), POS_SCHEMA)


def test_s8_eligibility_boundary(tmp_path):
    shutil.copytree(ROOT / "manifests", tmp_path / "manifests",
                    ignore=shutil.ignore_patterns("*.jsonl"))
    write_counts_only(tmp_path, MONTH, {(1, 0): 50_000, (1, 1): 49_999, (2, 0): 49_999,
                                        (2, 1): 50_000, (3, 0): 100})
    assert S.class_games_per_band(tmp_path, MONTH, 0) == {1: 50_000, 2: 49_999, 3: 100}
    assert S.get_spec("S8-blitz").bands(tmp_path, MONTH) == (1,)
    assert S.get_spec("S8-rapid").bands(tmp_path, MONTH) == (2,)
    with pytest.raises(ValueError, match="not fitted"):
        S.prepare(tmp_path, "S8-blitz", MONTH, 2)


# --------------------------------------------------------------------------- fit


def test_fit_weights_and_derived_with_reference_mix(tree):
    root, _ = tree
    prep = S.prepare(root, "primary", MONTH, 7)
    rng = np.random.default_rng(5)
    G = len(prep.game_ids)
    gw = rng.multinomial(G, np.full(G, 1 / G)).astype(float)
    r = S.fit(prep, gw)
    row_w = gw[prep.row_game]
    direct = M.fit_glm(prep.X, prep.y, row_w)
    assert r.converged and np.array_equal(r.params, direct.params)
    assert r.n_rows == int((row_w > 0).sum())
    # sparse rule on this fit's rows and weights, applied to the derived quantities
    assert r.sparse == M.sparse_patterns(prep.game_ids[prep.row_game], prep.y, prep.indicators, row_w)
    suff = {p: c.sufficient for p, c in r.sparse.items()}
    assert True in suff.values() and False in suff.values()
    for p, qs in M.PATTERN_QUANTITIES.items():
        assert all(np.isnan(r.derived[q]) != suff[p] for q in qs)
    mix = prep.mix
    i = {n: j for j, n in enumerate(prep.names)}
    want = r.params[i["dN"]] + mix["wR"] * r.params[i["dN_R"]] + mix["wM"] * r.params[i["dN_M"]] \
        + mix["wL"] * r.params[i["dN_L"]]
    assert np.isclose(r.derived["B_N"], want, rtol=1e-14)
    with pytest.raises(ValueError):
        S.fit(prep, gw[:-1])


def test_no_class_fits_use_phase_mix_without_wR(tree, monkeypatch):
    """Item 9: S2 and S8 reference slopes are b + wM bM + wL bL, no wR term."""
    root, _ = tree
    monkeypatch.setattr(S, "S8_MIN_GAMES", 1)
    for fid in ("S2", "S8-rapid"):
        prep = S.prepare(root, fid, MONTH, 2)
        r = S.fit(prep)
        assert r.converged
        b = dict(zip(prep.names, r.params))
        mix = prep.mix
        for k in M.PIECES:
            want = b[f"d{k}"] + mix["wM"] * b[f"d{k}_M"] + mix["wL"] * b[f"d{k}_L"]
            assert np.isclose(r.derived[f"B_{k}"], want, rtol=1e-14)
        assert np.isclose(r.derived["v_R"], r.derived["B_R"] / r.derived["B_P"], rtol=1e-14)


def test_zero_weight_games_leave_the_fit_and_sparse_counts(tree):
    root, _ = tree
    prep = S.prepare(root, "S3", MONTH, 2)
    gw = np.ones(len(prep.game_ids))
    gw[::2] = 0
    r = S.fit(prep, gw)
    keep = gw[prep.row_game] > 0
    sub = M.fit_glm(prep.X[keep], prep.y[keep])
    assert np.allclose(r.params, sub.params, rtol=1e-9, atol=1e-12)
    games_bp = np.unique(prep.game_ids[prep.row_game][keep & (prep.indicators["BP"] != 0)])
    assert r.sparse["bishop_pair"].n_games == len(games_bp)


def test_s1_fit_on_prepared_and_derived_from_slopes(tree):
    root, _ = tree
    prep = S.prepare(root, "S1", MONTH, 2)
    r = S.fit(prep)
    assert r.converged and r.error is None and len(r.params) == 32
    assert r.params[-2] < r.params[-1]
    assert np.isfinite(r.derived["B_P"]) and np.isfinite(r.derived["v_Q"])
    b = dict(zip(prep.names, r.params))
    want = b["dQ"] + sum(prep.mix[w] * b[f"dQ_{s}"] for s, w in (("R", "wR"), ("M", "wM"), ("L", "wL")))
    assert np.isclose(r.derived["B_Q"], want, rtol=1e-14)
    r2 = S.fit(prep, start_params=r.params)
    assert r2.converged and r2.iterations <= 2
    assert np.allclose(r2.params, r.params, atol=1e-6)


# --------------------------------------------------------------------------- ordered logit


def sim_ordered(n, rng, b, cuts):
    X = rng.normal(size=(n, len(b)))
    eta = X @ b
    u = rng.random(n)
    cat = np.where(u < logistic(cuts[0] - eta), 0, np.where(u < logistic(cuts[1] - eta), 1, 2))
    return X, cat / 2.0


def test_ordered_logit_gradient_and_hessian_numeric():
    rng = np.random.default_rng(2)
    X, y = sim_ordered(500, rng, np.array([0.5, -1.0, 0.2]), np.array([-0.4, 0.6]))
    cat = np.rint(2 * y).astype(int)
    w = rng.integers(1, 4, len(y)).astype(float)
    th = np.array([0.3, -0.8, 0.1, -0.5, 0.4])
    g, H, _ = S._ol_grad_hess(X, cat, w, th[:3], th[3:])
    eps = 1e-6
    for i in range(5):
        e = np.zeros(5)
        e[i] = eps
        num = (S._ol_loglik(X, cat, w, (th + e)[:3], (th + e)[3:])
               - S._ol_loglik(X, cat, w, (th - e)[:3], (th - e)[3:])) / (2 * eps)
        assert abs(num - g[i]) < 1e-5 * max(1, abs(g[i]))
        gp = S._ol_grad_hess(X, cat, w, (th + e)[:3], (th + e)[3:])[0]
        gm = S._ol_grad_hess(X, cat, w, (th - e)[:3], (th - e)[3:])[0]
        assert np.allclose((gp - gm) / (2 * eps), H[:, i], rtol=1e-5, atol=1e-5)


def test_ordered_logit_matches_statsmodels_on_expanded_data():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    rng = np.random.default_rng(4)
    X, y = sim_ordered(1500, rng, np.array([0.6, -0.9, 0.3, 0.0]), np.array([-0.5, 0.7]))
    w = rng.integers(0, 4, len(y))
    r = S.fit_ordered_logit(X, y, w.astype(float))
    assert r.converged and r.error is None and r.n_rows == int((w > 0).sum())
    Xe, ye = np.repeat(X, w, axis=0), np.repeat(y, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = OrderedModel(np.rint(2 * ye).astype(int), Xe, distr="logit").fit(
            method="bfgs", disp=False, maxiter=10_000, gtol=1e-10)
    p = np.asarray(sm.params)
    sm_params = np.r_[p[:4], p[4], p[4] + np.exp(p[5])]  # thresholds from increments
    assert np.allclose(r.params, sm_params, atol=1e-6)
    # weighted fit equals the unweighted fit on the expanded rows
    e = S.fit_ordered_logit(Xe, ye)
    assert np.allclose(r.params, e.params, atol=1e-10)


def test_ordered_logit_recovers_known_coefficients():
    rng = np.random.default_rng(8)
    b = np.array([0.5, 1.5, -2.0, 0.25, 0.0])
    cuts = np.array([-0.3, 0.4])
    X, y = sim_ordered(200_000, rng, b, cuts)
    r = S.fit_ordered_logit(X, y)
    assert r.converged and r.iterations < 15
    assert np.allclose(r.params, np.r_[b, cuts], atol=0.03)


def test_ordered_logit_zero_rank_missing_and_bad_input():
    rng = np.random.default_rng(6)
    X, y = sim_ordered(3000, rng, np.array([0.5, -0.5, 0.2]), np.array([-0.4, 0.5]))
    Xz = np.column_stack([X[:, 0], np.zeros(len(y)), X[:, 1:]])
    r = S.fit_ordered_logit(Xz, y)
    ref = S.fit_ordered_logit(X, y)
    assert r.converged and r.zero_columns == (1,) and np.isnan(r.params[1])
    assert np.allclose(np.delete(r.params, 1), ref.params)
    # duplicate column; a constant column (collinear with the thresholds)
    for bad in (np.column_stack([X, X[:, 0]]), np.column_stack([X, np.full(len(y), 2.0)])):
        f = S.fit_ordered_logit(bad, y)
        assert not f.converged and f.error == "rank deficient" and np.isnan(f.params).all()
    f = S.fit_ordered_logit(X[:3], y[:3])
    assert f.error in ("rank deficient", "outcome category missing")
    no_draw = y != 0.5
    f = S.fit_ordered_logit(X[no_draw], y[no_draw])
    assert f.error == "outcome category missing" and not f.converged
    w = np.where(y == 0.5, 0.0, 1.0)
    assert S.fit_ordered_logit(X, y, w).error == "outcome category missing"
    Xn = X.copy()
    Xn[0, 0] = np.nan
    assert S.fit_ordered_logit(Xn, y).error == "non-finite input"
    assert S.fit_ordered_logit(X, y, np.zeros(len(y))).error == "no rows"
    with pytest.raises(ValueError):
        S.fit_ordered_logit(X, y, -np.ones(len(y)))
    with pytest.raises(ValueError):
        S.fit_ordered_logit(X, y * 0.9)
    # start values: same optimum, fewer steps; invalid ones are ignored
    s = S.fit_ordered_logit(X, y, start_params=ref.params)
    assert s.converged and s.iterations <= 2 and np.allclose(s.params, ref.params, atol=1e-7)
    bad_start = ref.params.copy()
    bad_start[-2:] = [1.0, -1.0]
    assert np.allclose(S.fit_ordered_logit(X, y, start_params=bad_start).params, ref.params)


def test_ordered_logit_separation_flag():
    x = np.r_[np.full(50, -5.0), np.full(50, 0.0), np.full(50, 5.0)]
    X = np.column_stack([x, np.random.default_rng(0).normal(size=150)])
    y = np.r_[np.zeros(50), np.full(50, 0.5), np.ones(50)]
    r = S.fit_ordered_logit(X, y)
    assert r.separation


# --------------------------------------------------------------------------- real data smoke


def real_rows_present():
    return bool(M.shard_files(ROOT, "2025-09"))


@pytest.mark.parametrize("fit_id", ["S3", "S1"])
def test_smoke_real_band0(fit_id):
    """Prepare and fit on real data; checks counts and convergence only (no estimates)."""
    if not real_rows_present():
        pytest.skip("no committed 2025-09 rows")
    prep = S.prepare(ROOT, fit_id, "2025-09", 0)
    assert prep.n_excluded_null_clock == 0
    if fit_id == "S1":
        assert len(prep.game_ids) == 250_000
    else:
        assert 0 < len(prep.game_ids) < 250_000
    r = S.fit(prep)
    assert r.converged and r.error is None and not r.zero_columns
    assert np.isfinite(r.params).all()


def test_s3_mask_boundary():
    pos = pd.DataFrame({"dP": [3, -3, 4, 0, 0, 1], "dN": [0, 0, 0, 1, 0, 0], "dB": [0, 0, 0, 0, 0, 0],
                        "dR": [0, 0, 0, 0, 1, 0], "dQ": [0, 0, 0, 0, 0, 0],
                        "promoted": [False, False, False, False, False, True]})
    # Net: 3, -3, 4, 3, 5, 1 (promoted)
    assert S._s3_mask(pos).tolist() == [True, True, False, True, False, False]


def test_s6_boundary_constant():
    assert S.S6_MAX_ABS_RATING_DIFF == 200
    rd = np.array([199, -199, 200, -200])
    assert (np.abs(rd) < S.S6_MAX_ABS_RATING_DIFF).tolist() == [True, True, False, False]

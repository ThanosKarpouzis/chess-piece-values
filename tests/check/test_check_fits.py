"""Fit definitions: rows, games, terms and weights of each sensitivity, on
handmade synthetic data. No committed data is read."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue_check import fits as F
from piecevalue_check import load
from piecevalue_check.design import build_design

MONTH = "2025-09"


def synth(n_games=4000, seed=0, s5_shards=(5, 9), other_shards=(2,), clock_missing=0.0):
    """Games and joined rows with every stored column, ``sample`` and ``shard``.

    Main-sample games sit in shards s5_shards + other_shards; the S5 sample only
    in s5_shards. About 15% of games have no position. Band 7 games carry
    player ids."""
    rng = np.random.default_rng(seed)
    shards_main = np.array(list(s5_shards) + list(other_shards))
    recs = []
    for sample in ("main", "s5"):
        n = n_games if sample == "main" else n_games // 3
        sh = rng.choice(shards_main if sample == "main" else np.array(s5_shards), n)
        row_in_shard = rng.choice(5_000_000, n, replace=False) + (
            0 if sample == "main" else 5_000_000)
        recs.append(pd.DataFrame({
            "game": sh.astype(np.int64) * 10_000_000 + row_in_shard,
            "band": rng.integers(0, 8, n).astype(np.int8),
            "cls": (rng.random(n) < 0.35).astype(np.int8),
            "rating_diff": rng.normal(0, 150, n).round().astype(np.int32),
            "result": rng.choice([0.0, 0.5, 1.0], n, p=[0.45, 0.1, 0.45]).astype(np.float32),
            "n_plies": rng.integers(20, 120, n).astype(np.int16),
            "shard": sh.astype(int), "sample": sample}))
    games = pd.concat(recs, ignore_index=True)
    top = games["band"] == 7
    pl = np.full((len(games), 2), np.nan)
    pl[top.to_numpy()] = rng.integers(0, 60, (int(top.sum()), 2)) * 1_000_003 - 7
    games["white_player"] = pd.Series(pl[:, 0]).astype("Int64")
    games["black_player"] = pd.Series(pl[:, 1]).astype("Int64")
    n_pos = rng.choice([0, 1, 2, 3], len(games), p=[0.15, 0.4, 0.3, 0.15])
    rg = np.repeat(np.arange(len(games)), n_pos)
    n = len(rg)
    pos = pd.DataFrame({"game": games["game"].to_numpy()[rg],
                        "ply": (np.arange(n) % 7 * 13 + 16).astype(np.int16)})
    for c, p in (("dP", 0.5), ("dN", 0.3), ("dB", 0.3), ("dR", 0.25), ("dQ", 0.12)):
        pos[c] = (rng.binomial(2, p, n) - rng.binomial(2, p, n)).astype(np.int8)
    k = rng.integers(0, 10, n)
    for code, (q, r, nn) in {1: (0, 1, -1), 2: (0, -1, 2), 3: (1, -2, 0)}.items():
        for sgn, sel in ((1, k == code), (-1, k == code + 3)):
            pos.loc[sel, ["dQ", "dR", "dN", "dB"]] = [sgn * q, sgn * r, sgn * nn, 0]
    pos["BP"] = rng.choice([-1, 0, 0, 1], n).astype(np.int8)
    pos["phase"] = rng.integers(0, 3, n).astype(np.int8)
    pos["stm"] = rng.integers(0, 2, n).astype(np.int8)
    clk = (np.round(rng.normal(0, 0.8, n).clip(-3, 3) / 0.025) * 0.025).astype(np.float32)
    clk[rng.random(n) < clock_missing] = np.nan
    pos["clock"] = clk
    pos["promoted"] = rng.random(n) < 0.05
    pos["anchor"] = False
    pos["sample"] = games["sample"].to_numpy()[rg]
    rows = pos.merge(games.drop(columns=["sample", "shard"]), on="game", how="left")
    rows["shard"] = games["shard"].to_numpy()[rg]
    rows["sample"] = pos["sample"]
    rows = rows.sort_values(["game", "ply"]).reset_index(drop=True)
    return games, rows


def manifest_for(games, s5_shards=(5, 9), factor_main=3, factor_s5=1):
    """Synthetic manifest lines: eligible = factor x selected (+ shard-specific extra)."""
    lines = []
    for sh in sorted(set(games["shard"])):
        fbc = []
        for b in range(8):
            for c in (0, 1):
                g = games[(games.shard == sh) & (games.band == b) & (games.cls == c)]
                nm = int((g["sample"] == "main").sum())
                ns = int((g["sample"] == "s5").sum())
                rec = {"band": b, "cls": c, "selected": nm,
                       "eligible": nm * factor_main + (sh % 4) * (b + 1)}
                if sh in s5_shards:
                    rec["s5"] = {"selected": ns, "eligible": ns * factor_s5 + sh}
                fbc.append(rec)
        lines.append({"shard": int(sh), "s5": sh in s5_shards, "filters_band_class": fbc})
    return lines


@pytest.fixture(scope="module")
def data():
    games, rows = synth()
    return games, rows, manifest_for(games)


def _sel(fid, band, data, **kw):
    games, rows, man = data
    return F.select(F.FITS[fid], MONTH, band, games, rows, manifest=man,
                    s5_shard_list=[5, 9], **kw)


def test_fit_index_order_matches_seeds_list():
    assert F.FIT_IDS == ("primary", "S1", "S2", "S3", "S4", "S5-without", "S5-with", "S6",
                         "S7", "S8-blitz", "S8-rapid")
    assert F.FITS["S7"].fit_index == 8 and F.FITS["S8-rapid"].fit_index == 10
    assert "S8-blitz" not in F.fitted_ids()
    assert F.FITS["primary"].n_replicates == 1000
    assert all(F.FITS[k].n_replicates == 200 for k in F.fitted_ids() if k != "primary")


def test_primary_selects_main_games_including_those_without_positions(data):
    games, rows, _ = data
    s = _sel("primary", 3, data)
    exp = np.sort(games.loc[(games.band == 3) & (games["sample"] == "main"), "game"].to_numpy())
    assert np.array_equal(s.game_ids, exp)
    assert len(np.unique(s.row_game)) < len(exp)      # some games have no position
    r = rows[(rows.band == 3) & (rows["sample"] == "main")]
    assert len(s.design.game) == len(r)
    assert s.design.names[0] == "const" and "Class" in s.design.names and "Clock" in s.design.names
    assert "dP_R" in s.design.names
    assert np.all(s.base_weight == 1.0)
    assert np.array_equal(s.game_ids[s.row_game], s.design.game)
    c = s.counts()
    assert c["games"] == len(exp) and c["positions"] == len(r)
    assert c["games_with_positions"] == r["game"].nunique()


def test_s1_is_ordered_with_same_terms_and_no_const(data):
    s1, p = _sel("S1", 2, data), _sel("primary", 2, data)
    assert F.FITS["S1"].model == "ordered"
    assert s1.design.names == p.design.names[1:]
    assert np.array_equal(s1.game_ids, p.game_ids)
    assert np.array_equal(s1.design.X, p.design.X[:, 1:])


def test_s2_blitz_without_class_terms_and_s8_blitz_alias(data):
    games, _, _ = data
    s = _sel("S2", 1, data)
    exp = games.loc[(games.band == 1) & (games["sample"] == "main") & (games.cls == 0), "game"]
    assert np.array_equal(s.game_ids, np.sort(exp.to_numpy()))
    assert not any(n.endswith("_R") for n in s.design.names) and "Class" not in s.design.names
    assert "Clock" in s.design.names
    a = _sel("S8-blitz", 1, data)
    assert F.resolve("S8-blitz").id == "S2" and a.fit.id == "S2"
    assert np.array_equal(a.game_ids, s.game_ids) and np.array_equal(a.design.X, s.design.X)


def test_s3_near_balanced_rows_and_games(data):
    _, rows, _ = data
    s = _sel("S3", 4, data)
    r = rows[(rows.band == 4) & (rows["sample"] == "main")]
    netv = r.dP + 3 * r.dN + 3 * r.dB + 5 * r.dR + 9 * r.dQ
    keep = r[(netv.abs() <= 3) & ~r.promoted]
    assert len(s.design.game) == len(keep)
    assert np.array_equal(s.game_ids, np.sort(keep["game"].unique()))
    assert s.counts()["games"] == s.counts()["games_with_positions"]
    assert len(keep) < len(r)


def test_s4_keeps_missing_clock_rows_primary_drops_them():
    games, rows = synth(n_games=1500, seed=3, clock_missing=0.1)
    man = manifest_for(games)
    p = F.select(F.FITS["primary"], MONTH, 0, games, rows, manifest=man)
    s4 = F.select(F.FITS["S4"], MONTH, 0, games, rows, manifest=man)
    r = rows[(rows.band == 0) & (rows["sample"] == "main")]
    nmiss = int(r.clock.isna().sum())
    assert nmiss > 0
    assert p.design.n_dropped_clock == nmiss and p.counts()["n_excluded_null_clock"] == nmiss
    assert len(p.design.game) == len(r) - nmiss
    assert len(s4.design.game) == len(r) and "Clock" not in s4.design.names
    assert np.array_equal(p.game_ids, s4.game_ids)   # the Clock drop removes no game


def test_s5_weights_from_manifest_counts(data):
    games, rows, man = data
    for b in (0, 6):
        w = _sel("S5-with", b, data)
        wo = _sel("S5-without", b, data)
        g = games[(games.band == b) & games.shard.isin([5, 9])].set_index("game")
        assert np.array_equal(w.game_ids, np.sort(g.index.to_numpy()))
        assert np.array_equal(wo.game_ids, np.sort(g.index[g["sample"] == "main"].to_numpy()))
        # independent expectation: pooled over the two shards per band x class x sample
        exp = {}
        for c in (0, 1):
            em = sm = es = ss = 0
            for d in man:
                if d["shard"] in (5, 9):
                    rec = next(x for x in d["filters_band_class"]
                               if x["band"] == b and x["cls"] == c)
                    em += rec["eligible"]; sm += rec["selected"]
                    es += rec["s5"]["eligible"]; ss += rec["s5"]["selected"]
            exp[(c, "main")], exp[(c, "s5")] = em / sm, es / ss
        gg = g.loc[w.game_ids]
        want = np.array([exp[(c, s)] for c, s in zip(gg.cls, gg["sample"])])
        assert np.allclose(w.base_weight, want, rtol=0, atol=1e-12)
        # S5-without: same weights for the main-sample games
        m = dict(zip(w.game_ids, w.base_weight))
        assert np.allclose(wo.base_weight, [m[x] for x in wo.game_ids])
        # weight sums equal the eligible counts
        assert w.counts()["base_weight_sum"] == pytest.approx(
            sum(sum(rec["eligible"] + rec["s5"]["eligible"] for rec in d["filters_band_class"]
                    if rec["band"] == b) for d in man if d["shard"] in (5, 9)))
        assert not np.allclose(w.base_weight, 1.0)
    # per-shard reading differs from the pooled one
    t_pool = F.s5_fraction_table(man, [5, 9])
    t_shard = F.s5_fraction_table(man, [5, 9], pooling="shard")
    assert "shard" in t_shard and "shard" not in t_pool and len(t_shard) == 2 * len(t_pool)
    # month not covered
    with pytest.raises(ValueError):
        F.select(F.FITS["S5-with"], "2024-09", 0, games, rows, manifest=man, s5_shard_list=[5, 9])


def test_s6_and_s7(data):
    games, _, _ = data
    s6 = _sel("S6", 7, data)
    g = games[(games.band == 7) & (games["sample"] == "main")]
    assert np.array_equal(s6.game_ids, np.sort(g.loc[g.rating_diff.abs() < 200, "game"]))
    assert F.FITS["S6"].bands == (7,) and F.FITS["S7"].bands == (7,)
    s7 = _sel("S7", 7, data)
    p = _sel("primary", 7, data)
    assert np.array_equal(s7.design.X, p.design.X)           # point fit = primary band 7
    g = g.set_index("game").loc[s7.game_ids]
    players = np.unique(np.concatenate([g.white_player.to_numpy(np.int64),
                                        g.black_player.to_numpy(np.int64)]))
    assert np.array_equal(s7.players, players) and s7.n_units == len(players)
    assert np.all(np.diff(s7.players) > 0)
    c = np.arange(len(players)) % 3                           # counts 0, 1, 2, ...
    gw = F.game_weights(s7, c)
    cw = dict(zip(players, c))
    exp = np.array([cw[a] * cw[b] for a, b in zip(g.white_player, g.black_player)])
    assert np.array_equal(gw, exp)
    assert np.any(gw == 0) and np.any(gw == 4)
    # game units: counts x base weight
    s5 = _sel("S5-with", 7, data)
    cg = np.arange(s5.n_units) % 4
    assert np.allclose(F.game_weights(s5, cg), cg * s5.base_weight)


def test_s7_refuses_missing_player(data):
    games, rows, man = data
    g = games.copy()
    i = g.index[(g.band == 7) & (g["sample"] == "main")][0]
    g.loc[i, "white_player"] = pd.NA
    with pytest.raises(load.RefusalError):
        F.select(F.FITS["S7"], MONTH, 7, g, rows, manifest=man)


def test_s8_rapid_bands_from_games_counts():
    counts = [80_000, 60_000, 50_000, 49_999, 10, 0, 50_001, 0]
    recs = []
    for b, n in enumerate(counts):
        recs.append(pd.DataFrame({"game": np.arange(n), "band": b, "cls": 1, "sample": "main"}))
        recs.append(pd.DataFrame({"game": np.arange(1000), "band": b, "cls": 0,
                                  "sample": "main"}))
    recs.append(pd.DataFrame({"game": np.arange(60_000), "band": 3, "cls": 1, "sample": "s5"}))
    g = pd.concat(recs, ignore_index=True)
    assert F.bands_for(F.FITS["S8-rapid"], g) == (0, 1, 2, 6)
    assert F.bands_for(F.FITS["primary"], g) == tuple(range(8))
    s = F.FITS["S8-rapid"]
    assert s.cls == 1 and not s.class_terms


def test_s8_rapid_selection(data):
    games, _, _ = data
    s = _sel("S8-rapid", 2, data)
    exp = games.loc[(games.band == 2) & (games["sample"] == "main") & (games.cls == 1), "game"]
    assert np.array_equal(s.game_ids, np.sort(exp.to_numpy()))
    assert "Class" not in s.design.names


def _write_layout(root, games, man, s5=(5, 9), perm=None):
    for kind in ("games", "positions"):
        (root / "data" / kind / MONTH).mkdir(parents=True, exist_ok=True)
    for sh in sorted(set(games.shard)):
        for sample in ("main", "s5"):
            g = games[(games.shard == sh) & (games["sample"] == sample)]
            if sample == "s5" and sh not in s5:
                continue
            name = ("s5-" if sample == "s5" else "") + f"shard-{sh:05d}.parquet"
            pq.write_table(pa.table({"game": g.game.to_numpy()}),
                           root / "data" / "games" / MONTH / name)
    (root / "manifests").mkdir(exist_ok=True)
    (root / "manifests" / f"{MONTH}.jsonl").write_text(
        "\n".join(json.dumps(d) for d in man) + "\n")
    (root / "manifests" / f"{MONTH}-plan.json").write_text(
        json.dumps({"permutation": perm or [5, 9, 2]}))


def test_s5_shards_checked_against_plan_and_manifest(tmp_path, data):
    games, _, man = data
    _write_layout(tmp_path, games, man)
    assert F.s5_shards(MONTH, root=tmp_path) == [5, 9]
    _write_layout(tmp_path, games, man, perm=[9, 2, 5])
    with pytest.raises(load.RefusalError):
        F.s5_shards(MONTH, root=tmp_path)


def test_design_terms_per_definition(data):
    _, rows, _ = data
    r = rows[rows.band == 0].head(50)
    for fid in F.fitted_ids():
        f = F.FITS[fid]
        d = build_design(r, class_terms=f.class_terms, clock=f.clock, const=f.const)
        assert ("const" in d.names) == (fid != "S1")
        assert ("Class" in d.names) == (fid not in ("S2", "S8-rapid"))
        assert ("Clock" in d.names) == (fid != "S4")

"""Bootstrap runner tests, on a synthetic stub backend (this module) built on model.fit_glm.

The stub implements the PreparedFit/FitResult protocol of the Phase 4 interface; spawned
workers import it by its module name ("test_bootstrap"), which pytest puts on sys.path.
"""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from piecevalue import bootstrap as B
from piecevalue import model as M

STUB = __name__
MONTH = "2025-09"
MIX = {"wR": 0.5, "wM": 0.25, "wL": 0.25}

# --------------------------------------------------------------------------- stub backend

FIT_IDS = ("primary", "S7", "flaky")
ORDERED_LOGIT_SETTINGS = {"tol": 1e-8, "maxiter": 100}
FAIL_AFTER = None   # raise inside fit after this many calls (simulated kill)
POISON: set = set()  # weight-vector digests whose fit raises (in-process runs)
_CALLS = {"n": 0}
# Environment switches, seen by spawned workers too:
#   STUB_SLEEP: seconds to sleep in each fit; STUB_POINT_LOG: file to append one line per point
#   fit; STUB_CRASH_BAND: in a worker, kill the process inside a replicate fit of this band.


def digest(w):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(w, dtype=np.float64).tobytes()).hexdigest()


@dataclass(frozen=True)
class StubSpec:
    fit_id: str
    n_resamples: int
    resample_unit: str
    estimator: str = "glm"
    class_terms: bool = True
    clock: bool = True

    def months(self):
        return (MONTH,)

    def bands(self, root, month):
        return (7,) if self.fit_id == "S7" else (0, 1)


def get_spec(fit_id):
    return {"primary": StubSpec("primary", 12, "game"), "S7": StubSpec("S7", 6, "player"),
            "flaky": StubSpec("flaky", 40, "game")}[fit_id]


@dataclass
class StubPrep:
    fit_id: str
    month: str
    band: int
    names: tuple
    X: np.ndarray
    y: np.ndarray
    row_game: np.ndarray
    game_ids: np.ndarray
    game_result: np.ndarray
    base_weight: np.ndarray
    white_player: np.ndarray | None
    black_player: np.ndarray | None
    indicators: dict
    mix: dict = field(default_factory=lambda: dict(MIX))
    n_excluded_null_clock: int = 0


@dataclass
class StubResult:
    params: np.ndarray
    converged: bool
    iterations: int
    error: str | None
    zero_columns: tuple
    separation: bool
    derived: dict
    sparse: dict


def prepare(root, fit_id, month, band, n_games=500):
    rng = np.random.default_rng([band, 99])
    per = rng.integers(0, 4, n_games)  # some games give no position
    row_game = np.repeat(np.arange(n_games), per)
    n = row_game.size

    def small(vals, probs):
        return rng.choice(np.array(vals), size=n, p=probs)

    cls_g = rng.integers(0, 2, n_games)
    rd_g = np.round(rng.normal(0, 150, n_games))
    df = {"dP": small([-2, -1, 0, 1, 2], [.1, .2, .4, .2, .1]),
          "dN": small([-1, 0, 1], [.2, .6, .2]), "dB": small([-1, 0, 1], [.2, .6, .2]),
          "dR": small([-2, -1, 0, 1, 2], [.05, .2, .5, .2, .05]),
          "dQ": small([-1, 0, 1], [.15, .7, .15]), "BP": small([-1, 0, 1], [.15, .7, .15]),
          "phase": small([0, 1, 2], [.5, .3, .2]), "stm": small([0, 1], [.5, .5]),
          "cls": cls_g[row_game], "rating_diff": rd_g[row_game],
          "clock": np.round(rng.uniform(-3, 3, n) / 0.025) * 0.025}
    X, names = M.design_matrix(df)
    z_g = rng.normal(0, 1, n_games)
    p_g = 1 / (1 + np.exp(-z_g))
    u = rng.random(n_games)
    res_g = np.where(u < p_g * 0.8, 1.0, np.where(u < p_g * 0.8 + 0.2, 0.5, 0.0))
    players = rng.integers(0, 120, size=(n_games, 2)) * 7919 - 400000
    players[:, 1] = np.where(players[:, 1] == players[:, 0], players[:, 1] + 1, players[:, 1])
    ind = {c: X[:, names.index(c)] for c in M.PATTERNS.values()}
    return StubPrep(fit_id=fit_id, month=month, band=int(band), names=names, X=X,
                    y=res_g[row_game], row_game=row_game,
                    game_ids=np.arange(n_games, dtype=np.int64) + 1000 * int(band),
                    game_result=res_g, base_weight=np.ones(n_games),
                    white_player=players[:, 0].astype(np.int64) if fit_id == "S7" else None,
                    black_player=players[:, 1].astype(np.int64) if fit_id == "S7" else None,
                    indicators=ind)


def fit(prep, game_weight, start_params=None):
    _CALLS["n"] += 1
    if FAIL_AFTER is not None and _CALLS["n"] > FAIL_AFTER:
        raise RuntimeError("simulated kill")
    if os.environ.get("STUB_SLEEP"):
        time.sleep(float(os.environ["STUB_SLEEP"]))
    if game_weight is None and os.environ.get("STUB_POINT_LOG"):
        with open(os.environ["STUB_POINT_LOG"], "a") as f:
            f.write(f"{prep.fit_id} {prep.band} {os.getpid()}\n")
    if (game_weight is not None and B._PARENT_PID is not None
            and os.environ.get("STUB_CRASH_BAND") == str(prep.band)):
        os._exit(3)
    if game_weight is not None and digest(game_weight) in POISON:
        raise ValueError("poisoned replicate\nsecond line " + "x" * 1000)
    gw = prep.base_weight if game_weight is None else np.asarray(game_weight)
    w = gw[prep.row_game]
    sparse = M.sparse_patterns(prep.row_game, prep.y, prep.indicators, w, min_games=20)
    if prep.fit_id == "flaky" and game_weight is not None and int(gw[:7].sum()) % 4 == 0:
        k = len(prep.names)
        derived = M.derived_quantities(np.full(k, np.nan), prep.names, prep.mix)
        return StubResult(np.full(k, np.nan), False, 0, "stub failure", (), False, derived,
                          sparse)
    g = M.fit_glm(prep.X, prep.y, w, start_params=start_params)
    derived = M.mask_insufficient(M.derived_quantities(g.params, prep.names, prep.mix), sparse)
    return StubResult(g.params, g.converged, g.iterations, g.error,
                      tuple(prep.names[j] for j in g.zero_columns), g.separation, derived,
                      sparse)


@pytest.fixture(autouse=True)
def _reset_stub():
    global FAIL_AFTER
    FAIL_AFTER = None
    POISON.clear()
    _CALLS["n"] = 0
    B._CACHE.update(key=None, prep=None)
    yield
    FAIL_AFTER = None
    POISON.clear()


def run(tmp_path, out, **kw):
    kw.setdefault("workers", 0)
    kw.setdefault("batch_size", 4)
    return B.run(tmp_path, kw.pop("months", [MONTH]), kw.pop("fits", ["primary"]), out=out,
                 backend_name=STUB, **kw)


def read_all(out, fit_id="primary", bands=(0, 1), n=None):
    return {b: B.read_replicates(out, MONTH, fit_id, b, n_expected=n) for b in bands}


def assert_same(a, b):
    assert a.names == b.names
    np.testing.assert_array_equal(a.replicate, b.replicate)
    np.testing.assert_array_equal(a.params, b.params)  # NaN-aware, bit-for-bit via float32
    for c in B.STATUS_COLUMNS:
        assert list(a.status[c]) == list(b.status[c]), c


# --------------------------------------------------------------------------- weights


def test_game_weights_sum_and_reproducible():
    prep = prepare(None, "primary", MONTH, 0)
    prep.base_weight = np.linspace(0.5, 2.0, len(prep.game_ids))
    G = len(prep.game_ids)
    w0 = B.replicate_weights(prep, "game", 0, 3)
    counts = np.rint(w0 / prep.base_weight)
    assert counts.sum() == G and (counts >= 0).all()
    np.testing.assert_allclose(w0, counts * prep.base_weight)
    np.testing.assert_array_equal(w0, B.replicate_weights(prep, "game", 0, 3))
    assert not np.array_equal(w0, B.replicate_weights(prep, "game", 0, 4))
    assert not np.array_equal(w0, B.replicate_weights(prep, "game", 1, 3))
    seed = B.replicate_seed(MONTH, 0, 0, 3)
    assert seed.spawn_key == (202509, 0, 0, 3) and seed.entropy == B.FIXED_ENTROPY
    # mean count over many replicates is 1 for every game
    m = np.mean([B.game_resample_counts(50, B.replicate_seed(MONTH, 0, 0, r))
                 for r in range(4000)], axis=0)
    assert np.abs(m - 1).max() < 0.1


def test_player_weights_product_mean_about_one():
    rng = np.random.default_rng(1)
    N, G = 200, 3000
    white = rng.integers(0, N, G) * 31 + 7
    black = (white + rng.integers(1, N, G) * 31) % (N * 31)
    black = np.where(black % 31 == 7, black, black - black % 31 + 7)
    black = np.where(black == white, (white + 31) % (N * 31), black)
    means = []
    for r in range(300):
        seed = B.replicate_seed(MONTH, 1, 7, r)
        w = B.player_resample_counts(white, black, seed)
        players = np.unique(np.concatenate([white, black]))
        c = B.multinomial_counts(players.size, np.random.default_rng(seed))
        assert c.sum() == players.size
        cw, cb = c[np.searchsorted(players, white)], c[np.searchsorted(players, black)]
        np.testing.assert_array_equal(w, cw * cb)
        assert ((w == 0) == ((cw == 0) | (cb == 0))).all()
        means.append(w.mean())
    n_players = np.unique(np.concatenate([white, black])).size
    assert abs(np.mean(means) - (1 - 1 / n_players)) < 0.02
    prep = prepare(None, "S7", MONTH, 7)
    prep.base_weight = np.full(len(prep.game_ids), 2.0)
    w = B.replicate_weights(prep, "player", 1, 0)
    assert (w % 2 == 0).all()
    with pytest.raises(ValueError):
        B.replicate_weights(prepare(None, "primary", MONTH, 0), "player", 1, 0)


# --------------------------------------------------------------------------- batches


def test_same_replicate_across_batch_boundaries(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    run(tmp_path, a, batch_size=12)
    run(tmp_path, b, batch_size=5)
    run(tmp_path, c, batch_size=2, replicates=range(0, 5))
    run(tmp_path, c, batch_size=4)  # resume with another batch size
    names_c = sorted(p.name for p in (c / MONTH / "primary").glob("band0-*.parquet"))
    assert names_c == ["band0-r0000-0001.parquet", "band0-r0002-0003.parquet",
                       "band0-r0004-0004.parquet", "band0-r0005-0007.parquet",
                       "band0-r0008-0011.parquet"]
    ra, rb, rc = read_all(a, n=12), read_all(b, n=12), read_all(c, n=12)
    for band in (0, 1):
        assert ra[band].complete and rb[band].complete and rc[band].complete
        assert_same(ra[band], rb[band])
        assert_same(ra[band], rc[band])
        assert ra[band].converged.all()
    pa_ = json.loads((a / MONTH / "primary" / "point-band0.json").read_text())
    pc = json.loads((c / MONTH / "primary" / "point-band0.json").read_text())
    assert pa_ == pc


def test_killed_run_resumes_identical(tmp_path):
    global FAIL_AFTER
    ref, out = tmp_path / "ref", tmp_path / "out"
    run(tmp_path, ref)
    _CALLS["n"] = 0
    B._CACHE.update(key=None, prep=None)
    FAIL_AFTER = 9  # point + 4 + 4 replicates of band 0, then dies inside the third batch
    with pytest.raises(RuntimeError, match="simulated kill"):
        run(tmp_path, out)
    written = sorted(p.name for p in (out / MONTH / "primary").glob("*.parquet"))
    assert written == ["band0-r0000-0003.parquet", "band0-r0004-0007.parquet"]
    stray = out / MONTH / "primary" / f".band0-r0008-0011.parquet{B.TMP_MARK}12345"
    stray.write_bytes(b"partial")
    assert B.read_replicates(out, MONTH, "primary", 0, 12).missing == list(range(8, 12))
    FAIL_AFTER = None
    s = run(tmp_path, out)
    assert s["temporaries_removed"] == 1 and not stray.exists()
    assert s["written"] == 4  # band 0 r8-11, band 1 r0-11 in 3 batches
    for band in (0, 1):
        assert_same(B.read_replicates(ref, MONTH, "primary", band, 12, strict=True),
                    B.read_replicates(out, MONTH, "primary", band, 12, strict=True))
        f = f"point-band{band}.json"
        assert (ref / MONTH / "primary" / f).read_bytes() == (out / MONTH / "primary" / f).read_bytes()


def test_existing_file_never_rewritten(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0])
    d = out / MONTH / "primary"
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
              for p in d.iterdir()}
    s = run(tmp_path, out, bands=[0])
    assert s["planned"] == 0 and s["written"] == 0
    after = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in d.iterdir()}
    assert before == after
    # a file at a batch's name is skipped, not replaced
    target = d / "band1-r0000-0003.parquet"
    target.write_bytes(b"sentinel")
    assert B.write_once(target, b"other") is False
    assert target.read_bytes() == b"sentinel"
    assert B.plan_batches(out, MONTH, "primary", 1, range(12), 4)[0].start == 4
    assert not list(d.glob(f".*{B.TMP_MARK}*"))


def test_float32_round_trip_and_point_float64(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0])
    d = out / MONTH / "primary"
    t = pq.read_table(d / "band0-r0000-0003.parquet")
    names = M.PRIMARY_COLUMNS
    assert t.column_names == ["replicate", *names, "converged", "iterations", "error",
                              "zero_columns", "separation",
                              *(f"n_games_{p}" for p in M.PATTERNS)]
    assert str(t.schema.field("replicate").type) == "int32"
    assert all(str(t.schema.field(n).type) == "float" for n in names)
    assert str(t.schema.field("iterations").type) == "int16"
    assert all(str(t.schema.field(f"n_games_{p}").type) == "int32" for p in M.PATTERNS)
    assert str(t.schema.field("converged").type) == "bool"
    assert str(t.schema.field("error").type) == "string"
    assert t.column("replicate").to_pylist() == [0, 1, 2, 3]
    # recompute replicate 2 in float64 and compare with the stored float32
    prep = prepare(None, "primary", MONTH, 0)
    point = json.loads((d / "point-band0.json").read_text())
    res = fit(prep, B.replicate_weights(prep, "game", 0, 2), B._start_params(point))
    reps = B.read_replicates(out, MONTH, "primary", 0, 12)
    np.testing.assert_array_equal(reps.params[2], res.params.astype(np.float32).astype(np.float64))
    assert reps.params.dtype == np.float64
    # point JSON holds float64 exactly
    p0 = fit(prep, None)
    assert point["params"] == [float(v) for v in p0.params]
    assert point["names"] == list(names) and point["converged"] is True
    assert point["counts"]["games"] == 500 and point["counts"]["positions"] == len(prep.y)
    assert set(point["sparse"]) == set(M.PATTERNS)
    seeds = json.loads((d / "seeds.json").read_text())
    assert seeds["seed_sequence"]["entropy"] == B.FIXED_ENTROPY and seeds["fit_index"] == 0


# --------------------------------------------------------------------------- failures and read-back


def test_failures_counted_not_dropped(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, fits=["flaky"], bands=[0], batch_size=10)
    reps = B.read_replicates(out, MONTH, "flaky", 0, 40, strict=True)
    prep = prepare(None, "flaky", MONTH, 0)
    expect_fail = [int(B.replicate_weights(prep, "game", 2, r)[:7].sum()) % 4 == 0
                   for r in range(40)]
    assert any(expect_fail) and not all(expect_fail)
    assert len(reps.replicate) == 40
    np.testing.assert_array_equal(~reps.converged, expect_fail)
    assert all(e == "stub failure" for e, f in zip(reps.status["error"], expect_fail) if f)
    assert all(e is None for e, f in zip(reps.status["error"], expect_fail) if not f)
    assert np.isnan(reps.params[np.array(expect_fail)]).all()
    derived = M.derived_quantities(reps.params, reps.names, MIX)
    derived["imb_exchange"] = derived["imb_exchange"].copy()
    derived["imb_exchange"][[i for i, f in enumerate(expect_fail) if not f][:2]] = np.nan
    fc = B.failure_counts(reps, derived)
    k = sum(expect_fail)
    assert fc["overall"]["failed"] == k and fc["overall"]["replicates"] == 40
    assert fc["B_P"]["failed"] == k and fc["imb_exchange"]["failed"] == k + 2
    assert fc["imb_exchange"]["nan"] == k + 2
    assert fc["B_P"]["interval_available"] is (k / 40 <= 0.01)
    s = B.status(load_self(), tmp_path, out, [MONTH], ["flaky"])
    assert s[0]["done"] == 40 and s[1]["done"] == 0 and s[1]["missing"] == ["0-39"]


def load_self():
    import sys
    return sys.modules[__name__]


def test_read_back_gap_check(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0])
    d = out / MONTH / "primary"
    (d / "band0-r0004-0007.parquet").unlink()
    reps = B.read_replicates(out, MONTH, "primary", 0, 12)
    assert reps.missing == [4, 5, 6, 7] and reps.gaps() == [(4, 7)] and not reps.complete
    with pytest.raises(ValueError, match="missing"):
        B.read_replicates(out, MONTH, "primary", 0, 12, strict=True)
    # missing at the end is only seen against n_expected
    assert B.read_replicates(out, MONTH, "primary", 0, 16).gaps() == [(4, 7), (12, 15)]
    # a repeated replicate is reported
    t = pq.read_table(d / "band0-r0000-0003.parquet")
    pq.write_table(t.slice(2, 2), d / "band0-r0002-0003.parquet")
    reps = B.read_replicates(out, MONTH, "primary", 0, 12)
    assert reps.duplicates == [2, 3] and len(reps.replicate) == 10
    # a file whose rows do not match its name is refused
    pq.write_table(t.slice(0, 2), d / "band0-r0008-0009.parquet")
    with pytest.raises(ValueError, match="do not match"):
        B.read_replicates(out, MONTH, "primary", 0, 12)
    # temporaries are ignored
    (d / "band0-r0008-0009.parquet").unlink()
    (d / f".band0-r0004-0007.parquet{B.TMP_MARK}1").write_bytes(b"x")
    assert B.read_replicates(out, MONTH, "primary", 0, 12).missing == [4, 5, 6, 7]


# --------------------------------------------------------------------------- run options


def test_time_budget_defers_batches(tmp_path):
    out = tmp_path / "out"
    s = run(tmp_path, out, max_minutes=0)
    assert s["written"] == 0 and s["deferred"] == 6
    assert not list((out / MONTH / "primary").glob("*.parquet"))
    s = run(tmp_path, out, max_minutes=60)
    assert s["written"] == 6 and s["deferred"] == 0


def test_seeds_json_checked(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0], replicates=range(0, 4))
    p = out / MONTH / "primary" / "seeds.json"
    rec = json.loads(p.read_text())
    rec["fit_index"] = 5
    p.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="seed scheme differs"):
        run(tmp_path, out, bands=[0])


def test_make_units_shares_one_band():
    batches = B.plan_batches(Path("/nonexistent"), MONTH, "primary", 7, range(8), 2)
    units = B.make_units(batches, 4)
    assert len(units) == 4 and all(len(u.batches) == 1 for u in units)
    batches += B.plan_batches(Path("/nonexistent"), MONTH, "primary", 6, range(8), 2)
    units = B.make_units(batches, 2)
    assert len(units) == 2 and {u.band for u in units} == {6, 7}


def test_spawn_workers_match_in_process(tmp_path):
    ref, par = tmp_path / "ref", tmp_path / "par"
    run(tmp_path, ref, fits=["primary", "S7"])
    env_before = {k: os.environ.get(k) for k in M.single_thread_env()}
    s = run(tmp_path, par, fits=["primary", "S7"], workers=2)
    assert {k: os.environ.get(k) for k in M.single_thread_env()} == env_before
    assert not s["errors"] and s["written"] == 6 + 2
    assert all(u["single_thread_env"] for u in s["units"])
    assert len({u["pid"] for u in s["units"]} - {os.getpid()}) >= 1
    for fit_id, bands in (("primary", (0, 1)), ("S7", (7,))):
        for band in bands:
            assert_same(B.read_replicates(ref, MONTH, fit_id, band, strict=True),
                        B.read_replicates(par, MONTH, fit_id, band, strict=True))


def test_cli_run_and_status(tmp_path, capsys):
    out = tmp_path / "out"
    rc = B.main(["run", "--month", MONTH, "--fits", "S7", "--bands", "0-7", "--batch-size",
                 "3", "--workers", "0", "--root", str(tmp_path), "--out", str(out),
                 "--backend", STUB])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["written"] == 2
    rc = B.main(["status", "--month", MONTH, "--fits", "S7,primary", "--root", str(tmp_path),
                 "--out", str(out), "--backend", STUB])
    text = capsys.readouterr().out
    assert rc == 0 and "S7          band 7:    6/6 in 2 batches, point yes" in text
    assert "primary     band 0:    0/12" in text and "missing 0-11" in text


# --------------------------------------------------------------------------- review fixes


def poison(band, replicates, fit_id="primary", fidx=0):
    prep = prepare(None, fit_id, MONTH, band)
    for r in replicates:
        POISON.add(digest(B.replicate_weights(prep, "game", fidx, r)))


def test_raising_replicate_written_as_failed_row(tmp_path):
    out = tmp_path / "out"
    poison(0, [5])
    s = run(tmp_path, out, bands=[0], batch_size=12)
    assert s["written"] == 1
    reps = B.read_replicates(out, MONTH, "primary", 0, 12, strict=True)
    bad = reps.replicate == 5
    assert not reps.converged[bad].any() and reps.converged[~bad].all()
    assert np.isnan(reps.params[bad]).all() and not np.isnan(reps.params[~bad]).any()
    assert reps.status["iterations"][bad].tolist() == [0]
    err = reps.status["error"][bad][0]
    assert err.startswith("exception: ValueError: poisoned replicate second line")
    assert len(err) <= B.ERROR_MAX_CHARS and "\n" not in err
    for p in M.PATTERNS:
        assert reps.status[f"n_games_{p}"][bad].tolist() == [-1]
        assert (reps.status[f"n_games_{p}"][~bad] >= 0).all()
    assert all(e is None for e in reps.status["error"][~bad])
    unit = s["units"][0]["batches"][0]
    assert unit["raised"] == 1 and unit["not_converged"] == 1


def test_too_many_raising_replicates_abort_batch(tmp_path):
    out = tmp_path / "out"
    poison(0, [4, 5])  # 2 of 12 > 10%
    with pytest.raises(B.BatchAborted, match="2 of 12 replicates raised"):
        run(tmp_path, out, bands=[0], batch_size=12)
    assert not list((out / MONTH / "primary").glob("*.parquet"))
    assert not list((out / MONTH / "primary").glob(f".*{B.TMP_MARK}*"))
    assert B.batch_aborts(1, 12) is False and B.batch_aborts(2, 12) is True
    assert B.batch_aborts(3, 3) is True and B.batch_aborts(2, 30) is False
    assert B.batch_aborts(4, 30) is True and B.batch_aborts(20, 200) is False
    assert B.batch_aborts(21, 200) is True
    # below 10 replicates only "all raised (n >= 3)" aborts
    assert B.batch_aborts(1, 2) is False and B.batch_aborts(2, 2) is False
    assert B.batch_aborts(1, 1) is False and B.batch_aborts(8, 9) is False
    assert B.batch_aborts(9, 9) is True and B.batch_aborts(2, 10) is True
    assert B.batch_aborts(1, 10) is False


def test_small_batch_with_raising_replicate_completes(tmp_path):
    out = tmp_path / "out"
    poison(0, [5])
    s = run(tmp_path, out, bands=[0], batch_size=2)
    assert s["written"] == 6 and not s["errors"]
    reps = B.read_replicates(out, MONTH, "primary", 0, 12, strict=True)
    assert reps.complete
    assert (~reps.converged).nonzero()[0].tolist() == [5]
    assert reps.status["error"][5].startswith("exception: ValueError: poisoned")


def test_memory_error_is_not_swallowed(tmp_path, monkeypatch):
    real_fit = fit

    def boom(prep, w, start_params=None):
        if w is None:
            return real_fit(prep, w, start_params)
        raise MemoryError
    monkeypatch.setattr(sys.modules[__name__], "fit", boom)
    with pytest.raises(MemoryError):
        run(tmp_path, tmp_path / "out", bands=[0], batch_size=12)


def test_fingerprint_checked_before_batches(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0], replicates=range(0, 4))
    p = out / MONTH / "primary" / "point-band0.json"
    point = json.loads(p.read_text())
    fp = point["fingerprint"]
    prep = prepare(None, "primary", MONTH, 0)
    assert fp == B.fingerprint(prep)
    assert fp["games"] == 500 and fp["rows"] == len(prep.y)
    assert set(point["code"]) == {"commit", "dirty"}
    assert {"X_sha256", "y_sha256"} <= set(fp)
    point["fingerprint"]["row_game_sha256"] = "0" * 64
    point["fingerprint"]["X_sha256"] = "1" * 64
    p.chmod(0o644)
    p.write_text(json.dumps(point))
    with pytest.raises(RuntimeError) as e:
        run(tmp_path, out, bands=[0])
    msg = str(e.value)
    assert "fingerprint differs from the prepared fit in X_sha256, row_game_sha256 (" in msg
    assert "0" * 64 in msg and "1" * 64 in msg and fp["X_sha256"] in msg
    assert len(list((out / MONTH / "primary").glob("*.parquet"))) == 1


def test_dirty_tree_refused_under_data(tmp_path, monkeypatch):
    head = B.code_commit()["commit"]  # the real HEAD, so the resume code check passes
    monkeypatch.setattr(B, "code_commit", lambda: {"commit": head, "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        run(tmp_path, tmp_path / "data" / "replicates", bands=[0], replicates=range(0, 2))
    with pytest.raises(RuntimeError, match="dirty"):
        run(tmp_path, None, bands=[0], replicates=range(0, 2))  # default out
    s = run(tmp_path, tmp_path / "data" / "replicates", bands=[0], replicates=range(0, 2),
            allow_dirty=True)
    assert s["written"] == 1
    s = run(tmp_path, tmp_path / "scratch", bands=[0], replicates=range(0, 2))
    assert s["written"] == 1
    monkeypatch.setattr(B, "code_commit", lambda: {"commit": head, "dirty": None})
    with pytest.raises(RuntimeError, match="dirty or unknown"):
        run(tmp_path, tmp_path / "data" / "replicates", bands=[1], replicates=range(0, 2))


def test_seeds_record_numpy_and_ordered_logit(tmp_path):
    out = tmp_path / "out"
    run(tmp_path, out, bands=[0], replicates=range(0, 2))
    p = out / MONTH / "primary" / "seeds.json"
    rec = json.loads(p.read_text())
    assert rec["numpy_version"] == np.__version__
    assert rec["ordered_logit_settings"] == ORDERED_LOGIT_SETTINGS
    major, minor = np.__version__.split(".")[:2]
    rec["numpy_version"] = f"{major}.{minor}.999"  # patch level may differ
    p.write_text(json.dumps(rec))
    run(tmp_path, out, bands=[0], replicates=range(0, 4))
    rec["numpy_version"] = f"{major}.{int(minor) + 1}.0"
    p.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="numpy_version"):
        run(tmp_path, out, bands=[0])


def test_split_band_point_fitted_once(tmp_path, monkeypatch):
    log = tmp_path / "points.log"
    monkeypatch.setenv("STUB_POINT_LOG", str(log))
    out = tmp_path / "out"
    s = run(tmp_path, out, bands=[0], batch_size=3, workers=4)
    assert not s["errors"] and s["written"] == 4
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("primary 0 ")
    assert sum(u["task"] == "unit" for u in s["units"]) == 4
    assert sum(u["task"] == "point" for u in s["units"]) == 1
    assert len({u["pid"] for u in s["units"]}) >= 2
    ref = tmp_path / "ref"
    monkeypatch.delenv("STUB_POINT_LOG")
    run(tmp_path, ref, bands=[0])
    assert_same(B.read_replicates(ref, MONTH, "primary", 0, 12, strict=True),
                B.read_replicates(out, MONTH, "primary", 0, 12, strict=True))


def test_broken_pool_attributed(tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_CRASH_BAND", "0")
    out = tmp_path / "out"
    s = run(tmp_path, out, batch_size=12, workers=1)
    errs = {e["band"]: e["error"] for e in s["errors"]}
    assert set(errs) == {0, 1}
    assert errs[0].startswith("was running in worker ")
    assert "when a pool worker died (one of 1 in-flight tasks lost its worker" in errs[0]
    assert errs[1].startswith("not attempted")
    assert (out / MONTH / "primary" / "point-band0.json").exists()
    assert not list((out / MONTH / "primary").glob("*.parquet"))
    monkeypatch.delenv("STUB_CRASH_BAND")
    s = run(tmp_path, out, batch_size=12)  # resumes
    assert s["written"] == 2


def test_check_parent_fallback(monkeypatch):
    class Exited(Exception):
        pass

    def fake_exit(code):
        raise Exited(code)

    monkeypatch.setattr(B.os, "_exit", fake_exit)
    monkeypatch.setattr(B, "_PARENT_PID", os.getppid())
    B._check_parent()  # parent alive: nothing happens
    monkeypatch.setattr(B, "_PARENT_PID", -12345)
    with pytest.raises(Exited, match=str(B.ORPHAN_EXIT)):
        B._check_parent()
    monkeypatch.setattr(B, "_PARENT_PID", None)
    B._check_parent()  # in-process: never exits


def _children(pid):
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        fields = stat.rsplit(")", 1)[1].split()
        if int(fields[1]) == pid and "spawn_main" in cmd and "resource_tracker" not in cmd:
            out.append(int(d.name))
    return out


def _alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_workers_die_with_killed_parent(tmp_path):
    out = tmp_path / "out"
    env = {**os.environ, "STUB_SLEEP": "0.3",
           "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent),
                                          os.environ.get("PYTHONPATH", "")])}
    cmd = [sys.executable, "-m", "piecevalue.bootstrap", "run", "--month", MONTH, "--fits",
           "primary", "--bands", "0-1", "--batch-size", "2", "--workers", "2", "--root",
           str(tmp_path), "--out", str(out), "--backend", STUB]
    parent = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t = time.time()
        workers = []
        while time.time() - t < 120:
            workers = _children(parent.pid)
            points = list((out / MONTH / "primary").glob("point-band*.json")) \
                if (out / MONTH / "primary").exists() else []
            if len(workers) == 2 and len(points) == 2:
                break
            assert parent.poll() is None, "run ended before it could be killed"
            time.sleep(0.2)
        assert len(workers) == 2
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=30)
        t = time.time()
        while any(_alive(w) for w in workers) and time.time() - t < 30:
            time.sleep(0.1)
        assert not any(_alive(w) for w in workers)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
    n_files = len(list((out / MONTH / "primary").glob("*.parquet")))
    with B.run_lock(out):  # the lock can be retaken
        pass
    time.sleep(1.0)
    assert len(list((out / MONTH / "primary").glob("*.parquet"))) == n_files
    s = run(tmp_path, out)  # resume in-process and compare with an uninterrupted run
    ref = tmp_path / "ref"
    run(tmp_path, ref)
    for band in (0, 1):
        assert_same(B.read_replicates(ref, MONTH, "primary", band, 12, strict=True),
                    B.read_replicates(out, MONTH, "primary", band, 12, strict=True))
    assert s["temporaries_removed"] >= 0


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                           *args], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo, *args):
    _git(repo, "commit", "-q", *args)
    return _git(repo, "rev-parse", "HEAD")


def test_code_change_between_point_commit_and_head(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src" / "piecevalue").mkdir(parents=True)
    for f in B.CODE_FILES:
        (repo / f).write_text("v1\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    _git(repo, "add", "-A")
    a = _commit(repo, "-m", "code")
    assert B.code_change(a, repo) is None  # same commit
    (repo / "data").mkdir()
    (repo / "data" / "batch.parquet").write_text("rows")
    (repo / "src" / "piecevalue" / "report.py").write_text("other module")
    _git(repo, "add", "-A")
    b = _commit(repo, "-m", "data and an unrelated module")
    assert b != a and B.code_change(a, repo) is None
    (repo / "src" / "piecevalue" / "model.py").write_text("v2\n")
    (repo / "uv.lock").write_text("v2\n")
    _commit(repo, "-am", "model change")
    why = B.code_change(a, repo)
    assert "code changed" in why and "src/piecevalue/model.py" in why and "uv.lock" in why
    assert B.code_change(b, repo) is not None
    assert "unknown" in B.code_change("unknown", repo)
    assert "unknown" in B.code_change(None, repo)
    assert "unknown to the repository" in B.code_change("0123456789abcdef" * 2 + "01234567",
                                                        repo)
    (tmp_path / "not-a-repo").mkdir()
    assert B.code_change(a, tmp_path / "not-a-repo") is not None  # no HEAD: refuse
    assert B.code_change(a, tmp_path / "missing") is not None
    # check_point refuses with the reason
    prep = prepare(None, "primary", MONTH, 0)
    point = {"names": list(prep.names), "fingerprint": B.fingerprint(prep),
             "code": {"commit": a, "dirty": False}}
    with pytest.raises(RuntimeError, match="refusing to resume: code changed .*model.py"):
        B.check_point(point, prep, "point-band0.json", repo=repo)
    point["code"]["commit"] = _git(repo, "rev-parse", "HEAD")
    B.check_point(point, prep, "point-band0.json", repo=repo)

import os

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import counts as C

GAME_SCHEMA = pa.schema(
    [
        ("game", pa.int64()), ("band", pa.int8()), ("cls", pa.int8()),
        ("rating_diff", pa.int16()), ("result", pa.float32()),
        ("n_plies", pa.int16()),
        ("white_player", pa.int64()), ("black_player", pa.int64()),
    ]
)
POS_SCHEMA = pa.schema(
    [
        ("game", pa.int64()), ("ply", pa.int16()), ("plies_to_end", pa.int16()),
        ("dP", pa.int8()), ("dN", pa.int8()), ("dB", pa.int8()), ("dR", pa.int8()),
        ("dQ", pa.int8()), ("BP", pa.int8()), ("phase", pa.int8()), ("stm", pa.int8()),
        ("clock", pa.float32()), ("promoted", pa.bool_()), ("anchor", pa.bool_()),
    ]
)


def games_table(rows):
    # rows: (game, band, cls, rating_diff, result)
    cols = list(zip(*rows))
    return pa.table(
        {
            "game": cols[0], "band": cols[1], "cls": cols[2], "rating_diff": cols[3],
            "result": cols[4], "n_plies": [60] * len(rows),
            "white_player": [None] * len(rows), "black_player": [None] * len(rows),
        },
        schema=GAME_SCHEMA,
    )


def pos_table(rows):
    # rows: (game, clock, dN)
    return pa.table(
        {
            "game": [r[0] for r in rows], "ply": [20] * len(rows),
            "plies_to_end": [30] * len(rows),
            "dP": [0] * len(rows), "dN": [r[2] for r in rows], "dB": [0] * len(rows),
            "dR": [0] * len(rows), "dQ": [0] * len(rows), "BP": [0] * len(rows),
            "phase": [1] * len(rows), "stm": [1] * len(rows),
            "clock": [r[1] for r in rows], "promoted": [False] * len(rows),
            "anchor": [False] * len(rows),
        },
        schema=POS_SCHEMA,
    )


def write(tmp_path, name, table):
    p = tmp_path / name
    pq.write_table(table, p)
    return p


def rows_of(t):
    return t.to_pylist()


def test_clock_bin_edges(tmp_path):
    clocks = [-3.0, -1.025, -1.0, -0.975, -0.25, -0.225, 0.0, 0.25, 0.275, 1.0, 1.025, None]
    expected = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 4, None]
    g = write(tmp_path, "g.parquet", games_table([(1, 0, 0, 0, 1.0)]))
    p = write(tmp_path, "p.parquet", pos_table([(1, c, 0) for c in clocks]))
    t = C.build_counts(g, p)
    # one row per distinct bin
    got = {r["clock_bin"]: r["n"] for r in rows_of(t)}
    exp = {}
    for b in expected:
        exp[b] = exp.get(b, 0) + 1
    assert got == exp
    # per-value check, one position each
    for c, b in zip(clocks, expected):
        pp = write(tmp_path, "one.parquet", pos_table([(1, c, 0)]))
        assert rows_of(C.build_counts(g, pp))[0]["clock_bin"] == b, c


def test_rd_bin_edges(tmp_path):
    diffs = [-1, -25, -26, 0, 24, 25, -300, 300]
    expected = [-1, -1, -2, 0, 0, 1, -12, 12]
    for d, e in zip(diffs, expected):
        g = write(tmp_path, "g.parquet", games_table([(1, 0, 0, d, 0.5)]))
        p = write(tmp_path, "p.parquet", pos_table([(1, 0.0, 0)]))
        r = rows_of(C.build_counts(g, p))
        assert r[0]["rd_bin"] == e, d


def test_types_and_keys(tmp_path):
    g = write(tmp_path, "g.parquet", games_table([(1, 3, 1, 10, 0.5)]))
    p = write(tmp_path, "p.parquet", pos_table([(1, None, 2)]))
    t = C.build_counts(g, p)
    assert t.schema == C.SCHEMA
    r = rows_of(t)[0]
    assert (r["band"], r["cls"], r["dN"], r["result"], r["clock_bin"], r["n"]) == (
        3, 1, 2, 0.5, None, 1)


def _inputs():
    games = [(i, i % 3, i % 2, (i * 37) % 200 - 100, (1.0, 0.5, 0.0)[i % 3]) for i in range(40)]
    pos = []
    for i in range(40):
        for k in range(i % 5 + 1):
            pos.append((i, [None, -2.0, -0.5, 0.0, 0.5, 2.0][(i + k) % 6], (i + k) % 3 - 1))
    return games, pos


def test_sum_n_and_null_last(tmp_path):
    games, pos = _inputs()
    g = write(tmp_path, "g.parquet", games_table(games))
    p = write(tmp_path, "p.parquet", pos_table(pos))
    t = C.build_counts(g, p)
    assert sum(t.column("n").to_pylist()) == len(pos)
    keys = [tuple(r[k] for k in C.KEYS) for r in rows_of(t)]
    srt = sorted(keys, key=lambda k: tuple((v is None, v if v is not None else 0) for v in k))
    assert keys == srt
    assert any(k[C.KEYS.index("clock_bin")] is None for k in keys)


def test_combine_equals_concatenated(tmp_path):
    games, pos = _inputs()
    # two chunks with disjoint game ids
    ga, gb = games[:20], games[20:]
    pa_, pb = [x for x in pos if x[0] < 20], [x for x in pos if x[0] >= 20]
    f = {}
    for name, gg, pp in (("a", ga, pa_), ("b", gb, pb), ("all", games, pos)):
        gp = write(tmp_path, f"g{name}.parquet", games_table(gg))
        pf = write(tmp_path, f"p{name}.parquet", pos_table(pp))
        f[name] = (gp, pf)
    ca, cb, call = (tmp_path / "ca.parquet", tmp_path / "cb.parquet", tmp_path / "call.parquet")
    C.write_counts(*f["a"], ca)
    C.write_counts(*f["b"], cb)
    C.write_counts(*f["all"], call)
    out = tmp_path / "out.parquet"
    nrows = C.combine_counts([ca, cb], out)
    combined = pq.read_table(out)
    assert nrows == combined.num_rows
    assert combined.equals(pq.read_table(call))
    assert combined.schema == C.SCHEMA
    # combining the same chunk twice doubles n
    out2 = tmp_path / "out2.parquet"
    C.combine_counts([ca, ca], out2)
    assert sum(pq.read_table(out2).column("n").to_pylist()) == 2 * sum(
        pq.read_table(ca).column("n").to_pylist())


def test_deterministic_bytes_and_atomic(tmp_path):
    games, pos = _inputs()
    g = write(tmp_path, "g.parquet", games_table(games))
    p = write(tmp_path, "p.parquet", pos_table(pos))
    o1, o2 = tmp_path / "o1.parquet", tmp_path / "sub" / "o2.parquet"
    n1 = C.write_counts(g, p, o1)
    n2 = C.write_counts(g, p, o2)
    assert n1 == n2 == pq.read_table(o1).num_rows
    assert o1.read_bytes() == o2.read_bytes()
    assert not list(tmp_path.glob("*.tmp")) and not list((tmp_path / "sub").glob("*.tmp"))


def test_cli_combine(tmp_path, capsys):
    games, pos = _inputs()
    g = write(tmp_path, "g.parquet", games_table(games))
    p = write(tmp_path, "p.parquet", pos_table(pos))
    d = tmp_path / "counts" / "2025-09"
    C.write_counts(g, p, d / "shard-00001.parquet")
    C.write_counts(g, p, d / "shard-00002.parquet")
    C.write_counts(g, p, d / "s5-shard-00001.parquet")
    assert C.main(["combine", "--month", "2025-09", "--root", str(tmp_path / "counts")]) == 0
    t = pq.read_table(tmp_path / "counts" / "2025-09.parquet")
    assert sum(t.column("n").to_pylist()) == 2 * len(pos)
    assert C.main(["combine", "--month", "2020-01", "--root", str(tmp_path / "counts")]) == 1


def test_write_counts_rejects_orphan_positions(tmp_path):
    g = write(tmp_path, "g.parquet", games_table([(1, 0, 0, 0, 1.0)]))
    p = write(tmp_path, "p.parquet", pos_table([(1, 0.0, 0), (2, 0.0, 0)]))
    out = tmp_path / "o.parquet"
    with pytest.raises(ValueError):
        C.write_counts(g, p, out)
    assert not out.exists()


@pytest.mark.parametrize("bad", ["../x", "2025-9", "20250-09", "2025-09/", "\u0662025-09", "2025-09\n"])
def test_cli_rejects_bad_month(tmp_path, bad):
    with pytest.raises(SystemExit) as e:
        C.main(["combine", "--month", bad, "--root", str(tmp_path)])
    assert e.value.code == 2


# ---------------------------------------------------------------------------
# DuckDB settings, schema nullability, reference mix

import json  # noqa: E402

import duckdb  # noqa: E402

from piecevalue import dbconfig, extract  # noqa: E402


def test_schema_only_clock_bin_nullable():
    assert {f.name for f in C.SCHEMA if f.nullable} == {"clock_bin"}


def test_extract_keeps_duckdb_config_name():
    assert extract.DUCKDB_CONFIG is dbconfig.DUCKDB_CONFIG


def test_connections_use_config(monkeypatch):
    seen = []
    real = duckdb.connect

    def spy(*a, **kw):
        seen.append(kw.get("config"))
        return real(*a, **kw)

    monkeypatch.setattr(C.duckdb, "connect", spy)
    with C._connect() as con:
        assert con.sql("SELECT current_setting('autoload_known_extensions')").fetchall() == [(False,)]
        assert con.sql("SELECT current_setting('autoinstall_known_extensions')").fetchall() == [(False,)]
        tmpdir = seen[0]["temp_directory"]
        assert os.path.isdir(tmpdir)
    assert not os.path.exists(tmpdir)
    cfg = seen[0]
    for k, v in dbconfig.DUCKDB_CONFIG.items():
        assert cfg[k] == v
    assert cfg["temp_directory"] != ".tmp"


def test_combine_old_all_nullable_file(tmp_path):
    old_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in C.SCHEMA])
    t = pa.table(
        {
            "band": [1, 1], "cls": [0, 0], "phase": [1, 1], "stm": [1, 1], "dP": [0, 0],
            "dN": [0, 0], "dB": [0, 0], "dR": [0, 0], "dQ": [0, 0], "BP": [0, 0],
            "rd_bin": [0, 0], "clock_bin": [None, None], "result": [1.0, 1.0], "n": [2, 3],
        },
        schema=old_schema,
    )
    a = write(tmp_path, "a.parquet", t)
    n = C.combine_counts([a], tmp_path / "out.parquet")
    out = pq.read_table(tmp_path / "out.parquet")
    assert n == 1 and out.column("n").to_pylist() == [5]
    assert out.schema.equals(C.SCHEMA)


def test_fetch_rejects_nulls_in_non_nullable(tmp_path):
    t = pa.table(
        {
            "band": [None], "cls": [0], "phase": [1], "stm": [1], "dP": [0], "dN": [0],
            "dB": [0], "dR": [0], "dQ": [0], "BP": [0], "rd_bin": [0], "clock_bin": [1],
            "result": [1.0], "n": [1],
        },
        schema=pa.schema([pa.field(f.name, f.type) for f in C.SCHEMA]),
    )
    a = write(tmp_path, "a.parquet", t)
    with pytest.raises((pa.ArrowInvalid, ValueError)):
        C.combine_counts([a], tmp_path / "out.parquet")


MONTH = "2025-09"


def _games(rows):
    return extract.GAMES_SCHEMA.empty_table().from_pylist(
        [
            {"game": g, "band": b, "cls": c, "rating_diff": 0, "result": 1.0, "n_plies": 60,
             "white_player": None, "black_player": None}
            for g, b, c in rows
        ],
        schema=extract.GAMES_SCHEMA,
    )


def _positions(rows):
    # rows: (game, phase)
    return pa.Table.from_pylist(
        [
            {"game": g, "ply": 20, "plies_to_end": 30, "dP": 0, "dN": 0, "dB": 0, "dR": 0,
             "dQ": 0, "BP": 0, "phase": ph, "stm": 1, "clock": 1.0, "promoted": False,
             "anchor": False}
            for g, ph in rows
        ],
        schema=extract.POSITIONS_SCHEMA,
    )


def _counts_file(path, n):
    t = pa.table(
        {k: [0] for k in C.KEYS} | {"n": [n]}, schema=pa.schema([pa.field(f.name, f.type) for f in C.SCHEMA])
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path)


@pytest.fixture(autouse=True)
def _clean_commit(monkeypatch):
    monkeypatch.setattr(extract, "code_commit", lambda: {"commit": "abc", "dirty": False})


def _make_root(tmp_path, quota=2, bands_games=None):
    """Two shards; 8 bands each with `quota` games in total (1 per shard)."""
    root = tmp_path / "root"
    layout = {
        # shard: games (id, band, cls), positions (game, phase)
        3: ([(g, g % 8, 1 if g % 8 < 2 else 0) for g in range(100, 108)],
            [(100, 0), (100, 1), (101, 2), (102, 1), (103, 0), (104, 2), (105, 1), (106, 0),
             (107, 0)]),
        7: ([(g, g % 8, 0) for g in range(200, 208)],
            [(200, 1), (201, 1), (202, 2), (203, 0), (204, 0), (205, 0), (206, 2), (207, 0)]),
    }
    lines = []
    for s, (games, pos) in layout.items():
        name = f"shard-{s:05d}.parquet"
        for kind, tbl in (("games", _games(games)), ("positions", _positions(pos))):
            p = root / "data" / kind / MONTH / name
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(tbl, p)
        _counts_file(root / "data" / "counts" / MONTH / name, len(pos))
        lines.append(
            {"shard": s, "rows_written": {"games": len(games), "positions": len(pos)},
             "games_per_band": {str(b): 1 for b in range(8)}}
        )
    # S5 files must be ignored
    for kind, tbl in (("games", _games([(900, 0, 1)])), ("positions", _positions([(900, 2)]))):
        pq.write_table(tbl, root / "data" / kind / MONTH / "s5-shard-00003.parquet")
    (root / "manifests").mkdir()
    (root / "manifests" / f"{MONTH}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8"
    )
    (root / "manifests" / f"{MONTH}-plan.json").write_text(json.dumps({"quota": quota}))
    return root, layout


def test_reference_mix_shares_and_s5_excluded(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    rc = C.main(["reference", "--month", MONTH, "--root", str(root)])
    assert rc == 0
    out = json.loads((root / "manifests" / f"{MONTH}-reference-mix.json").read_text())
    assert not (root / "manifests" / f"{MONTH}-reference-mix.json.tmp").exists()
    # 17 positions. rapid games: ids 104, 105 (bands 0, 1) -> positions (104,2),(105,1)
    assert out["n_positions"] == 17
    assert out["n_rapid"] == 2 and out["wR"] == 2 / 17
    # phase 1: (100,1),(102,1),(105,1),(200,1),(201,1) ; phase 2: (101),(104),(202),(206)
    assert out["n_mid"] == 5 and out["wM"] == 5 / 17
    assert out["n_light"] == 4 and out["wL"] == 4 / 17
    assert sum(out["n_positions_per_band"].values()) == 17
    assert out["shards"] == [3, 7]
    assert out["allow_incomplete"] is False
    assert set(out["sha256"]["games"]) == {"shard-00003.parquet", "shard-00007.parquet"}
    assert {"code_commit", "library_versions", "created_utc", "definition"} <= set(out)
    assert json.loads(capsys.readouterr().out)["wR"] == 2 / 17


def _fails(root, capsys, *extra):
    rc = C.main(["reference", "--month", MONTH, "--root", str(root), *extra])
    err = capsys.readouterr().err
    assert not (root / "manifests" / f"{MONTH}-reference-mix.json").exists() or rc == 0
    return rc, err


def test_reference_row_count_mismatch(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    mp = root / "manifests" / f"{MONTH}.jsonl"
    recs = [json.loads(x) for x in mp.read_text().splitlines()]
    recs[0]["rows_written"]["positions"] += 1
    mp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rc, err = _fails(root, capsys)
    assert rc == 1 and "positions file has" in err


def test_reference_missing_shard_file(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    (root / "data" / "positions" / MONTH / "shard-00007.parquet").unlink()
    rc, err = _fails(root, capsys)
    assert rc == 1 and "missing" in err


def test_reference_extra_shard_file(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    src = root / "data" / "games" / MONTH / "shard-00007.parquet"
    (root / "data" / "games" / MONTH / "shard-00009.parquet").write_bytes(src.read_bytes())
    rc, err = _fails(root, capsys)
    assert rc == 1 and "not in the manifest" in err


def test_reference_orphan_position(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    p = root / "data" / "positions" / MONTH / "shard-00007.parquet"
    t = pq.read_table(p)
    extra = _positions([(999, 1)])
    pq.write_table(pa.concat_tables([t, extra]), p)
    mp = root / "manifests" / f"{MONTH}.jsonl"
    recs = [json.loads(x) for x in mp.read_text().splitlines()]
    recs[1]["rows_written"]["positions"] += 1
    mp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rc, err = _fails(root, capsys)
    assert rc == 1 and "do not join" in err


def test_reference_counts_mismatch(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    _counts_file(root / "data" / "counts" / MONTH / "shard-00003.parquet", 1)
    rc, err = _fails(root, capsys)
    assert rc == 1 and "counts files" in err


def test_reference_below_quota(tmp_path, capsys):
    root, _ = _make_root(tmp_path, quota=3)
    rc, err = _fails(root, capsys)
    assert rc == 1 and "quota" in err and "--allow-incomplete" in err
    rc = C.main(["reference", "--month", MONTH, "--root", str(root), "--allow-incomplete"])
    assert rc == 0
    out = json.loads((root / "manifests" / f"{MONTH}-reference-mix.json").read_text())
    assert out["allow_incomplete"] is True


def test_reference_refuses_dirty_unless_allowed(tmp_path, monkeypatch, capsys):
    root, _ = _make_root(tmp_path)
    monkeypatch.setattr(extract, "code_commit", lambda: {"commit": "abc", "dirty": True})
    rc, err = _fails(root, capsys)
    assert rc == 1 and "--allow-dirty" in err
    monkeypatch.setattr(extract, "code_commit", lambda: {"commit": "abc", "dirty": None})
    assert _fails(root, capsys)[0] == 1
    assert C.main(["reference", "--month", MONTH, "--root", str(root), "--allow-dirty"]) == 0
    out = json.loads((root / "manifests" / f"{MONTH}-reference-mix.json").read_text())
    assert out["allow_dirty"] is True and out["role"] == "main" and out["force"] is False


def test_reference_refuses_overwrite_unless_force(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    assert C.main(["reference", "--month", MONTH, "--root", str(root)]) == 0
    capsys.readouterr()
    rc = C.main(["reference", "--month", MONTH, "--root", str(root)])
    assert rc == 1 and "--force" in capsys.readouterr().err
    assert C.main(["reference", "--month", MONTH, "--root", str(root), "--force"]) == 0
    out = json.loads((root / "manifests" / f"{MONTH}-reference-mix.json").read_text())
    assert out["force"] is True


def test_reference_refuses_other_month(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    rc = C.main(["reference", "--month", "2025-10", "--root", str(root)])
    assert rc == 1 and "main month" in capsys.readouterr().err


def test_reference_bad_class(tmp_path, capsys):
    root, _ = _make_root(tmp_path)
    p = root / "data" / "games" / MONTH / "shard-00003.parquet"
    t = pq.read_table(p)
    i = t.schema.get_field_index("cls")
    vals = t.column("cls").to_pylist()
    vals[4] = 2  # game 104 has positions
    pq.write_table(t.set_column(i, t.schema.field(i), pa.array(vals, pa.int8())), p)
    rc, err = _fails(root, capsys)
    assert rc == 1 and "class outside" in err


def test_connect_tmp_dir(tmp_path):
    with C._connect(tmp_path) as con:
        con.sql("SELECT 1").fetchall()
        assert any(tmp_path.iterdir())
    assert not any(tmp_path.iterdir())


def test_write_counts_spills_under_tmp_dir(tmp_path, monkeypatch):
    g = write(tmp_path, "g.parquet", games_table([(1, 0, 0, 10, 1.0)]))
    p = write(tmp_path, "p.parquet", pos_table([(1, 0.5, 0)]))
    wd = tmp_path / "wd"
    wd.mkdir()
    seen = []
    real = duckdb.connect

    def spy(*a, **kw):
        seen.append(kw["config"]["temp_directory"])
        return real(*a, **kw)

    monkeypatch.setattr(C.duckdb, "connect", spy)
    C.write_counts(g, p, tmp_path / "out.parquet", tmp_dir=wd)
    assert len(seen) == 2
    assert all(Path(t).parent == wd for t in seen)

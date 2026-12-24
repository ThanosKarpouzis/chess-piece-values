"""Loaders for the committed inputs: games, positions, manifests, the reference
mix, replicate batches, point files and seeds. Values are returned as stored;
nothing here interprets an estimate.

Games and positions are joined file by file (shard-N with shard-N, and
s5-shard-N with s5-shard-N), so the main sample and the S5 time-forfeit sample
are never mixed by accident. A ``sample`` column says which one a row is from.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
MONTHS = ("2025-09", "2024-09")
MAIN_MONTH = "2025-09"
N_BANDS = 8
REFERENCE_MIX = Path("manifests") / "2025-09-reference-mix.json"

_SHARD_RE = re.compile(r"^(s5-)?shard-(\d{5})\.parquet$")
_REPL_RE = re.compile(r"^band(\d)-r(\d{4})-(\d{4})\.parquet$")


class RefusalError(RuntimeError):
    """An input fails a precondition the spec requires; the check must not run on it."""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _root(root) -> Path:
    return ROOT if root is None else Path(root)


def shard_files(kind: str, month: str, root=None, s5: bool = False) -> dict[int, Path]:
    """{shard: path} of data/<kind>/<month>/ for the main sample, or the S5 files."""
    if kind not in ("games", "positions"):
        raise ValueError(kind)
    d = _root(root) / "data" / kind / month
    out = {}
    for p in sorted(d.iterdir()):
        m = _SHARD_RE.match(p.name)
        if m and bool(m.group(1)) == s5:
            out[int(m.group(2))] = p
    return out


PLAYER_COLS = ("white_player", "black_player")


def _read_games(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Games file as a frame; the nullable int64 player indices stay exact
    (pandas Int64) instead of becoming float64."""
    tbl = pq.read_table(path, columns=columns)
    df = tbl.to_pandas()
    for c in PLAYER_COLS:
        if c in tbl.column_names:
            df[c] = tbl.column(c).to_pandas(types_mapper=lambda t: pd.Int64Dtype())
    return df


def _samples(include_s5: bool, s5_only: bool) -> list[bool]:
    if s5_only:
        return [True]
    return [False, True] if include_s5 else [False]


def load_games(month: str, root=None, include_s5: bool = False, s5_only: bool = False,
               columns: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for s5 in _samples(include_s5, s5_only):
        for shard, p in shard_files("games", month, root, s5).items():
            df = _read_games(p, columns)
            df["shard"] = shard
            df["sample"] = "s5" if s5 else "main"
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no games files for {month}")
    return pd.concat(frames, ignore_index=True)


def load_positions(month: str, root=None, include_s5: bool = False,
                   s5_only: bool = False) -> pd.DataFrame:
    frames = []
    for s5 in _samples(include_s5, s5_only):
        for shard, p in shard_files("positions", month, root, s5).items():
            df = pq.read_table(p).to_pandas()
            df["shard"] = shard
            df["sample"] = "s5" if s5 else "main"
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no positions files for {month}")
    return pd.concat(frames, ignore_index=True)


def load_rows(month: str, root=None, include_s5: bool = False, s5_only: bool = False,
              bands: list[int] | None = None) -> pd.DataFrame:
    """Positions joined to their games on ``game``, file pair by file pair.

    Raises if a positions file has no games file, or a position has no game.
    Game columns ``n_plies``, ``white_player`` and ``black_player`` are kept."""
    frames = []
    for s5 in _samples(include_s5, s5_only):
        gfiles = shard_files("games", month, root, s5)
        pfiles = shard_files("positions", month, root, s5)
        if set(gfiles) != set(pfiles):
            raise RefusalError(f"{month} s5={s5}: games and positions shards differ")
        for shard in sorted(pfiles):
            g = _read_games(gfiles[shard])
            if g["game"].duplicated().any():
                raise RefusalError(f"{gfiles[shard]}: duplicate game index")
            p = pq.read_table(pfiles[shard]).to_pandas()
            j = p.merge(g, on="game", how="left", validate="many_to_one", indicator=True)
            if (j["_merge"] != "both").any():
                raise RefusalError(f"{pfiles[shard]}: positions without a game")
            j = j.drop(columns="_merge")
            j["shard"] = shard
            j["sample"] = "s5" if s5 else "main"
            if bands is not None:
                j = j.loc[j["band"].isin(bands)]
            frames.append(j)
    if not frames:
        raise FileNotFoundError(f"no rows for {month}")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Manifests

def load_manifest(month: str, root=None) -> list[dict]:
    p = _root(root) / "manifests" / f"{month}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def load_plan(month: str, root=None) -> dict:
    return json.loads((_root(root) / "manifests" / f"{month}-plan.json").read_text())


def load_reference_mix(root=None, path: str | Path | None = None,
                       verify_files: bool = False) -> dict:
    """wR, wM, wL from the one path of spec Changes item 8, with its refusals:
    missing file; month not 2025-09; role not main; written from a dirty tree
    (allow_dirty true or code_commit.dirty true); written for an incomplete
    month (allow_incomplete true, quota or games_per_band missing, or a band
    below the recorded quota). Also
    refuses weights that are not shares (outside [0, 1], or wM + wL > 1).
    With ``verify_files`` the recorded SHA-256 of every games and positions
    file is compared with the committed file."""
    p = _root(root) / REFERENCE_MIX if path is None else Path(path)
    if not p.is_file():
        raise RefusalError(f"reference mix missing: {p}")
    d = json.loads(p.read_text())
    if d.get("month") != MAIN_MONTH:
        raise RefusalError(f"reference mix month is {d.get('month')!r}, not {MAIN_MONTH}")
    if d.get("role") != "main":
        raise RefusalError(f"reference mix role is {d.get('role')!r}, not 'main'")
    if d.get("allow_dirty") is not False or (d.get("code_commit") or {}).get("dirty") is not False:
        raise RefusalError("reference mix was written from a dirty tree (or does not say)")
    if d.get("allow_incomplete") is not False:
        raise RefusalError("reference mix was written for an incomplete month (or does not say)")
    quota = d.get("quota")
    gpb = d.get("games_per_band")
    if quota is None or gpb is None:
        raise RefusalError("reference mix does not record quota and games_per_band")
    if sorted(int(b) for b in gpb) != list(range(N_BANDS)) or any(
            int(v) < int(quota) for v in gpb.values()):
        raise RefusalError("reference mix records a band below quota")
    w = {}
    for k in ("wR", "wM", "wL"):
        v = d.get(k)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
            raise RefusalError(f"reference mix {k} is not a share")
        w[k] = float(v)
    if w["wM"] + w["wL"] > 1:
        raise RefusalError("reference mix wM + wL exceeds 1")
    if verify_files:
        root_p = _root(root)
        for kind, files in (d.get("sha256") or {}).items():
            for name, digest in files.items():
                f = root_p / "data" / kind / MAIN_MONTH / name
                if sha256_file(f) != digest:
                    raise RefusalError(f"{f}: SHA-256 differs from the reference mix record")
    return {**w, "path": str(p), "sha256": sha256_file(p), "record": d}


# ---------------------------------------------------------------------------
# Replicates, point files, seeds

def replicate_dir(month: str, fit: str, root=None) -> Path:
    return _root(root) / "data" / "replicates" / month / fit


def replicate_files(month: str, fit: str, band: int, root=None) -> list[Path]:
    d = replicate_dir(month, fit, root)
    out = []
    for p in sorted(d.iterdir()):
        m = _REPL_RE.match(p.name)
        if m and int(m.group(1)) == band:
            out.append(p)
    return out


def load_replicates(month: str, fit: str, band: int, root=None,
                    expected_n: int | None = None) -> pd.DataFrame:
    """All batches of (month, fit, band), concatenated and sorted by replicate.

    Refuses unless each batch holds exactly the replicate numbers of its file
    name's range (lo..hi) and the batches together hold exactly 0..n-1: no
    duplicate, no gap, no missing batch inside the range. A missing final batch
    is caught only with ``expected_n``. A ``batch`` column names the source
    file; n is ``len(result)`` and also ``result.attrs["n_replicates"]``."""
    frames = []
    for p in replicate_files(month, fit, band, root):
        m = _REPL_RE.match(p.name)
        lo, hi = int(m.group(2)), int(m.group(3))
        df = pq.read_table(p).to_pandas()
        r = np.sort(df["replicate"].to_numpy())
        if not np.array_equal(r, np.arange(lo, hi + 1)):
            raise RefusalError(f"{p}: replicate numbers are not exactly {lo}-{hi}")
        df["batch"] = p.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no replicate files for {month}/{fit}/band{band}")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("replicate", kind="stable").reset_index(drop=True)
    n = len(out)
    if not np.array_equal(out["replicate"].to_numpy(), np.arange(n)):
        raise RefusalError(f"{month}/{fit}/band{band}: replicate numbers are not exactly "
                           f"0..{n - 1} (duplicate, gap or missing batch)")
    if expected_n is not None and n != expected_n:
        raise RefusalError(f"{month}/{fit}/band{band}: {n} replicates, expected {expected_n}")
    out.attrs["n_replicates"] = n
    return out


def load_point(month: str, fit: str, band: int, root=None) -> dict:
    return json.loads((replicate_dir(month, fit, root) / f"point-band{band}.json").read_text())


def load_seeds(month: str, fit: str, root=None) -> dict:
    return json.loads((replicate_dir(month, fit, root) / "seeds.json").read_text())


def coefficient_columns(df: pd.DataFrame) -> list[str]:
    """Float coefficient columns of a replicate frame, in file order."""
    meta = {"replicate", "converged", "iterations", "error", "zero_columns", "separation",
            "batch"}
    return [c for c in df.columns if c not in meta and not c.startswith("n_games_")
            and np.issubdtype(df[c].dtype, np.floating)]


# ---------------------------------------------------------------------------
# Input hashes

def file_hashes(paths, root=None) -> dict[str, str]:
    """{path relative to the repository root: SHA-256} for recording in check output."""
    r = _root(root)
    return {str(Path(p).resolve().relative_to(r.resolve())): sha256_file(p) for p in sorted(paths)}


def replicate_file_hashes(root=None) -> dict[str, str]:
    """SHA-256 of every file under data/replicates/ (batches, point files, seeds)."""
    d = _root(root) / "data" / "replicates"
    return file_hashes([p for p in d.rglob("*") if p.is_file()], root)


def row_file_hashes(month: str, root=None, include_s5: bool = True) -> dict[str, str]:
    """SHA-256 of the games and positions files of a month (S5 files included by default)."""
    paths = []
    for kind in ("games", "positions"):
        for s5 in _samples(include_s5, False):
            paths += list(shard_files(kind, month, root, s5).values())
    return file_hashes(paths, root)


def verify_inputs(report_inputs: dict, root=None) -> dict:
    """Check the committed inputs against report.json ``inputs`` and the
    reference-mix record. Refuses (RefusalError) when:

    - a manifest listed in ``inputs.manifests`` is missing or its SHA-256 differs;
    - the reference mix fails any check of ``load_reference_mix`` (with the
      per-file SHA-256 verification of the 2025-09 main rows);
    - the committed 2025-09 main games or positions files differ, as a set of
      file names, from the files recorded in the reference mix ``sha256``;
    - ``inputs.replicates.files`` (a count) differs from the number of files
      under data/replicates/.

    ``inputs.replicates.sha256`` is one aggregate digest whose construction is
    not documented in report.json, so it is returned for the record but not
    compared. Returns the hashes computed, for the check output."""
    r = _root(root)
    out: dict = {"manifests": {}}
    for name, digest in (report_inputs.get("manifests") or {}).items():
        f = r / "manifests" / name
        if not f.is_file():
            raise RefusalError(f"manifest listed in report.json inputs is missing: {name}")
        h = sha256_file(f)
        if h != digest:
            raise RefusalError(f"manifests/{name}: SHA-256 differs from report.json inputs")
        out["manifests"][name] = h
    mix = load_reference_mix(root=root, verify_files=True)
    recorded = mix["record"].get("sha256") or {}
    for kind in ("games", "positions"):
        committed = {p.name for p in shard_files(kind, MAIN_MONTH, root, s5=False).values()}
        if committed != set(recorded.get(kind) or {}):
            raise RefusalError(f"committed {MAIN_MONTH} {kind} files differ from the set "
                               "recorded in the reference mix")
    out["reference_mix_sha256"] = mix["sha256"]
    repl = replicate_file_hashes(root)
    reported = report_inputs.get("replicates") or {}
    if "files" in reported and int(reported["files"]) != len(repl):
        raise RefusalError(f"data/replicates/ holds {len(repl)} files, report.json inputs "
                           f"records {reported['files']}")
    out["replicates"] = repl
    out["replicates_aggregate_sha256_reported"] = reported.get("sha256")
    out["rows"] = {m: row_file_hashes(m, root) for m in MONTHS}
    return out


def recompute_reference_mix(rows: pd.DataFrame) -> dict[str, float]:
    """wR, wM, wL from loaded 2025-09 main-sample rows (positions joined to games):
    shares of rapid (cls 1), middle-phase (phase 1) and light-phase (phase 2)
    positions over all of them, all bands together. Refuses S5 rows."""
    if "sample" in rows and (rows["sample"] != "main").any():
        raise RefusalError("reference mix is computed from main-sample rows only")
    n = len(rows)
    if n == 0:
        raise RefusalError("no rows")
    return {"wR": float((rows["cls"] == 1).sum() / n),
            "wM": float((rows["phase"] == 1).sum() / n),
            "wL": float((rows["phase"] == 2).sum() / n),
            "n_positions": int(n)}

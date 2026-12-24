"""Bootstrap runner (spec 6.4; sensitivities of 6.3; Changes items 3, 7 and 8).

For each (month, fit, band) the runner prepares the fit's data once, writes the point estimate
(the fit on all data with the base weights) to ``point-band<b>.json`` and then refits the model
on resampled game weights, in batches of replicates written once to float32 parquet files.

Output layout, under ``out`` (default ``<root>/data/replicates``)::

    <month>/<fit_id>/seeds.json
    <month>/<fit_id>/point-band<b>.json
    <month>/<fit_id>/band<b>-r<start:04d>-<end:04d>.parquet    (start and end inclusive)

Batch file columns: ``replicate`` (int32), one float32 column per coefficient name,
``converged`` (bool), ``iterations`` (int16), ``error`` (string, null if none),
``zero_columns`` (string, comma-joined names, empty if none), ``separation`` (bool) and
``n_games_<pattern>`` (int32) for each sparse-rule pattern. Derived quantities are not stored.

The ``n_games_<pattern>`` columns are information only. The report judges the sparse rule once,
on the point fit (``point-band<b>.json``), and a replicate's derived quantity is NaN only when
its fit makes it so (failed fit, NaN coefficient). They are -1 in a row whose fit raised.

Seeds: replicate r of (month, fit, band) draws from
``numpy.random.default_rng(SeedSequence(FIXED_ENTROPY, spawn_key=(month_int, fit_index, band,
r)))``, so a replicate does not depend on batch boundaries, workers or the order of work.
``month_int`` is YYYYMM as an integer and ``fit_index`` the position of the fit in
``sensitivity.FIT_IDS``. The scheme is written to ``seeds.json`` in each fit directory, with the
numpy version and the GLM and ordered-logit settings, and checked on every later run (numpy by
major.minor).

Guarantees:

- Batch and point files are written to a temporary name in the same directory and then linked
  to their final name with ``os.link``, which fails if the name exists: a file is never
  rewritten, and a reader never sees a partial file. An existing batch file is skipped.
- Start values of every replicate come from the point JSON as read back from disk, so a resumed
  run computes the same replicates as an uninterrupted one.
- The point JSON holds a fingerprint of the prepared data (G, rows, SHA-256 of game_ids,
  row_game, base_weight, X, y and the column names) and the code commit. Before a unit runs a
  batch against an existing point JSON, the fingerprint is checked, and if HEAD is another
  commit, ``git diff`` of the model, sensitivity and bootstrap modules, pyproject.toml and
  uv.lock between the two must be empty (commits of data only pass); otherwise, or if a commit
  is unknown, the unit stops.
- With ``out`` under ``<root>/data/``, a dirty working tree is refused unless ``allow_dirty``.
- A run holds an exclusive lock on ``<out>/.lock``; at its start it deletes temporary files
  (``.<name>.tmp-<pid>``) left by a killed run. Readers ignore every name that is not a final
  batch name.
- Workers are started with the "spawn" method after ``model.single_thread_env()`` has been
  put into ``os.environ`` of the parent. A spawned worker is a new interpreter that inherits
  that environment at exec time, so BLAS and OpenMP see one thread before numpy is first
  imported in the worker (the initializer only checks the variables; it runs after the import
  of this module and so cannot be what sets them).
- Workers die with the parent: on Linux the initializer sets ``PR_SET_PDEATHSIG`` to SIGKILL,
  and every worker also compares ``os.getppid()`` with the parent's pid before each replicate
  and exits if they differ.
- When a band's batches are shared by several workers, its point estimate is fitted once, by a
  point-only task that runs before those units start.
- A replicate whose fit raises an exception (other than MemoryError) is written as a failed
  row: NaN params, converged False, iterations 0, ``error = "exception: <Type>: <message>"``.
  If, in a batch of at least 10, more than 10% of the replicates raise, or all of a batch of at
  least 3 do, the batch is not written and the unit stops, since that points to a code fault
  rather than to the data.
- ``max_minutes``: no batch is started after the budget; batches already running finish and
  are written, so a run can overrun the budget by up to one batch (plus a prepare and point
  fit) per worker.

The fit backend is a module with ``FIT_IDS``, ``get_spec``, ``prepare`` and ``fit`` (default
``piecevalue.sensitivity``, imported lazily), as fixed in the Phase 4 interface.

CLI::

    python -m piecevalue.bootstrap run --month 2025-09 --fits primary,S2 --bands 0-7 \\
        --batch-size 200 --workers 4 --max-minutes 100 [--root DIR] [--out DIR] [--allow-dirty]
    python -m piecevalue.bootstrap status --month 2025-09 [--fits ...] [--root DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import importlib
import itertools
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from piecevalue.extract import code_commit
from piecevalue.model import GLM_SETTINGS, PATTERNS, single_thread_env

FIXED_ENTROPY = 202612206404  # spec 6.4; never change once replicates exist
DEFAULT_BACKEND = "piecevalue.sensitivity"
SEED_SCHEME_VERSION = 1
STATUS_COLUMNS = ("replicate", "converged", "iterations", "error", "zero_columns", "separation",
                  *(f"n_games_{p}" for p in PATTERNS))
BATCH_RE = re.compile(r"^band(\d+)-r(\d{4,})-(\d{4,})\.parquet$")
TMP_MARK = ".tmp-"
CODE_REPO = Path(__file__).resolve().parents[2]
# Files whose change between the point fit's commit and HEAD refuses a resume.
CODE_FILES = ("src/piecevalue/model.py", "src/piecevalue/sensitivity.py",
              "src/piecevalue/bootstrap.py", "src/piecevalue/counts.py",
              "src/piecevalue/extract.py", "pyproject.toml", "uv.lock")
DEFAULT_BATCH_SIZE = 200
ERROR_MAX_CHARS = 300
RAISE_SHARE_MAX = 0.10  # more than this share of a batch raising aborts the batch
FAIL_SHARE_MAX = 0.01  # spec 6.4: more than 1% failed -> interval unavailable


# --------------------------------------------------------------------------- backend


def load_backend(name: str = DEFAULT_BACKEND):
    """Import the fit backend module by name (lazily, so this module works without it)."""
    return importlib.import_module(name)


def month_int(month: str) -> int:
    m = re.fullmatch(r"(\d{4})-(\d{2})", month)
    if not m:
        raise ValueError(f"month must be YYYY-MM, not {month!r}")
    return int(m.group(1)) * 100 + int(m.group(2))


def fit_index(backend, fit_id: str) -> int:
    ids = tuple(backend.FIT_IDS)
    if fit_id not in ids:
        raise ValueError(f"unknown fit {fit_id!r}; known: {ids}")
    return ids.index(fit_id)


# --------------------------------------------------------------------------- seeds and weights


def replicate_seed(month: str, fit_idx: int, band: int, replicate: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        entropy=FIXED_ENTROPY,
        spawn_key=(month_int(month), int(fit_idx), int(band), int(replicate)))


def multinomial_counts(n: int, rng: np.random.Generator) -> np.ndarray:
    """Multinomial(n draws, n categories, equal probabilities) as int64 counts.

    Drawn as ``bincount(rng.integers(0, n, size=n), minlength=n)``: n independent uniform
    draws, which is exactly the equal-probability multinomial.
    """
    if n <= 0:
        raise ValueError("need at least one category")
    return np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.int64)


def game_resample_counts(n_games: int, seed: np.random.SeedSequence) -> np.ndarray:
    """Game bootstrap: multinomial with G draws over the G games; sums to G."""
    return multinomial_counts(int(n_games), np.random.default_rng(seed))


def player_resample_counts(white, black, seed: np.random.SeedSequence) -> np.ndarray:
    """S7 (Changes item 8): multinomial with N draws over the N distinct players of the games
    (sorted by player id); game weight = c_white * c_black (int64)."""
    white = np.asarray(white, dtype=np.int64)
    black = np.asarray(black, dtype=np.int64)
    if white.shape != black.shape:
        raise ValueError("white and black must have the same length")
    players = np.unique(np.concatenate([white, black]))
    c = multinomial_counts(players.size, np.random.default_rng(seed))
    return c[np.searchsorted(players, white)] * c[np.searchsorted(players, black)]


def replicate_weights(prep, resample_unit: str, fit_idx: int, replicate: int) -> np.ndarray:
    """Game weights (length G, float64) of one replicate: resample counts x base_weight."""
    seed = replicate_seed(prep.month, fit_idx, prep.band, replicate)
    if resample_unit == "game":
        counts = game_resample_counts(len(prep.game_ids), seed)
    elif resample_unit == "player":
        if prep.white_player is None or prep.black_player is None:
            raise ValueError("player resampling needs white_player and black_player")
        counts = player_resample_counts(prep.white_player, prep.black_player, seed)
    else:
        raise ValueError(f"unknown resample unit {resample_unit!r}")
    return counts.astype(np.float64) * np.asarray(prep.base_weight, dtype=np.float64)


def seed_record(backend, month: str, fit_id: str, resample_unit: str) -> dict:
    return {
        "scheme_version": SEED_SCHEME_VERSION,
        "bit_generator": "numpy.random.default_rng(SeedSequence) (PCG64)",
        "seed_sequence": {"entropy": FIXED_ENTROPY,
                          "spawn_key": "(month_int, fit_index, band, replicate)"},
        "month": month,
        "month_int": month_int(month),
        "fit_id": fit_id,
        "fit_index": fit_index(backend, fit_id),
        "fit_ids": list(backend.FIT_IDS),
        "resample_unit": resample_unit,
        "draw": ("counts = bincount(rng.integers(0, K, size=K), minlength=K): multinomial with "
                 "K draws over K units, equal probabilities"),
        "units": ("K = G games, in the order of PreparedFit.game_ids" if resample_unit == "game"
                  else "K = N distinct players of white_player and black_player, sorted by id"),
        "game_weight": ("counts[game] * base_weight[game]" if resample_unit == "game"
                        else "counts[white] * counts[black] * base_weight[game]"),
        "start_params": "point estimate params from point-band<b>.json (NaN entries set to 0)",
        "glm_settings": GLM_SETTINGS,
        "ordered_logit_settings": getattr(backend, "ORDERED_LOGIT_SETTINGS", None),
        "numpy_version": np.__version__,
    }


def _major_minor(version: str) -> str:
    return ".".join(str(version).split(".")[:2])


# --------------------------------------------------------------------------- files


def fit_dir(out, month: str, fit_id: str) -> Path:
    return Path(out) / month / fit_id


def batch_name(band: int, start: int, end: int) -> str:
    return f"band{int(band)}-r{int(start):04d}-{int(end):04d}.parquet"


def point_name(band: int) -> str:
    return f"point-band{int(band)}.json"


def write_once(path: Path, data: bytes) -> bool:
    """Write ``data`` to ``path`` atomically, never replacing an existing file.

    Writes a temporary file in the same directory, fsyncs it and links it to ``path``
    (``os.link`` fails if ``path`` exists). Returns True if written, False if ``path`` existed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}{TMP_MARK}{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        return True
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def _json_safe(v):
    if is_dataclass(v) and not isinstance(v, type):
        return _json_safe(asdict(v))
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def _dumps(obj) -> bytes:
    return (json.dumps(_json_safe(obj), indent=1, sort_keys=False, allow_nan=False) + "\n").encode()


def ensure_seeds(backend, out, month: str, fit_id: str, resample_unit: str) -> None:
    """Write ``seeds.json`` once; on later runs check that it matches the current scheme."""
    path = fit_dir(out, month, fit_id) / "seeds.json"
    rec = _json_safe(seed_record(backend, month, fit_id, resample_unit))
    if not path.exists():
        write_once(path, _dumps(rec))
    have = json.loads(path.read_text())
    diff = sorted(k for k in set(have) | set(rec)
                  if k != "numpy_version" and have.get(k) != rec.get(k))
    if _major_minor(have.get("numpy_version", "")) != _major_minor(rec["numpy_version"]):
        diff.append("numpy_version (major.minor)")
    if diff:
        raise RuntimeError(f"{path}: seed scheme differs from the recorded one in "
                           f"{', '.join(diff)}")


def clean_temporaries(out) -> int:
    """Delete temporary files left by a killed run under ``out`` (call with the lock held)."""
    n = 0
    for p in Path(out).rglob(f".*{TMP_MARK}*"):
        if p.is_file():
            p.unlink()
            n += 1
    return n


@contextlib.contextmanager
def run_lock(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another bootstrap run holds {out / '.lock'}") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def existing_batches(out, month: str, fit_id: str, band: int) -> list[tuple[int, int, Path]]:
    """(start, end, path) of the final batch files of one band, sorted by start."""
    d = fit_dir(out, month, fit_id)
    found = []
    if d.is_dir():
        for p in d.iterdir():
            m = BATCH_RE.match(p.name)
            if m and int(m.group(1)) == int(band):
                found.append((int(m.group(2)), int(m.group(3)), p))
    return sorted(found)


# --------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class Batch:
    month: str
    fit_id: str
    band: int
    start: int  # inclusive
    end: int    # inclusive

    @property
    def name(self) -> str:
        return batch_name(self.band, self.start, self.end)

    def replicates(self) -> range:
        return range(self.start, self.end + 1)


def plan_batches(out, month: str, fit_id: str, band: int, replicates: range,
                 batch_size: int) -> list[Batch]:
    """Batches covering the replicates in ``replicates`` that no existing file covers.

    Boundaries fall on multiples of ``batch_size`` (r0000-0049, r0050-0099, ... for 50), cut
    short where an existing file already covers a replicate, so a resume with another batch
    size never duplicates a replicate.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    covered = set()
    for s, e, _ in existing_batches(out, month, fit_id, band):
        covered.update(range(s, e + 1))
    todo = [r for r in replicates if r not in covered]
    batches: list[Batch] = []
    run: list[int] = []

    def flush():
        if run:
            batches.append(Batch(month, fit_id, int(band), run[0], run[-1]))
            run.clear()

    for r in todo:
        if run and (r != run[-1] + 1 or r % batch_size == 0):
            flush()
        run.append(r)
    flush()
    return batches


@dataclass
class Unit:
    """Work for one worker: batches of one (month, fit, band), run in sequence."""

    month: str
    fit_id: str
    band: int
    batches: list[Batch] = field(default_factory=list)


def make_units(batches: list[Batch], workers: int) -> list[Unit]:
    """Group batches by (month, fit, band); if there are fewer groups than workers, split the
    largest groups so the workers share a band's batches (each then prepares the band once)."""
    groups: dict[tuple, Unit] = {}
    for b in batches:
        key = (b.month, b.fit_id, b.band)
        groups.setdefault(key, Unit(*key)).batches.append(b)
    units = list(groups.values())
    while units and len(units) < workers:
        units.sort(key=lambda u: -sum(len(b.replicates()) for b in u.batches))
        big = units[0]
        if len(big.batches) < 2:
            break
        half = len(big.batches) // 2
        units[0:1] = [Unit(big.month, big.fit_id, big.band, big.batches[:half]),
                      Unit(big.month, big.fit_id, big.band, big.batches[half:])]
    units.sort(key=lambda u: -sum(len(b.replicates()) for b in u.batches))
    return units


# --------------------------------------------------------------------------- one band


def _start_params(point: dict):
    p = np.array([np.nan if v is None else v for v in point["params"]], dtype=np.float64)
    if not np.isfinite(p).any():
        return None
    return np.where(np.isfinite(p), p, 0.0)


def band_counts(prep, sparse: dict | None = None) -> dict:
    """describe_band-style counts from a PreparedFit (all games, base weights)."""
    row_game = np.asarray(prep.row_game)
    res = np.asarray(prep.game_result, dtype=np.float64)
    G = len(prep.game_ids)
    out = {
        "games": int(G),
        "games_with_positions": int(np.unique(row_game).size),
        "positions": int(len(prep.y)),
        "base_weight_sum": float(np.sum(prep.base_weight)),
        "draw_rate": float((res == 0.5).mean()) if G else math.nan,
        "white_score": float(res.mean()) if G else math.nan,
        "n_excluded_null_clock": int(prep.n_excluded_null_clock),
    }
    if sparse:
        out["games_by_pattern"] = {p: int(c.n_games) for p, c in sparse.items()}
    if getattr(prep, "white_player", None) is not None:
        out["players"] = int(np.unique(np.concatenate(
            [np.asarray(prep.white_player), np.asarray(prep.black_player)])).size)
    extra = getattr(prep, "describe", None)
    if extra:
        out["describe_band"] = extra
    return out


def _sha256(arr, dtype) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr), dtype=dtype).tobytes()).hexdigest()


def fingerprint(prep) -> dict:
    """Identity of a prepared fit's data, stored in the point JSON and checked on resume."""
    return {
        "games": int(len(prep.game_ids)),
        "rows": int(len(prep.y)),
        "game_ids_sha256": _sha256(prep.game_ids, np.int64),
        "row_game_sha256": _sha256(prep.row_game, np.int64),
        "base_weight_sha256": _sha256(prep.base_weight, np.float64),
        "X_sha256": _sha256(prep.X, np.float64),
        "y_sha256": _sha256(prep.y, np.float64),
        "names_sha256": hashlib.sha256(json.dumps(list(prep.names)).encode()).hexdigest(),
    }


def point_record(prep, res) -> dict:
    return {
        "month": prep.month, "fit_id": prep.fit_id, "band": int(prep.band),
        "names": list(prep.names),
        "params": np.asarray(res.params, dtype=np.float64),
        "converged": bool(res.converged), "iterations": int(res.iterations),
        "error": res.error, "zero_columns": list(res.zero_columns),
        "separation": bool(res.separation),
        "sparse": {p: asdict(c) if is_dataclass(c) else c for p, c in res.sparse.items()},
        "derived": res.derived,
        "counts": band_counts(prep, res.sparse),
        "n_excluded_null_clock": int(prep.n_excluded_null_clock),
        "weights": "base_weight",
        "fingerprint": fingerprint(prep),
        "code": code_commit(),
        "glm_settings": GLM_SETTINGS,
    }


def _git(repo, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=60)


def code_change(point_commit, repo=None) -> str | None:
    """Why the code at HEAD may not resume replicates of a point fit made at ``point_commit``,
    or None if it may: same commit, or no change in ``CODE_FILES`` between the two (commits
    that touch only data pass). An unknown commit on either side refuses."""
    repo = CODE_REPO if repo is None else Path(repo)
    try:
        head = _git(repo, "rev-parse", "HEAD")
        if head.returncode != 0:
            return "HEAD commit unknown"
        head = head.stdout.strip()
        if not point_commit or point_commit == "unknown":
            return "point fit's commit unknown"
        if point_commit == head:
            return None
        known = _git(repo, "cat-file", "-e", f"{point_commit}^{{commit}}")
        if known.returncode != 0:
            return f"point fit's commit {point_commit} unknown to the repository"
        d = _git(repo, "diff", "--quiet", point_commit, head, "--", *CODE_FILES)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"git failed: {exc}"
    if d.returncode == 0:
        return None
    if d.returncode == 1:
        changed = _git(repo, "diff", "--name-only", point_commit, head, "--", *CODE_FILES)
        return (f"code changed between the point fit's commit {point_commit} and HEAD {head}: "
                f"{', '.join(changed.stdout.split())}")
    return f"git diff failed: {d.stderr.strip()}"


def check_point(point: dict, prep, path, repo=None) -> None:
    """Refuse a point JSON whose names or data fingerprint differ from the prepared fit, or
    whose code commit differs from HEAD in ``CODE_FILES`` (see ``code_change``)."""
    if tuple(point["names"]) != tuple(prep.names):
        raise RuntimeError(f"{path}: names differ from the prepared fit")
    want = fingerprint(prep)
    have = point.get("fingerprint") or {}
    diff = sorted(k for k in set(want) | set(have) if have.get(k) != want.get(k))
    if diff:
        detail = "; ".join(f"{k}: point {have.get(k)!r}, data {want.get(k)!r}" for k in diff)
        raise RuntimeError(f"{path}: data fingerprint differs from the prepared fit in "
                           f"{', '.join(diff)} ({detail})")
    why = code_change((point.get("code") or {}).get("commit"), repo)
    if why:
        raise RuntimeError(f"{path}: refusing to resume: {why}")


def ensure_point(backend, prep, out) -> tuple[dict, float]:
    """Point estimate of the band: fitted and written once if missing, then read back and
    checked against the prepared fit (names and data fingerprint)."""
    path = fit_dir(out, prep.month, prep.fit_id) / point_name(prep.band)
    secs = 0.0
    if not path.exists():
        t = time.perf_counter()
        res = backend.fit(prep, None, start_params=None)
        secs = time.perf_counter() - t
        write_once(path, _dumps(point_record(prep, res)))
    point = json.loads(path.read_text())
    check_point(point, prep, path)
    return point, secs


def batch_table(names, replicate_ids, results) -> pa.Table:
    names = tuple(names)
    clash = set(names) & set(STATUS_COLUMNS)
    if clash:
        raise ValueError(f"coefficient names clash with status columns: {sorted(clash)}")
    P = np.array([np.asarray(r.params, dtype=np.float64) for r in results]).reshape(
        len(results), len(names))
    cols = {"replicate": pa.array(np.asarray(replicate_ids, dtype=np.int32), pa.int32())}
    for j, n in enumerate(names):
        cols[n] = pa.array(P[:, j].astype(np.float32), pa.float32())
    cols["converged"] = pa.array([bool(r.converged) for r in results], pa.bool_())
    it = np.array([r.iterations for r in results], dtype=np.int64)
    if (it < -32768).any() or (it > 32767).any():
        raise ValueError("iterations outside int16")
    cols["iterations"] = pa.array(it.astype(np.int16), pa.int16())
    cols["error"] = pa.array([None if r.error is None else str(r.error) for r in results],
                             pa.string())
    cols["zero_columns"] = pa.array([",".join(map(str, r.zero_columns)) for r in results],
                                    pa.string())
    cols["separation"] = pa.array([bool(r.separation) for r in results], pa.bool_())
    for p in PATTERNS:
        cols[f"n_games_{p}"] = pa.array(
            [int(r.sparse[p].n_games) if p in r.sparse else -1 for r in results], pa.int32())
    return pa.table(cols)


def table_bytes(tbl: pa.Table) -> bytes:
    """Parquet bytes of a batch, with settings chosen for size (files count against the data
    budget): zstd, no dictionary pages or statistics, no embedded Arrow schema (every column
    type is native to parquet, so it reads back unchanged; key-value metadata would need that
    schema, so a batch carries none: its identity is its path), byte-stream-split encoding for
    the float32 columns."""
    floats = [f.name for f in tbl.schema if f.type == pa.float32()]
    sink = pa.BufferOutputStream()
    pq.write_table(tbl, sink, compression="zstd", use_dictionary=False, write_statistics=False,
                   store_schema=False, column_encoding={n: "BYTE_STREAM_SPLIT" for n in floats})
    return sink.getvalue().to_pybytes()


# Worker-local state: one prepared band at a time; the parent's pid (set in workers only).
_CACHE: dict = {"key": None, "prep": None}
_PARENT_PID: int | None = None
PR_SET_PDEATHSIG = 1
ORPHAN_EXIT = 75


def _get_prep(backend, root, month, fit_id, band):
    key = (str(root), month, fit_id, int(band))
    if _CACHE["key"] != key:
        _CACHE["key"] = _CACHE["prep"] = None
        prep = backend.prepare(root, fit_id, month, int(band))
        _CACHE["key"], _CACHE["prep"] = key, prep
    return _CACHE["prep"]


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB


def _check_parent() -> None:
    """In a worker: exit at once if the parent that started it is gone (portable fallback to
    PR_SET_PDEATHSIG)."""
    if _PARENT_PID is not None and os.getppid() != _PARENT_PID:
        print(f"[bootstrap {os.getpid()}] parent {_PARENT_PID} is gone; exiting",
              file=sys.stderr, flush=True)
        os._exit(ORPHAN_EXIT)


@dataclass
class RaisedFit:
    """A replicate whose fit raised: written as a failed row."""

    params: np.ndarray
    error: str
    converged: bool = False
    iterations: int = 0
    zero_columns: tuple = ()
    separation: bool = False
    sparse: dict = field(default_factory=dict)  # n_games_* = -1


def _exception_text(exc: BaseException) -> str:
    text = f"exception: {type(exc).__name__}: {exc}".replace("\n", " ")
    return text if len(text) <= ERROR_MAX_CHARS else text[:ERROR_MAX_CHARS - 3] + "..."


def batch_aborts(n_raised: int, n: int) -> bool:
    """A batch is not written if, with at least 10 replicates, more than 10% raised, or if all
    of at least 3 raised. Otherwise the raising replicates are written as failed rows."""
    return (n >= 10 and n_raised > RAISE_SHARE_MAX * n) or (n >= 3 and n_raised == n)


class BatchAborted(RuntimeError):
    """Too many replicates of a batch raised: a code fault, not a data problem."""


def _mark(marker: Path | None, what: str) -> None:
    if marker is not None:
        marker.with_name(f"{marker.name}.{what}").write_text(str(os.getpid()))


def _band_ready(backend, root, out, month, fit_id, band, log):
    t = time.perf_counter()
    prep = _get_prep(backend, root, month, fit_id, band)
    log["prepare_seconds"] = time.perf_counter() - t
    point, log["point_seconds"] = ensure_point(backend, prep, out)
    return prep, _start_params(point)


def run_point(month: str, fit_id: str, band: int, *, backend_name: str, root, out,
              deadline: float | None, marker: Path | None = None) -> dict:
    """Point-only task: prepare the band and write its point JSON if missing."""
    _mark(marker, "started")
    log = {"month": month, "fit_id": fit_id, "band": int(band), "pid": os.getpid(),
           "task": "point",
           "single_thread_env": all(os.environ.get(k) == v for k, v in single_thread_env().items()),
           "prepare_seconds": None, "point_seconds": None, "batches": []}
    if deadline is None or time.time() < deadline:
        _check_parent()
        _band_ready(load_backend(backend_name), root, out, month, fit_id, band, log)
    else:
        log["deferred"] = True
    log["peak_rss_mb"] = _peak_rss_mb()
    _mark(marker, "done")
    return log


def run_unit(unit: Unit, *, backend_name: str, root, out, deadline: float | None,
             marker: Path | None = None) -> dict:
    """Run one unit's batches in sequence (in a worker or in-process)."""
    _mark(marker, "started")
    backend = load_backend(backend_name)
    spec = backend.get_spec(unit.fit_id)
    fidx = fit_index(backend, unit.fit_id)
    d = fit_dir(out, unit.month, unit.fit_id)
    log = {"month": unit.month, "fit_id": unit.fit_id, "band": unit.band, "pid": os.getpid(),
           "task": "unit",
           "single_thread_env": all(os.environ.get(k) == v for k, v in single_thread_env().items()),
           "prepare_seconds": None, "point_seconds": None, "batches": []}
    prep = start = None
    for b in unit.batches:
        entry = {"name": b.name, "start": b.start, "end": b.end}
        log["batches"].append(entry)
        if (d / b.name).exists():
            entry["status"] = "skipped"
            continue
        if deadline is not None and time.time() >= deadline:
            entry["status"] = "deferred"
            continue
        if prep is None:
            _check_parent()
            prep, start = _band_ready(backend, root, out, unit.month, unit.fit_id, unit.band, log)
        t = time.perf_counter()
        results = []
        n_raised = 0
        for r in b.replicates():
            _check_parent()
            w = replicate_weights(prep, spec.resample_unit, fidx, r)
            try:
                results.append(backend.fit(prep, w, start_params=start))
            except MemoryError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad replicate must not block a band
                n_raised += 1
                results.append(RaisedFit(params=np.full(len(prep.names), np.nan),
                                         error=_exception_text(exc)))
        secs = time.perf_counter() - t
        n = len(results)
        if batch_aborts(n_raised, n):
            first = next(r.error for r in results if isinstance(r, RaisedFit))
            raise BatchAborted(f"{b.month} {b.fit_id} {b.name}: {n_raised} of {n} replicates "
                               f"raised (first: {first}); batch not written")
        written = write_once(d / b.name, table_bytes(
            batch_table(prep.names, list(b.replicates()), results)))
        entry.update(status="written" if written else "skipped", fit_seconds=secs,
                     seconds_per_fit=secs / n, replicates=n, raised=n_raised,
                     not_converged=int(sum(not r.converged for r in results)))
        print(f"[bootstrap {os.getpid()}] {b.month} {b.fit_id} band {b.band} {b.name}: "
              f"{entry['status']}, {n} fits in {secs:.1f} s, "
              f"{entry['not_converged']} not converged ({n_raised} raised)",
              file=sys.stderr, flush=True)
    log["peak_rss_mb"] = _peak_rss_mb()
    _mark(marker, "done")
    return log


# --------------------------------------------------------------------------- run


def _set_pdeathsig() -> bool:
    """Linux: ask the kernel to SIGKILL this process when its parent dies."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _worker_init(expected: dict, parent_pid: int) -> None:
    global _PARENT_PID
    _PARENT_PID = int(parent_pid)
    _set_pdeathsig()
    _check_parent()  # the parent may have died before prctl took effect
    missing = {k: v for k, v in expected.items() if os.environ.get(k) != v}
    if missing:
        raise RuntimeError(f"worker started without single-thread environment: {missing}")


@contextlib.contextmanager
def _env(extra: dict):
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def plan(backend, root, out, months, fit_ids, bands=None, batch_size=DEFAULT_BATCH_SIZE,
         replicates: range | None = None) -> list[Batch]:
    """All missing batches for the given months, fits and bands (bands default to the fit's)."""
    batches = []
    for month in months:
        for fit_id in fit_ids:
            spec = backend.get_spec(fit_id)
            if month not in spec.months():
                continue
            fit_bands = tuple(spec.bands(root, month))
            use = fit_bands if bands is None else tuple(b for b in bands if b in fit_bands)
            reps = range(spec.n_resamples)
            if replicates is not None:
                reps = range(max(replicates.start, 0), min(replicates.stop, spec.n_resamples))
            for band in use:
                batches += plan_batches(out, month, fit_id, band, reps, batch_size)
    return batches


_TASK_IDS = itertools.count()


def _task_error(month, fit_id, band, batches, error, task="unit") -> dict:
    return {"month": month, "fit_id": fit_id, "band": int(band), "task": task,
            "batches": list(batches), "error": error}


def _run_pool(tasks, workers, logs, errors, marker_dir: Path) -> bool:
    """Run (kind, key, fn, args, kwargs, describe) tasks on a spawn pool; returns False if the
    pool broke. On a broken pool, the error goes to the tasks that had started and not finished
    (one of them lost its worker; if several, which one cannot be known), and every task that
    had not started is reported as not attempted."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    env = single_thread_env()
    broken = False
    with _env(env):  # inherited by spawned workers at exec, before any import
        ex = ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                 mp_context=mp.get_context("spawn"),
                                 initializer=_worker_init, initargs=(env, os.getpid()))
        try:
            futs = {}
            for fn, args, kw, desc in tasks:
                marker = marker_dir / f"task-{next(_TASK_IDS)}"
                futs[ex.submit(fn, *args, **kw, marker=marker)] = (marker, desc)
            for f in as_completed(futs):
                marker, desc = futs[f]
                try:
                    logs.append(f.result())
                except BrokenProcessPool:
                    broken = True
                    started = marker.with_name(marker.name + ".started")
                    done = marker.with_name(marker.name + ".done")
                    if started.exists() and not done.exists():
                        in_flight = sum(
                            1 for m, _ in futs.values()
                            if m.with_name(m.name + ".started").exists()
                            and not m.with_name(m.name + ".done").exists())
                        msg = (f"was running in worker {started.read_text()} when a pool worker "
                               f"died (one of {in_flight} in-flight tasks lost its worker; "
                               f"BrokenProcessPool); batches already written are kept")
                    else:
                        msg = "not attempted: the process pool broke before this task started"
                    errors.append({**desc, "error": msg})
                except Exception as exc:  # noqa: BLE001 - report, keep other tasks
                    errors.append({**desc, "error": f"{type(exc).__name__}: {exc}"})
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
    return not broken


def run(root, months, fit_ids, *, bands=None, batch_size=DEFAULT_BATCH_SIZE, workers=4,
        max_minutes=None, out=None, backend_name: str = DEFAULT_BACKEND,
        replicates: range | None = None, allow_dirty: bool = False) -> dict:
    """Run every missing batch. ``workers=0`` runs in this process (tests, debugging).

    ``max_minutes``: no batch starts after the budget; running batches finish, so the run can
    overrun by up to one batch per worker. With ``out`` under ``<root>/data/`` a dirty or
    unknown working tree is refused unless ``allow_dirty``.
    Returns a summary with per-unit logs (timings, statuses, failure counts; no estimates).
    """
    root = Path(root)
    out = Path(out) if out is not None else root / "data" / "replicates"
    if _under(out, root / "data") and not allow_dirty:
        commit = code_commit()
        if commit["dirty"] is not False:
            raise RuntimeError(f"working tree is dirty or unknown ({commit}); commit the code "
                               "first or pass --allow-dirty (scratch runs only)")
    t0 = time.time()
    deadline = None if max_minutes is None else t0 + 60.0 * float(max_minutes)
    backend = load_backend(backend_name)
    with run_lock(out):
        n_tmp = clean_temporaries(out)
        for month in months:
            for fit_id in fit_ids:
                spec = backend.get_spec(fit_id)
                if month in spec.months():
                    ensure_seeds(backend, out, month, fit_id, spec.resample_unit)
        batches = plan(backend, root, out, months, fit_ids, bands, batch_size, replicates)
        units = make_units(batches, max(workers, 1))
        logs, errors = [], []
        kw = dict(backend_name=backend_name, root=root, out=out, deadline=deadline)

        def unit_desc(u):
            return _task_error(u.month, u.fit_id, u.band, [b.name for b in u.batches], None)

        if workers <= 0:
            for u in units:
                logs.append(run_unit(u, **kw))
        elif units:
            with tempfile.TemporaryDirectory(prefix="bootstrap-markers-") as md:
                marker_dir = Path(md)
                # bands shared by several units: fit the point estimate once, first
                keys = [(u.month, u.fit_id, u.band) for u in units]
                shared = sorted({k for k in keys if keys.count(k) > 1
                                 and not (fit_dir(out, k[0], k[1]) / point_name(k[2])).exists()})
                ok = True
                if shared:
                    tasks = [(run_point, k, kw, _task_error(*k, [], None, task="point"))
                             for k in shared]
                    ok = _run_pool(tasks, workers, logs, errors, marker_dir)
                failed_points = {(e["month"], e["fit_id"], e["band"]) for e in errors}
                todo = []
                for u in units:
                    k = (u.month, u.fit_id, u.band)
                    if not ok:
                        errors.append({**unit_desc(u), "error": "not attempted: the process "
                                       "pool broke during the point-estimate tasks"})
                    elif k in failed_points:
                        errors.append({**unit_desc(u), "error": "not attempted: the band's "
                                       "point-estimate task failed"})
                    else:
                        todo.append((run_unit, (u,), kw, unit_desc(u)))
                if todo:
                    _run_pool(todo, workers, logs, errors, marker_dir)
    status = [e for lg in logs for e in lg["batches"]]
    return {
        "out": str(out),
        "seconds": time.time() - t0,
        "temporaries_removed": n_tmp,
        "planned": len(batches),
        "written": sum(e["status"] == "written" for e in status),
        "skipped": sum(e["status"] == "skipped" for e in status),
        "deferred": sum(e["status"] == "deferred" for e in status),
        "units": logs,
        "errors": errors,
    }


# --------------------------------------------------------------------------- read back


@dataclass
class Replicates:
    """All batches of one (month, fit, band), read back.

    ``params``: (R, k) float64 (from the stored float32), rows in replicate order;
    ``status``: dict of status columns (numpy arrays, aligned with ``params``);
    ``missing``: replicates of 0..n-1 not found; ``duplicates``: replicates found more than once
    (their rows are kept, so ``params`` then has more rows than replicates); ``extra``:
    replicates found at or beyond ``n_expected``.
    """

    month: str
    fit_id: str
    band: int
    names: tuple[str, ...]
    replicate: np.ndarray
    params: np.ndarray
    status: dict
    files: list[str]
    n_expected: int | None
    missing: list[int]
    duplicates: list[int]
    extra: list[int] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.missing and not self.duplicates and not self.extra

    @property
    def converged(self) -> np.ndarray:
        return self.status["converged"]

    def gaps(self) -> list[tuple[int, int]]:
        """Missing replicates as inclusive (start, end) ranges."""
        out = []
        for r in self.missing:
            if out and out[-1][1] == r - 1:
                out[-1] = (out[-1][0], r)
            else:
                out.append((r, r))
        return out


def read_replicates(out, month: str, fit_id: str, band: int, n_expected: int | None = None,
                    strict: bool = False) -> Replicates:
    """Read every batch file of a band into a replicates matrix with status columns.

    Checks that each replicate 0..n_expected-1 (default: 0..max found) appears exactly once and
    that every file's rows match its name. ``strict`` raises ``ValueError`` on gaps or repeats.
    """
    files = existing_batches(out, month, fit_id, band)
    names = None
    tables = []
    for s, e, p in files:
        t = pq.read_table(p)
        cols = tuple(c for c in t.column_names if c not in STATUS_COLUMNS)
        if names is None:
            names = cols
        elif cols != names:
            raise ValueError(f"{p}: coefficient columns differ from the other batches")
        rep = t.column("replicate").to_numpy()
        if rep.tolist() != list(range(s, e + 1)):
            raise ValueError(f"{p}: replicates do not match the file name")
        tables.append(t)
    if not tables:
        status = {c: np.array([]) for c in STATUS_COLUMNS}
        rep = np.array([], dtype=np.int32)
        P = np.empty((0, 0))
        names = ()
    else:
        t = pa.concat_tables(tables)
        order = np.argsort(t.column("replicate").to_numpy(), kind="stable")
        t = t.take(pa.array(order))
        rep = t.column("replicate").to_numpy()
        P = np.column_stack([t.column(n).to_numpy().astype(np.float64) for n in names]) \
            if names else np.empty((len(rep), 0))
        status = {}
        for c in STATUS_COLUMNS:
            col = t.column(c)
            status[c] = (np.array(col.to_pylist(), dtype=object) if c == "error"
                         else col.to_numpy(zero_copy_only=False))
    n = n_expected if n_expected is not None else (int(rep.max()) + 1 if len(rep) else 0)
    counts = np.bincount(rep[(rep >= 0)].astype(np.int64), minlength=n) if len(rep) else \
        np.zeros(n, dtype=np.int64)
    missing = [int(r) for r in np.flatnonzero(counts[:n] == 0)]
    duplicates = [int(r) for r in np.flatnonzero(counts > 1)]
    extra = sorted({int(r) for r in rep if r >= n})
    out_r = Replicates(month=month, fit_id=fit_id, band=int(band), names=tuple(names),
                       replicate=rep, params=P, status=status, files=[str(p) for *_, p in files],
                       n_expected=n_expected, missing=missing, duplicates=duplicates,
                       extra=extra)
    if strict and (missing or duplicates or extra):
        raise ValueError(f"{month} {fit_id} band {band}: missing {out_r.gaps()}, "
                         f"repeated {duplicates}, beyond n {extra}")
    return out_r


def failure_counts(reps: Replicates, derived: dict) -> dict:
    """Spec 6.4 failure accounting per quantity.

    ``derived``: {quantity: array (R,)} computed from ``reps.params`` (e.g.
    ``model.derived_quantities`` with the sparse rule applied). A replicate fails for a quantity
    if it did not converge or the quantity is NaN. Returns, per quantity and for ``"overall"``
    (not converged), the counts and whether the interval is available (failed share <= 1%).
    """
    conv = np.asarray(reps.converged, dtype=bool)
    R = conv.size

    def rec(failed, nan=None):
        k = int(failed.sum())
        r = {"replicates": R, "failed": k, "not_converged": int((~conv).sum()),
             "share_failed": k / R if R else math.nan,
             "interval_available": bool(R and k / R <= FAIL_SHARE_MAX and reps.complete)}
        if nan is not None:
            r["nan"] = int(nan.sum())
        return r

    out = {"overall": rec(~conv)}
    for q, v in derived.items():
        v = np.asarray(v, dtype=np.float64)
        if v.shape != (R,):
            raise ValueError(f"{q}: expected shape ({R},), got {v.shape}")
        nan = np.isnan(v)
        out[q] = rec(~conv | nan, nan)
    return out


# --------------------------------------------------------------------------- status


def status(backend, root, out, months, fit_ids) -> list[dict]:
    rows = []
    for month in months:
        for fit_id in fit_ids:
            spec = backend.get_spec(fit_id)
            if month not in spec.months():
                continue
            for band in spec.bands(root, month):
                files = existing_batches(out, month, fit_id, band)
                found = sorted(r for s, e, _ in files for r in range(s, e + 1))
                have = set(found)
                miss = [r for r in range(spec.n_resamples) if r not in have]
                ranges = []
                for r in miss:
                    if ranges and ranges[-1][1] == r - 1:
                        ranges[-1][1] = r
                    else:
                        ranges.append([r, r])
                rows.append({
                    "month": month, "fit_id": fit_id, "band": int(band),
                    "n_resamples": spec.n_resamples, "batches": len(files),
                    "done": len(have), "repeated": len(found) - len(have),
                    "missing": [f"{a}-{b}" for a, b in ranges],
                    "point": (fit_dir(out, month, fit_id) / point_name(band)).exists(),
                    "bytes": sum(p.stat().st_size for *_, p in files),
                })
    return rows


# --------------------------------------------------------------------------- CLI


def _parse_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return sorted(set(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m piecevalue.bootstrap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--month", required=True, help="YYYY-MM, or a comma-separated list")
        p.add_argument("--fits", default=None, help="comma-separated fit ids (default: all)")
        p.add_argument("--root", default=".", type=Path)
        p.add_argument("--out", default=None, type=Path, help="default <root>/data/replicates")
        p.add_argument("--backend", default=DEFAULT_BACKEND, help=argparse.SUPPRESS)
        if name == "run":
            p.add_argument("--bands", default=None, help="e.g. 0-7 or 3,7 (default: the fit's)")
            p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--max-minutes", type=float, default=None,
                           help="start no batch after this; running batches finish, so the "
                                "run can overrun by up to one batch per worker")
            p.add_argument("--allow-dirty", action="store_true",
                           help="allow a dirty working tree with --out under <root>/data/")
            p.add_argument("--replicates", default=None,
                           help="restrict to replicates START-END (inclusive), e.g. for trials")
    a = ap.parse_args(argv)
    backend = load_backend(a.backend)
    months = [m.strip() for m in a.month.split(",") if m.strip()]
    fits = [f.strip() for f in a.fits.split(",")] if a.fits else list(backend.FIT_IDS)
    for f in fits:
        fit_index(backend, f)
    out = a.out if a.out is not None else a.root / "data" / "replicates"
    if a.cmd == "status":
        rows = status(backend, a.root, out, months, fits)
        for r in rows:
            print(f"{r['month']} {r['fit_id']:<11} band {r['band']}: {r['done']:>4}/"
                  f"{r['n_resamples']} in {r['batches']} batches, point "
                  f"{'yes' if r['point'] else 'no'}, {r['bytes']} bytes"
                  + (f", missing {','.join(r['missing'])}" if r["missing"] else "")
                  + (f", REPEATED {r['repeated']}" if r["repeated"] else ""))
        return 0
    reps = None
    if a.replicates:
        rr = _parse_range(a.replicates)
        reps = range(rr[0], rr[-1] + 1)
    summary = run(a.root, months, fits, bands=_parse_range(a.bands) if a.bands else None,
                  batch_size=a.batch_size, workers=a.workers, max_minutes=a.max_minutes,
                  out=out, backend_name=a.backend, replicates=reps,
                  allow_dirty=a.allow_dirty)
    print(json.dumps(_json_safe(summary), indent=1))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""Per-band fractional logit model (spec sections 5.4 and 6.1).

Building blocks used by the primary fits, the bootstrap, the sensitivities, the per-shard
diagnostic and the report:

- ``load_reference_mix(root)``: wR, wM, wL from the one fixed file
  ``manifests/2025-09-reference-mix.json`` (Changes after approval, item 8), with refusals.
- ``load_band(root, month, band, sample=...)``: positions of one band joined to their games.
- ``design_matrix(df, ...)``: the 31 named columns of spec 6.1 in a fixed order.
- ``fit_glm(X, y, freq_weights=None, ...)``: binomial GLM with logit link on y in {0, 0.5, 1}
  (quasi-likelihood), IRLS with tolerance 1e-8 and at most 100 iterations.
- ``derived_quantities(params, names, mix)``: reference slopes, piece values, imbalance values,
  departures and ratios of spec 6.1, for one coefficient vector or a matrix of replicates.
- ``sparse_patterns(...)``: the sparse-pattern rule of spec 6.1, on a fit's own data.
- ``describe_band(data)``: the descriptive per-band numbers of spec 6.1.
- ``fit_model(df, mix, ...)``: the above combined for one fit.

Naming: the design column ``BP`` is the bishop-pair feature of spec 5.4. The reference pawn
slope (spec's "BP" in the piece values, H1a) is the derived quantity ``B_P``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import MissingDataError, PerfectSeparationWarning

from piecevalue.counts import ReferenceMixError, _connect
from piecevalue.extract import GAME_INDEX_STRIDE, N_BANDS, QUOTA, ROWS_COMMITTED

MAIN_MONTH = "2025-09"
MONTHS = ("2025-09", "2024-09")
REFERENCE_MIX_PATH = Path("manifests") / "2025-09-reference-mix.json"

# GLM convergence settings (spec 6.4); recorded in the report.
GLM_SETTINGS = {
    "library": "statsmodels",
    "family": "Binomial",
    "link": "logit",
    "method": "IRLS",
    "wls_method": "lstsq",
    "tol": 1e-8,
    "tol_criterion": "absolute change in deviance between iterations (statsmodels default)",
    "maxiter": 100,
    "scale_iterations": "binomial default (fixed at 1); does not affect coefficients",
    "scale_covariance": "Pearson chi2 / df_resid after convergence (quasi-likelihood)",
    "zero_weight_rows": "removed before fitting",
    "all_zero_columns": "removed; coefficient and standard error NaN",
    "rank_deficient": "not fitted; counted as not converged",
}

PIECES = ("P", "N", "B", "R", "Q")
D_COLS = tuple(f"d{k}" for k in PIECES)  # dP, dN, dB, dR, dQ
IMBALANCE_COLS = ("BP", "EXCH", "MvR", "QvRR")
# Pattern name -> design column; also the suffix of the derived imbalance quantities.
PATTERNS = {
    "bishop_pair": "BP",
    "exchange": "EXCH",
    "minors_vs_rook": "MvR",
    "queen_vs_rooks": "QvRR",
}
SPARSE_MIN_GAMES = 300
CLOCK_STEP = 0.025  # Clock is stored rounded to this step (spec 5.5)


def design_columns(class_terms: bool = True, clock: bool = True) -> tuple[str, ...]:
    """Column names of the spec 6.1 design, in its fixed order.

    Full design (31 columns): const, dP..dQ, dP_R..dQ_R (Class x d), dP_M..dQ_M (Mid x d),
    dP_L..dQ_L (Light x d), BP, EXCH, MvR, QvRR, dRating, STM, Mid, Light, Class, Clock.
    ``class_terms=False`` drops the five Class x d columns and Class (blitz-only or rapid-only
    fits); ``clock=False`` drops Clock (S4).
    """
    cols = ["const", *D_COLS]
    if class_terms:
        cols += [f"{d}_R" for d in D_COLS]
    cols += [f"{d}_M" for d in D_COLS]
    cols += [f"{d}_L" for d in D_COLS]
    cols += [*IMBALANCE_COLS, "dRating", "STM", "Mid", "Light"]
    if class_terms:
        cols.append("Class")
    if clock:
        cols.append("Clock")
    return tuple(cols)


PRIMARY_COLUMNS = design_columns()
assert len(PRIMARY_COLUMNS) == 31

DERIVED_NAMES = (
    "B_P", "B_N", "B_B", "B_R", "B_Q",
    "v_N", "v_B", "v_R", "v_Q",
    "imb_bishop_pair", "imb_exchange", "imb_minors_vs_rook", "imb_queen_vs_rooks",
    "dep_bishop_pair", "dep_exchange", "dep_minors_vs_rook", "dep_queen_vs_rooks",
    "ratio_B_N", "ratio_R_N", "ratio_Q_N",
)
# Derived quantities that depend on each pattern's coefficient (masked when it is sparse).
PATTERN_QUANTITIES = {p: (f"imb_{p}", f"dep_{p}") for p in PATTERNS}


# --------------------------------------------------------------------------- reference mix


class ReferenceMixFileError(ReferenceMixError):
    """The reference-mix file is missing or fails a check of Changes item 8."""


def load_reference_mix(root) -> dict:
    """wR, wM, wL from ``manifests/2025-09-reference-mix.json`` under ``root``.

    The same file serves both months. Refuses (``ReferenceMixFileError``) if the file is
    missing or unreadable, its ``month`` is not 2025-09, its ``role`` is not ``main``, it was
    written with ``allow_dirty`` or from a tree whose ``code_commit.dirty`` is not false, it was
    written with ``allow_incomplete``, ``quota`` is not ``extract.QUOTA`` or a band in
    ``games_per_band`` is not at it (integer counts required), a weight is not a finite share
    with wM + wL <= 1, or wR, wM, wL differ by more than 1e-12 from n_rapid, n_mid, n_light
    over n_positions (integer counts required).

    Returns ``{"wR", "wM", "wL", "sha256", "path"}`` (path relative to root).
    """
    path = Path(root) / REFERENCE_MIX_PATH
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ReferenceMixFileError(f"reference-mix file missing: {REFERENCE_MIX_PATH}") from None
    except OSError as exc:
        raise ReferenceMixFileError(f"cannot read {REFERENCE_MIX_PATH}: {exc}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReferenceMixFileError(f"{REFERENCE_MIX_PATH} is not valid JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise ReferenceMixFileError(f"{REFERENCE_MIX_PATH} is not a JSON object")
    if doc.get("month") != MAIN_MONTH:
        raise ReferenceMixFileError(f"month is {doc.get('month')!r}, not {MAIN_MONTH!r}")
    if doc.get("role") != "main":
        raise ReferenceMixFileError(f"role is {doc.get('role')!r}, not 'main'")
    if doc.get("allow_dirty") is not False:
        raise ReferenceMixFileError(f"allow_dirty is {doc.get('allow_dirty')!r}, not false")
    commit = doc.get("code_commit")
    if not isinstance(commit, dict) or commit.get("dirty") is not False:
        raise ReferenceMixFileError(f"written from a dirty or unknown tree: code_commit={commit!r}")
    if doc.get("allow_incomplete") is not False:
        raise ReferenceMixFileError(
            f"allow_incomplete is {doc.get('allow_incomplete')!r}, not false"
        )
    quota, per_band = doc.get("quota"), doc.get("games_per_band")
    if not _is_int(quota) or quota != QUOTA:
        raise ReferenceMixFileError(f"quota is {quota!r}, not {QUOTA}")
    if not isinstance(per_band, dict) or sorted(per_band) != [str(b) for b in range(N_BANDS)]:
        raise ReferenceMixFileError("games_per_band does not list bands 0..7")
    if not all(_is_int(n) for n in per_band.values()):
        raise ReferenceMixFileError("games_per_band has non-integer counts")
    short = {b: n for b, n in per_band.items() if n != quota}
    if short:
        raise ReferenceMixFileError(f"incomplete month: bands not at quota {quota}: {short}")
    w = {}
    for key in ("wR", "wM", "wL"):
        v = doc.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or not 0.0 <= v <= 1.0:
            raise ReferenceMixFileError(f"{key} is {v!r}, not a share in [0, 1]")
        w[key] = float(v)
    if w["wM"] + w["wL"] > 1.0:
        raise ReferenceMixFileError("wM + wL exceeds 1")
    counts = {key: doc.get(key) for key in ("n_positions", "n_rapid", "n_mid", "n_light")}
    if not all(_is_int(v) and v >= 0 for v in counts.values()) or counts["n_positions"] == 0:
        raise ReferenceMixFileError(f"position counts are not non-negative integers: {counts}")
    for key, num in (("wR", "n_rapid"), ("wM", "n_mid"), ("wL", "n_light")):
        if abs(w[key] - counts[num] / counts["n_positions"]) > 1e-12:
            raise ReferenceMixFileError(f"{key} differs from {num} / n_positions")
    return {**w, "sha256": hashlib.sha256(raw).hexdigest(), "path": REFERENCE_MIX_PATH.as_posix()}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# --------------------------------------------------------------------------- loading


@dataclass
class BandData:
    """One band's rows for a fit.

    ``positions``: one row per position, joined to its game (columns below), sorted by game
    then ply, with null-clock rows removed if ``drop_null_clock`` was set.
    ``games``: every selected game of the band in the files read (including games that gave no
    position), sorted by game.
    ``n_null_clock``: positions found with a null Clock. ``n_excluded_null_clock``: how many of
    them were removed (equal to ``n_null_clock`` when dropped, else 0).
    """

    month: str
    band: int
    sample: str
    shards: tuple[int, ...]
    positions: pd.DataFrame
    games: pd.DataFrame
    n_null_clock: int
    n_excluded_null_clock: int


POSITION_COLUMNS = (
    "game", "shard", "ply", "plies_to_end", *D_COLS, "BP", "phase", "stm", "clock",
    "promoted", "anchor", "band", "cls", "rating_diff", "result", "n_plies",
    "white_player", "black_player",
)
GAME_COLUMNS = (
    "game", "shard", "band", "cls", "rating_diff", "result", "n_plies",
    "white_player", "black_player",
)
_PLAYER_COLS = ("white_player", "black_player")


def _rows_dir(root: Path, month: str) -> Path:
    return root / "data" if ROWS_COMMITTED.get(month, False) else root / "data" / "local"


def shard_files(root, month: str, sample: str = "main") -> dict[int, tuple[Path, Path]]:
    """{shard: (games file, positions file)} for a month's main or S5 sample.

    Main: ``shard-NNNNN.parquet``; S5: ``s5-shard-NNNNN.parquet``. Raises if a shard has one
    file without the other.
    """
    if sample not in ("main", "s5"):
        raise ValueError(f"sample must be 'main' or 's5', not {sample!r}")
    base = _rows_dir(Path(root), month)
    prefix = "shard-" if sample == "main" else "s5-shard-"
    out: dict[str, dict[int, Path]] = {}
    for kind in ("games", "positions"):
        out[kind] = {}
        for p in (base / kind / month).glob(f"{prefix}*.parquet"):
            stem = p.name[len(prefix):-len(".parquet")]
            if stem.isdigit() and len(stem) == 5:
                out[kind][int(stem)] = p
    if set(out["games"]) != set(out["positions"]):
        raise ValueError(
            f"{month} {sample}: games and positions shards differ: "
            f"{sorted(set(out['games']) ^ set(out['positions']))}"
        )
    return {s: (out["games"][s], out["positions"][s]) for s in sorted(out["games"])}


def _to_pandas(tbl: pa.Table) -> pd.DataFrame:
    df = tbl.to_pandas()
    for c in _PLAYER_COLS:  # int64 hashes: keep exact, null outside the 2200+ band
        df[c] = tbl.column(c).to_pandas(types_mapper={pa.int64(): pd.Int64Dtype()}.get)
    return df


def load_band(root, month: str, band: int, sample: str = "main", shards=None,
              drop_null_clock: bool = True) -> BandData:
    """Positions of one band joined to their games, for ``sample`` "main" (default) or "s5".

    The S5 time-forfeit files are never mixed into the main sample; load them with
    ``sample="s5"`` and combine explicitly. ``shards`` restricts to those shard numbers.
    Positions with a null Clock are counted (``n_null_clock``) and, with ``drop_null_clock``
    (the default, needed for any design with Clock), removed and counted as excluded.
    Raises ``ValueError`` if a position has no game, a game id or a (game, ply) pair repeats,
    or no file matches.
    """
    root = Path(root)
    band = int(band)
    if not 0 <= band < N_BANDS:
        raise ValueError(f"band must be 0..{N_BANDS - 1}")
    files = shard_files(root, month, sample)
    if shards is not None:
        want = sorted({int(s) for s in shards})
        missing = [s for s in want if s not in files]
        if missing:
            raise ValueError(f"{month} {sample}: no files for shards {missing}")
        files = {s: files[s] for s in want}
    if not files:
        raise ValueError(f"{month} {sample}: no shard files")
    g_files = [str(g) for g, _ in files.values()]
    p_files = [str(p) for _, p in files.values()]
    stride = int(GAME_INDEX_STRIDE)
    with _connect() as con:
        dup = con.sql(
            "SELECT count(*) FROM (SELECT game FROM read_parquet(?) GROUP BY game "
            "HAVING count(*) > 1)", params=[g_files]).fetchall()[0][0]
        if dup:
            raise ValueError(f"{dup} game ids occur more than once in the games files")
        orphan = con.sql(
            "SELECT count(*) FROM read_parquet(?) p ANTI JOIN read_parquet(?) g "
            "ON p.game = g.game", params=[p_files, g_files]).fetchall()[0][0]
        if orphan:
            raise ValueError(f"{orphan} positions have no game in the games files")
        dup_pos = con.sql(
            "SELECT count(*) FROM (SELECT game, ply FROM read_parquet(?) GROUP BY game, ply "
            "HAVING count(*) > 1)", params=[p_files]).fetchall()[0][0]
        if dup_pos:
            raise ValueError(f"{dup_pos} (game, ply) pairs occur more than once in the positions")
        games = con.sql(
            f"SELECT game, (game // {stride})::INTEGER AS shard, band, cls, rating_diff, result, "
            "n_plies, white_player, black_player FROM read_parquet(?) WHERE band = ? "
            "ORDER BY game", params=[g_files, band]).to_arrow_table()
        pos = con.sql(
            f"SELECT p.game, (p.game // {stride})::INTEGER AS shard, p.ply, p.plies_to_end, "
            "p.dP, p.dN, p.dB, p.dR, p.dQ, p.BP, p.phase, p.stm, p.clock, p.promoted, p.anchor, "
            "g.band, g.cls, g.rating_diff, g.result, g.n_plies, g.white_player, g.black_player "
            "FROM read_parquet(?) p JOIN read_parquet(?) g ON p.game = g.game "
            "WHERE g.band = ? ORDER BY p.game, p.ply",
            params=[p_files, g_files, band]).to_arrow_table()
    pos_df = _to_pandas(pos)
    null = pos_df["clock"].isna().to_numpy()
    n_null = int(null.sum())
    excluded = 0
    if drop_null_clock and n_null:
        pos_df = pos_df.loc[~null].reset_index(drop=True)
        excluded = n_null
    return BandData(month=month, band=band, sample=sample, shards=tuple(files),
                    positions=pos_df, games=_to_pandas(games), n_null_clock=n_null,
                    n_excluded_null_clock=excluded)


# --------------------------------------------------------------------------- design


def imbalance_indicators(dN, dB, dR, dQ) -> dict[str, np.ndarray]:
    """EXCH, MvR and QvRR of spec 5.4 (int8 in {-1, 0, 1}) from piece differences.

    EXCH: +1 if dQ = 0, dR = +1, dN + dB = -1 (mirror -1). MvR: +1 if dQ = 0, dR = -1,
    dN + dB = +2 (mirror -1). QvRR: +1 if dQ = +1, dR = -2, dN + dB = 0 (mirror -1).
    Pawns are free. The three are mutually exclusive by construction.
    """
    dN, dB, dR, dQ = (np.asarray(a, dtype=np.int64) for a in (dN, dB, dR, dQ))
    nb = dN + dB

    def ind(pos, neg):
        return (pos.astype(np.int8) - neg.astype(np.int8)).astype(np.int8)

    return {
        "EXCH": ind((dQ == 0) & (dR == 1) & (nb == -1), (dQ == 0) & (dR == -1) & (nb == 1)),
        "MvR": ind((dQ == 0) & (dR == -1) & (nb == 2), (dQ == 0) & (dR == 1) & (nb == -2)),
        "QvRR": ind((dQ == 1) & (dR == -2) & (nb == 0), (dQ == -1) & (dR == 2) & (nb == 0)),
    }


def design_matrix(df, class_terms: bool = True, clock: bool = True
                  ) -> tuple[np.ndarray, tuple[str, ...]]:
    """Design matrix of spec 6.1 as a C-ordered float64 array and its column names.

    ``df`` is a DataFrame (or mapping of arrays) with dP, dN, dB, dR, dQ, BP, phase, stm,
    rating_diff, and cls when ``class_terms``, clock when ``clock``. dRating is
    rating_diff / 100; Mid = (phase == 1), Light = (phase == 2); Class = cls; Clock is rounded
    to the 0.025 grid in float64 (spec 5.5 stores it rounded, as float32). A null Clock with
    ``clock=True`` raises ``ValueError`` (drop those rows explicitly first, see ``load_band``).
    """
    names = design_columns(class_terms, clock)
    col = {k: np.asarray(df[k]) for k in (*D_COLS, "BP", "phase", "stm", "rating_diff")}
    n = len(col["dP"])
    d = {k: col[k].astype(np.float64) for k in D_COLS}
    phase = col["phase"]
    if not np.isin(phase, (0, 1, 2)).all():
        raise ValueError("phase outside 0, 1, 2")
    if not np.isin(col["stm"], (0, 1)).all():
        raise ValueError("stm outside 0, 1")
    if not np.isin(col["BP"], (-1, 0, 1)).all():
        raise ValueError("BP outside -1, 0, 1")
    mid = (phase == 1).astype(np.float64)
    light = (phase == 2).astype(np.float64)
    vals = {"const": np.ones(n)}
    vals.update(d)
    if class_terms:
        cls = np.asarray(df["cls"]).astype(np.float64)
        if not np.isin(cls, (0.0, 1.0)).all():
            raise ValueError("cls outside 0, 1")
        vals["Class"] = cls
        for k in D_COLS:
            vals[f"{k}_R"] = cls * d[k]
    for k in D_COLS:
        vals[f"{k}_M"] = mid * d[k]
        vals[f"{k}_L"] = light * d[k]
    vals["BP"] = col["BP"].astype(np.float64)
    vals.update({k: v.astype(np.float64)
                 for k, v in imbalance_indicators(col["dN"], col["dB"], col["dR"], col["dQ"]).items()})
    vals["dRating"] = col["rating_diff"].astype(np.float64) / 100.0
    vals["STM"] = col["stm"].astype(np.float64)
    vals["Mid"] = mid
    vals["Light"] = light
    if clock:
        c = np.asarray(df["clock"], dtype=np.float64)
        if np.isnan(c).any():
            raise ValueError(f"{int(np.isnan(c).sum())} rows with a null Clock in a design with Clock")
        # stored as float32 on the 0.025 grid; put back on the grid in float64
        vals["Clock"] = np.round(c / CLOCK_STEP) * CLOCK_STEP
    X = np.empty((n, len(names)), dtype=np.float64)
    for j, name in enumerate(names):
        X[:, j] = vals[name]
    return X, names


def response(df) -> np.ndarray:
    """White's score y in {0, 0.5, 1} as float64."""
    y = np.asarray(df["result"], dtype=np.float64)
    if not np.isin(y, (0.0, 0.5, 1.0)).all():
        raise ValueError("result outside {0, 0.5, 1}")
    return y


# --------------------------------------------------------------------------- fitting


def single_thread_env() -> dict[str, str]:
    """Environment variables that limit BLAS/OpenMP to one thread.

    For bootstrap worker processes: several processes each running a multi-threaded BLAS
    oversubscribe the cores. The variables must be in the worker's environment before numpy is
    imported there, e.g. ``subprocess.run(..., env={**os.environ, **single_thread_env()})``, or
    set in ``os.environ`` by the parent before it starts "spawn" workers.
    """
    return {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}


@dataclass
class GLMFit:
    """Result of ``fit_glm``.

    ``params``: coefficients in the design's column order; NaN for ``zero_columns`` and for
    every coefficient when the fit failed. ``converged``/``iterations``: from statsmodels IRLS
    (``converged`` is False for any failure). ``cov``: covariance matrix when requested
    ("model": quasi-likelihood, Pearson dispersion; "cluster": cluster-robust by group), else
    None; rows and columns of ``zero_columns`` are NaN. ``scale``: Pearson dispersion
    (chi2 / df_resid) when a covariance was requested, else NaN. ``n_rows``: rows used
    (positive weight). ``zero_columns``: indices of columns that were all zero on the rows used
    and were left out of the fit. ``separation``: statsmodels warned of perfect separation.
    ``warnings``: distinct messages of warnings raised during the fit (the expected non-integer
    response warning excepted), in order of first occurrence. ``error``: why the fit failed
    ("rank deficient", "non-finite input", "no rows", or an exception's text).
    """

    params: np.ndarray
    converged: bool
    iterations: int
    n_rows: int
    cov: np.ndarray | None = None
    cov_type: str = "none"
    scale: float = float("nan")
    zero_columns: tuple[int, ...] = ()
    separation: bool = False
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def bse(self) -> np.ndarray | None:
        return None if self.cov is None else np.sqrt(np.diag(self.cov))


def _expected_warning(w: warnings.WarningMessage) -> bool:
    # statsmodels may warn that a binomial response is non-integer; y = 0.5 is intended.
    msg = str(w.message).lower()
    return "non-integer" in msg or "noninteger" in msg


def _messages(caught) -> tuple[tuple[str, ...], bool]:
    msgs = tuple(dict.fromkeys(str(c.message) for c in caught if not _expected_warning(c)))
    sep = any(issubclass(c.category, PerfectSeparationWarning)
              or "separation" in str(c.message).lower() for c in caught)
    return msgs, sep


def _expand(values: np.ndarray, kept: np.ndarray, k: int) -> np.ndarray:
    out = np.full(k, np.nan)
    out[kept] = values
    return out


def fit_glm(X, y, freq_weights=None, *, cov: str = "none", groups=None,
            start_params=None) -> GLMFit:
    """Fractional logit: statsmodels GLM, Binomial family, logit link, IRLS (``GLM_SETTINGS``).

    ``X`` (n, k) and ``y`` (n,) are numpy arrays (no pandas in this path). ``freq_weights``
    (n,), if given, are frequency weights; rows with weight 0 are removed before fitting, which
    leaves the estimates unchanged and saves time in the bootstrap. ``start_params`` (k,) may be
    given (e.g. the full-data fit) to save iterations; entries of dropped columns are ignored.

    Iterations use the binomial's fixed scale 1 (scale does not change the coefficients). When a
    covariance is requested it uses the Pearson dispersion chi2 / df_resid estimated after
    convergence (quasi-likelihood). ``cov``: "none" (fastest, for bootstrap replicates),
    "model" or "cluster" (cluster-robust by ``groups``, e.g. game index, with statsmodels'
    default small-sample correction; the sandwich does not depend on the scale). statsmodels
    does not support cluster-robust covariance with frequency weights: it warns "cov_type not
    fully supported with freq_weights" and returns values that are not valid. So
    ``cov="cluster"`` requires ``freq_weights is None``; the per-shard diagnostic only needs the
    unweighted case.

    Singular designs: columns that are all zero on the rows used are dropped and get NaN params
    and standard errors (listed in ``zero_columns``); the fit of the remaining columns is still
    reported as converged. If the remaining columns are rank deficient (duplicate or linearly
    dependent columns, fewer rows than columns), the fit is not run: NaN params,
    ``converged=False``, ``error="rank deficient"``. Non-finite X, y or weights, no rows, or an
    exception inside statsmodels likewise give a failed fit, so callers can count failures.
    Invalid arguments (shapes, negative weights, cov options) raise ``ValueError``.

    statsmodels' model and results objects hold reference cycles; they are released and
    ``gc.collect()`` is run before returning, so repeated fits keep memory flat.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError("X must be (n, k) and y (n,)")
    if cov not in ("none", "model", "cluster"):
        raise ValueError("cov must be 'none', 'model' or 'cluster'")
    k = X.shape[1]

    def failed(error, n_rows, zero=(), caught=()):
        msgs, sep = _messages(caught)
        return GLMFit(params=np.full(k, np.nan), converged=False, iterations=0, n_rows=n_rows,
                      cov=None if cov == "none" else np.full((k, k), np.nan), cov_type=cov,
                      zero_columns=tuple(zero), separation=sep, warnings=msgs, error=error)

    w = None
    if freq_weights is not None:
        w = np.asarray(freq_weights, dtype=np.float64)
        if w.shape != y.shape:
            raise ValueError("freq_weights must have length n")
        if not np.isfinite(w).all():
            return failed("non-finite input", len(y))
        if (w < 0).any():
            raise ValueError("freq_weights must be non-negative")
    if cov == "cluster":
        if w is not None:
            raise ValueError("cluster-robust covariance is only supported without freq_weights")
        if groups is None:
            raise ValueError("cov='cluster' needs groups")
        groups = np.asarray(groups)
        if groups.shape != y.shape:
            raise ValueError("groups must have length n")
    if w is not None:
        keep = w > 0
        if not keep.all():
            X, y, w = X[keep], y[keep], w[keep]
            if groups is not None:
                groups = groups[keep]
    n = len(y)
    if n == 0:
        return failed("no rows", 0)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        return failed("non-finite input", n)
    nonzero = np.flatnonzero((X != 0).any(axis=0))
    zero = tuple(int(j) for j in np.setdiff1d(np.arange(k), nonzero))
    if zero:
        X = np.ascontiguousarray(X[:, nonzero])
        if start_params is not None:
            start_params = np.asarray(start_params, dtype=np.float64)[nonzero]
    if X.shape[1] == 0 or n < X.shape[1]:
        return failed("rank deficient", n, zero)

    fit_kw = dict(method=GLM_SETTINGS["method"], tol=GLM_SETTINGS["tol"],
                  maxiter=GLM_SETTINGS["maxiter"], wls_method=GLM_SETTINGS["wls_method"],
                  start_params=start_params)
    if cov == "cluster":
        fit_kw.update(cov_type="cluster", cov_kwds={"groups": groups})
    model = res = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w)
                # GLM computes the rank of X when it is built
                if int(round(model.df_model)) + 1 < X.shape[1]:
                    return failed("rank deficient", n, zero, caught)
                res = model.fit(**fit_kw)
                params = np.asarray(res.params, dtype=np.float64)
                converged = bool(res.converged)
                iterations = int(res.fit_history["iteration"])
                cov_m, scale = None, float("nan")
                if cov != "none":
                    scale = float(res.pearson_chi2 / res.df_resid)
                    cov_m = np.asarray(res.cov_params(), dtype=np.float64)
                    if cov == "model":  # fitted with scale 1: rescale to Pearson dispersion
                        cov_m = cov_m * scale
            except (np.linalg.LinAlgError, ValueError, FloatingPointError,
                    MissingDataError) as exc:
                return failed(f"{type(exc).__name__}: {exc}", n, zero, caught)
        msgs, sep = _messages(caught)
    finally:
        del model, res
        gc.collect()
    kept = nonzero
    if cov_m is not None and zero:
        full = np.full((k, k), np.nan)
        full[np.ix_(kept, kept)] = cov_m
        cov_m = full
    return GLMFit(params=_expand(params, kept, k) if zero else params, converged=converged,
                  iterations=iterations, n_rows=n, cov=cov_m, cov_type=cov, scale=scale,
                  zero_columns=zero, separation=sep, warnings=msgs)


# --------------------------------------------------------------------------- derived


def reference_slopes(params, names, mix) -> dict[str, np.ndarray]:
    """Bk = beta_k + wR beta_k^R + wM beta_k^M + wL beta_k^L for k in P, N, B, R, Q.

    Terms absent from the design contribute nothing. For a design without class terms (a
    blitz-only or rapid-only fit) this is B_k = beta_k + wM beta_k^M + wL beta_k^L: the slope
    "at Class = c, reference phase mix", where c is the fit's class, with the same fixed wM and
    wL. ``params`` may be (k,) or (replicates, k). A NaN coefficient (e.g. a column that was all
    zero in the fit) makes every slope that uses it NaN.
    """
    b = np.asarray(params, dtype=np.float64)
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for p in PIECES:
        d = f"d{p}"
        s = b[..., idx[d]].copy()
        for suffix, wkey in (("_R", "wR"), ("_M", "wM"), ("_L", "wL")):
            if d + suffix in idx:
                s = s + mix[wkey] * b[..., idx[d + suffix]]
        out[f"B_{p}"] = s
    return out


def derived_quantities(params, names, mix) -> dict[str, np.ndarray | float]:
    """Derived quantities of spec 6.1, keyed in the order of ``DERIVED_NAMES``.

    ``params``: one coefficient vector (k,) -> floats, or replicates (R, k) -> arrays (R,).
    ``names``: the design's column names. ``mix``: dict with wR, wM, wL. For designs without
    class terms all values are "at Class = c, reference phase mix" (see ``reference_slopes``).
    NaN coefficients propagate: any quantity that depends on one is NaN, never a 0 stand-in.

    - B_P, B_N, B_B, B_R, B_Q: reference slopes (B_P is H1a);
    - v_k = B_k / B_P for N, B, R, Q (H1b);
    - imb_*: total imbalance values in pawns (H2): bishop pair gBP / B_P; exchange
      (B_R - (B_N + B_B)/2 + gEX) / B_P; minors vs rook (B_N + B_B - B_R + gMR) / B_P;
      queen vs rooks (B_Q - 2 B_R + gQR) / B_P;
    - dep_*: departures from additivity g / B_P (dep_bishop_pair equals imb_bishop_pair);
    - ratio_B_N, ratio_R_N, ratio_Q_N: B_B / B_N, B_R / B_N, B_Q / B_N.
    """
    b = np.asarray(params, dtype=np.float64)
    idx = {n: i for i, n in enumerate(names)}
    B = reference_slopes(b, names, mix)
    g = {p: b[..., idx[c]] for p, c in PATTERNS.items()}
    bp = B["B_P"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dict(B)
        for p in ("N", "B", "R", "Q"):
            out[f"v_{p}"] = B[f"B_{p}"] / bp
        out["imb_bishop_pair"] = g["bishop_pair"] / bp
        out["imb_exchange"] = (B["B_R"] - (B["B_N"] + B["B_B"]) / 2 + g["exchange"]) / bp
        out["imb_minors_vs_rook"] = (B["B_N"] + B["B_B"] - B["B_R"] + g["minors_vs_rook"]) / bp
        out["imb_queen_vs_rooks"] = (B["B_Q"] - 2 * B["B_R"] + g["queen_vs_rooks"]) / bp
        for p in PATTERNS:
            out[f"dep_{p}"] = g[p] / bp
        for p in ("B", "R", "Q"):
            out[f"ratio_{p}_N"] = B[f"B_{p}"] / B["B_N"]
    out = {k: out[k] for k in DERIVED_NAMES}
    if b.ndim == 1:
        out = {k: float(v) for k, v in out.items()}
    return out


def mask_insufficient(derived: dict, sparse: dict) -> dict:
    """Copy of ``derived`` with imb_* and dep_* set to NaN for patterns marked insufficient."""
    out = dict(derived)
    for p, check in sparse.items():
        if not check.sufficient:
            for q in PATTERN_QUANTITIES[p]:
                out[q] = np.full_like(out[q], np.nan) if isinstance(out[q], np.ndarray) else math.nan
    return out


# --------------------------------------------------------------------------- sparse patterns


@dataclass(frozen=True)
class PatternCheck:
    """Sparse-pattern rule for one imbalance on one fit's data (spec 6.1, Changes item 7).

    ``n_games``: distinct games with positive weight in which the indicator is non-zero at any
    position. ``n_games_weighted``: the same games counted with their frequency weights (for
    information). ``sufficient``: n_games >= 300 and those games include a White win (result 1)
    and a Black win (result 0).
    """

    n_games: int
    n_games_weighted: float
    white_win: bool
    black_win: bool
    sufficient: bool


def _check_game_constant(game: np.ndarray, w: np.ndarray) -> None:
    if game.size < 2:
        return
    step = np.diff(game)
    if (step >= 0).all():
        same = step == 0
        bad = bool((w[1:][same] != w[:-1][same]).any())
    else:
        _, first, inv = np.unique(game, return_index=True, return_inverse=True)
        bad = bool((w != w[first][inv]).any())
    if bad:
        raise ValueError("freq_weights differ between positions of the same game")


def sparse_patterns(game, result, indicators, freq_weights=None,
                    min_games: int = SPARSE_MIN_GAMES) -> dict[str, PatternCheck]:
    """Apply the sparse-pattern rule to each imbalance.

    ``game``, ``result`` (per position, the game's result) and ``freq_weights`` are arrays of
    length n; ``indicators`` maps pattern column (BP, EXCH, MvR, QvRR) to arrays of length n,
    or is a (X, names) pair from ``design_matrix``. Weights must be constant within a game
    (game-level frequency weights; ``ValueError`` otherwise); a game with weight 0 is absent.
    Under weights the game count is of distinct games present (weight > 0), not weighted
    copies. The within-game check is O(n) when ``game`` is sorted (as ``load_band`` returns it).
    Returns {pattern name: PatternCheck} in the order of ``PATTERNS``.
    """
    game = np.asarray(game)
    result = np.asarray(result, dtype=np.float64)
    if isinstance(indicators, tuple):
        X, names = indicators
        idx = {n: i for i, n in enumerate(names)}
        indicators = {c: X[:, idx[c]] for c in PATTERNS.values()}
    present = None
    w = None
    if freq_weights is not None:
        w = np.asarray(freq_weights, dtype=np.float64)
        if w.shape != game.shape:
            raise ValueError("freq_weights must have the length of game")
        _check_game_constant(game, w)
        present = w > 0
    out = {}
    for p, c in PATTERNS.items():
        mask = np.asarray(indicators[c]) != 0
        if present is not None:
            mask &= present
        gm = game[mask]
        if gm.size:
            ug, first = np.unique(gm, return_index=True)
            n_games = int(ug.size)
            n_w = float(w[mask][first].sum()) if w is not None else float(n_games)
        else:
            n_games, n_w = 0, 0.0
        rm = result[mask]
        white, black = bool((rm == 1.0).any()), bool((rm == 0.0).any())
        out[p] = PatternCheck(n_games=n_games, n_games_weighted=n_w, white_win=white,
                              black_win=black,
                              sufficient=n_games >= min_games and white and black)
    return out


# --------------------------------------------------------------------------- one fit


@dataclass
class ModelFit:
    """One fit of the spec 6.1 model: GLM result, design names, derived quantities (unmasked),
    sparse-pattern checks and row/game counts of the data actually fitted."""

    fit: GLMFit
    names: tuple[str, ...]
    derived: dict
    sparse: dict[str, PatternCheck]
    n_rows: int
    n_games: int

    def params_named(self) -> dict[str, float]:
        return dict(zip(self.names, map(float, self.fit.params)))

    def reportable(self) -> dict:
        """Derived quantities with sparse patterns' imb_* and dep_* set to NaN."""
        return mask_insufficient(self.derived, self.sparse)


def fit_model(df, mix, *, class_terms: bool = True, clock: bool = True, freq_weights=None,
              cov: str = "none", start_params=None) -> ModelFit:
    """Design, fit, derived quantities and sparse checks for one data set (e.g. ``BandData.positions``).

    ``cov="cluster"`` clusters by ``df["game"]``. For repeated fits on the same rows (the
    bootstrap) build the design once and call ``fit_glm``/``derived_quantities``/
    ``sparse_patterns`` directly.
    """
    X, names = design_matrix(df, class_terms=class_terms, clock=clock)
    y = response(df)
    game = np.asarray(df["game"])
    fit = fit_glm(X, y, freq_weights, cov=cov, groups=game if cov == "cluster" else None,
                  start_params=start_params)
    sparse = sparse_patterns(game, y, (X, names), freq_weights)
    if freq_weights is None:
        n_games = int(np.unique(game).size)
    else:
        n_games = int(np.unique(game[np.asarray(freq_weights) > 0]).size)
    return ModelFit(fit=fit, names=names, derived=derived_quantities(fit.params, names, mix),
                    sparse=sparse, n_rows=fit.n_rows, n_games=n_games)


# --------------------------------------------------------------------------- descriptives


def describe_band(data: BandData) -> dict:
    """Descriptive numbers of spec 6.1 for one band.

    Games-based numbers use every selected game of the band (``data.games``), including games
    that gave no position; ``draw_rate_games_with_positions`` restricts to games with at least
    one position in ``data.positions``. Position counts are of ``data.positions`` (after any
    null-clock exclusion, which is reported).
    """
    pos, games = data.positions, data.games
    g_res = games["result"].to_numpy(dtype=np.float64)
    with_pos = games["game"].isin(pos["game"].unique()).to_numpy()
    ind = imbalance_indicators(pos["dN"], pos["dB"], pos["dR"], pos["dQ"])
    ind["BP"] = pos["BP"].to_numpy()
    p_game = pos["game"].to_numpy()

    def share(num, den):
        return float(num) / den if den else math.nan

    n_pos, n_games = len(pos), len(games)
    cls_p = pos["cls"].to_numpy()
    cls_g = games["cls"].to_numpy()
    phase = pos["phase"].to_numpy()
    return {
        "month": data.month,
        "band": data.band,
        "sample": data.sample,
        "shards": list(data.shards),
        "games": n_games,
        "games_with_positions": int(with_pos.sum()),
        "positions": n_pos,
        "positions_null_clock": data.n_null_clock,
        "positions_excluded_null_clock": data.n_excluded_null_clock,
        "draw_rate": share((g_res == 0.5).sum(), n_games),
        "draw_rate_games_with_positions": share((g_res[with_pos] == 0.5).sum(), int(with_pos.sum())),
        "white_score": share(g_res.sum(), n_games),
        "games_by_class": {"blitz": int((cls_g == 0).sum()), "rapid": int((cls_g == 1).sum())},
        "positions_by_class": {"blitz": int((cls_p == 0).sum()), "rapid": int((cls_p == 1).sum())},
        "positions_by_phase": {"heavy": int((phase == 0).sum()), "mid": int((phase == 1).sum()),
                               "light": int((phase == 2).sum())},
        "positions_anchor": int(pos["anchor"].sum()),
        "positions_by_pattern": {p: int((ind[c] != 0).sum()) for p, c in PATTERNS.items()},
        "games_by_pattern": {p: int(np.unique(p_game[ind[c] != 0]).size)
                             for p, c in PATTERNS.items()},
    }

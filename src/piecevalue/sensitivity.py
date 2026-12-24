"""Fit definitions of the primary model and the sensitivities (spec 6.3, 6.4; Changes items 2, 7, 8, 9).

One fit is a (fit_id, month, band). ``prepare`` reads everything a fit needs once (no I/O
afterwards); ``fit`` runs the estimator for one set of game weights, so the bootstrap calls
``prepare`` once and ``fit`` once per replicate.

| fit_id | months | bands | rows | terms | resample unit |
|---|---|---|---|---|---|
| primary | both | 0-7 | main sample | full 31 | game |
| S1 | both | 0-7 | main sample | 30 slopes (no const) + 2 thresholds, ordered logit | game |
| S2 | both | 0-7 | blitz games (cls 0) | no class terms | game |
| S3 | both | 0-7 | positions with abs(Net) <= 3 and not promoted | full | game |
| S4 | both | 0-7 | main sample, null clocks kept | no Clock | game |
| S5-without | 2025-09 | 0-7 | main-sample games of the plan's two ``s5_shards`` | full | game, base weights |
| S5-with | 2025-09 | 0-7 | the same plus the S5 time-forfeit games of those shards | full | game, base weights |
| S6 | both | 7 | games with abs(rating_diff) < 200 | full | game |
| S7 | both | 7 | main sample | full | player (item 8) |
| S8-blitz / S8-rapid | both | bands with >= 50,000 selected games of the class | games of the class | no class terms | game |

Game sets (``PreparedFit.game_ids``), which the bootstrap resamples:

- primary, S1, S4, S7: every selected game of the band, including games that gave no position.
- S2, S6, S8: game filters. Every selected game of the band that passes the filter (class, or
  rating difference), including those without positions; a game outside the filter is not in
  the sample.
- S3: a position filter. The games with at least one S3 position (after any null-clock
  exclusion). A game without an S3 position contributes nothing to the S3 fit, so it is left
  out of the sample rather than resampled as an empty game.
- S5: every selected game of the two S5 shards in the band (main sample; for S5-with also the
  time-forfeit sample), including games without positions.

Null clocks: designs with Clock drop positions with a null Clock (counted in
``n_excluded_null_clock``, over the fit's own rows); S4 keeps them. The game set is not
affected by this, except for S3 as stated above.

S5 base weights (item 7): a game of band b, class c and sample s (normal or time forfeit)
weighs E / S, where E and S are the eligible and selected counts of (b, c, s) summed over the
two S5 shards' manifest lines (``filters_band_class[*].eligible``/``selected`` for normal games,
``filters_band_class[*].s5.eligible``/``s5.selected`` for forfeit games). S5-without uses the
same normal-sample weights, so the two S5 fits differ only by the forfeit games.

S1 is a weighted ordered logit (loss < draw < win) with P(y <= j) = F(cut_j - x'b), F logistic,
fitted by Newton's method with an analytic gradient and Hessian (``fit_ordered_logit``). Its
slopes have the sign of the fractional logit's (positive = better for White).
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from piecevalue import model as M
from piecevalue.counts import _connect

FIT_IDS: tuple[str, ...] = (
    "primary", "S1", "S2", "S3", "S4", "S5-without", "S5-with", "S6", "S7",
    "S8-blitz", "S8-rapid",
)
ALL_BANDS = tuple(range(M.N_BANDS))
TOP_BAND = M.N_BANDS - 1
S5_MONTH = M.MAIN_MONTH
S3_MAX_ABS_NET = 3
S6_MAX_ABS_RATING_DIFF = 200  # strict: abs(rating_diff) < 200
S8_MIN_GAMES = 50_000
NET_WEIGHTS = {"dP": 1, "dN": 3, "dB": 3, "dR": 5, "dQ": 9}
THRESHOLD_NAMES = ("cut_0_draw", "cut_draw_1")

# Ordered-logit settings (S1); recorded in the report beside GLM_SETTINGS.
ORDERED_LOGIT_SETTINGS = {
    "library": "piecevalue.sensitivity (numpy)",
    "model": "cumulative logit, P(y <= j) = F(cut_j - x'b), categories loss < draw < win",
    "method": "Newton-Raphson with analytic gradient and Hessian, step halving",
    "tol": 1e-8,
    "tol_criterion": "absolute change in 2 x weighted log-likelihood between iterations "
                     "(the GLM deviance criterion)",
    "maxiter": 100,
    "start": "slopes 0, thresholds at the logits of the weighted cumulative shares, "
             "or start_params",
    "zero_weight_rows": "removed before fitting",
    "all_zero_columns": "removed; coefficient NaN",
    "rank_deficient": "slopes with a constant column rank deficient: not fitted, counted as "
                      "not converged",
    "missing_category": "an outcome with no positive-weight row: not fitted, counted as not "
                        "converged",
}


# --------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class FitSpec:
    """One fit of the table above. ``cls``: the class kept by S2 and S8 (None for all)."""

    fit_id: str
    n_resamples: int
    estimator: str          # "glm" or "ordered_logit"
    resample_unit: str      # "game" or "player"
    class_terms: bool
    clock: bool
    cls: int | None = None
    description: str = ""

    def months(self) -> tuple[str, ...]:
        if self.fit_id.startswith("S5"):
            return (S5_MONTH,)
        return M.MONTHS

    def bands(self, root, month) -> tuple[int, ...]:
        """Bands fitted for ``month``. S8 counts the class's selected games per band from the
        committed main-sample games files (games without positions included)."""
        if month not in self.months():
            raise ValueError(f"{self.fit_id} is not fitted for {month}")
        if self.fit_id in ("S6", "S7"):
            return (TOP_BAND,)
        if self.fit_id.startswith("S8"):
            n = class_games_per_band(root, month, self.cls)
            return tuple(b for b in ALL_BANDS if n.get(b, 0) >= S8_MIN_GAMES)
        return ALL_BANDS


_SPECS = {
    "primary": FitSpec("primary", 1000, "glm", "game", True, True,
                       description="main sample, full model"),
    "S1": FitSpec("S1", 200, "ordered_logit", "game", True, True,
                  description="ordered logit, same slopes, thresholds for the intercept"),
    "S2": FitSpec("S2", 200, "glm", "game", False, True, cls=0,
                  description="blitz games only, no class terms"),
    "S3": FitSpec("S3", 200, "glm", "game", True, True,
                  description="positions with abs(Net) <= 3 and not promoted"),
    "S4": FitSpec("S4", 200, "glm", "game", True, False,
                  description="no Clock term, null clocks kept"),
    "S5-without": FitSpec("S5-without", 200, "glm", "game", True, True,
                          description="main-sample games of the two S5 shards, base weights"),
    "S5-with": FitSpec("S5-with", 200, "glm", "game", True, True,
                       description="S5-without plus the time-forfeit games, base weights"),
    "S6": FitSpec("S6", 200, "glm", "game", True, True,
                  description="2200+ games with abs(rating_diff) < 200"),
    "S7": FitSpec("S7", 200, "glm", "player", True, True,
                  description="2200+ with the by-player bootstrap"),
    "S8-blitz": FitSpec("S8-blitz", 200, "glm", "game", False, True, cls=0,
                        description="blitz games only, bands with >= 50,000 blitz games"),
    "S8-rapid": FitSpec("S8-rapid", 200, "glm", "game", False, True, cls=1,
                        description="rapid games only, bands with >= 50,000 rapid games"),
}
assert tuple(_SPECS) == FIT_IDS


def get_spec(fit_id) -> FitSpec:
    try:
        return _SPECS[fit_id]
    except KeyError:
        raise ValueError(f"unknown fit_id {fit_id!r}; expected one of {FIT_IDS}") from None


def class_games_per_band(root, month, cls) -> dict[int, int]:
    """{band: selected main-sample games of class ``cls``} from the committed games files."""
    files = M.shard_files(root, month, "main")
    if not files:
        raise ValueError(f"{month}: no main-sample shard files")
    g_files = [str(g) for g, _ in files.values()]
    with _connect() as con:
        rows = con.sql("SELECT band, count(*) FROM read_parquet(?) WHERE cls = ? GROUP BY band",
                       params=[g_files, int(cls)]).fetchall()
    return {int(b): int(n) for b, n in rows}


# --------------------------------------------------------------------------- S5 weights


def load_plan(root, month) -> dict:
    return json.loads((Path(root) / "manifests" / f"{month}-plan.json").read_text())


def load_manifest_lines(root, month) -> list[dict]:
    path = Path(root) / "manifests" / f"{month}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def s5_counts(lines, shards) -> dict[tuple[int, int, str], tuple[int, int]]:
    """{(band, cls, sample): (eligible, selected)} summed over the manifest lines of ``shards``.

    ``sample`` is "main" (normal games: ``eligible``/``selected``) or "s5" (time forfeits:
    ``s5.eligible``/``s5.selected``). Raises if a shard has no line, more than one, or a line
    has no S5 counts.
    """
    shards = [int(s) for s in shards]
    by_shard: dict[int, list[dict]] = {}
    for line in lines:
        by_shard.setdefault(int(line["shard"]), []).append(line)
    out: dict[tuple[int, int, str], list[int]] = {}
    for s in shards:
        found = by_shard.get(s, [])
        if len(found) != 1:
            raise ValueError(f"shard {s}: {len(found)} manifest lines, expected 1")
        for e in found[0]["filters_band_class"]:
            if not isinstance(e.get("s5"), dict):
                raise ValueError(f"shard {s}: band {e['band']} class {e['cls']} has no S5 counts")
            for sample, src in (("main", e), ("s5", e["s5"])):
                acc = out.setdefault((int(e["band"]), int(e["cls"]), sample), [0, 0])
                acc[0] += int(src["eligible"])
                acc[1] += int(src["selected"])
    return {k: (v[0], v[1]) for k, v in out.items()}


def s5_base_weights(counts) -> dict[tuple[int, int, str], float]:
    """{(band, cls, sample): eligible / selected}, the inverse selection fraction (item 7).
    Cells with no selected game get NaN (they have no game to weigh)."""
    return {k: (e / s if s > 0 else math.nan) for k, (e, s) in counts.items()}


# --------------------------------------------------------------------------- prepared fit


@dataclass
class PreparedFit:
    """Everything needed to fit one (fit, month, band), with no further I/O.

    ``describe`` (addition to the interface): ``model.describe_band`` of the fit's own sample
    (its games and the rows actually fitted), for the point-estimate file.
    """

    fit_id: str
    month: str
    band: int
    names: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    row_game: np.ndarray
    game_ids: np.ndarray
    game_result: np.ndarray
    base_weight: np.ndarray
    white_player: np.ndarray | None
    black_player: np.ndarray | None
    indicators: dict[str, np.ndarray]
    mix: dict
    n_excluded_null_clock: int
    describe: dict = field(default_factory=dict)

    @property
    def spec(self) -> FitSpec:
        return get_spec(self.fit_id)


def _s3_mask(pos: pd.DataFrame) -> np.ndarray:
    net = sum(w * pos[c].to_numpy(dtype=np.int64) for c, w in NET_WEIGHTS.items())
    return (np.abs(net) <= S3_MAX_ABS_NET) & ~pos["promoted"].to_numpy(dtype=bool)


def _load_sample(root, spec: FitSpec, month: str, band: int):
    """(games, positions with null clocks still in, shards, base-weight lookup or None)."""
    if not spec.fit_id.startswith("S5"):
        d = M.load_band(root, month, band, drop_null_clock=False)
        return d.games, d.positions, d.shards, None
    shards = [int(s) for s in load_plan(root, month)["s5_shards"]]
    counts = s5_counts(load_manifest_lines(root, month), shards)
    weights = s5_base_weights(counts)
    parts = [("main", M.load_band(root, month, band, sample="main", shards=shards,
                                  drop_null_clock=False))]
    if spec.fit_id == "S5-with":
        parts.append(("s5", M.load_band(root, month, band, sample="s5", shards=shards,
                                        drop_null_clock=False)))
    games, pos = [], []
    for sample, d in parts:
        g = d.games.copy()
        g["sample"] = sample
        # the files must hold exactly the games the manifest says were selected
        for c in (0, 1):
            n_file = int((g["cls"] == c).sum())
            n_man = counts.get((band, c, sample), (0, 0))[1]
            if n_file != n_man:
                raise ValueError(f"{month} band {band} class {c} {sample}: {n_file} games in "
                                 f"the files, {n_man} selected in the manifest")
        games.append(g)
        pos.append(d.positions)
    games = pd.concat(games, ignore_index=True)
    if games["game"].duplicated().any():
        raise ValueError("a game id occurs in both the main and the S5 sample")
    games = games.sort_values("game", kind="stable").reset_index(drop=True)
    pos = pd.concat(pos, ignore_index=True).sort_values(["game", "ply"], kind="stable")
    return games, pos.reset_index(drop=True), tuple(shards), weights


def prepare(root, fit_id, month, band) -> PreparedFit:
    """Read and filter the rows of one (fit, month, band) and build its design.

    Raises ``ValueError`` for a month or band the fit does not cover (S8: a band below the
    50,000-game threshold), and for inconsistent files (see ``model.load_band``).
    """
    spec = get_spec(fit_id)
    band = int(band)
    root = Path(root)
    if band not in spec.bands(root, month):
        raise ValueError(f"{fit_id} is not fitted for {month} band {band}")
    mix = M.load_reference_mix(root)
    games, pos, shards, weights = _load_sample(root, spec, month, band)

    # game filters (S2, S6, S8)
    if spec.cls is not None:
        games = games.loc[games["cls"].to_numpy() == spec.cls]
    if fit_id == "S6":
        games = games.loc[np.abs(games["rating_diff"].to_numpy(dtype=np.int64))
                          < S6_MAX_ABS_RATING_DIFF]
    games = games.reset_index(drop=True)
    pos = pos.loc[pos["game"].isin(games["game"]).to_numpy()]
    # position filter (S3)
    if fit_id == "S3":
        pos = pos.loc[_s3_mask(pos)]
    # null clocks, counted over the fit's own rows
    null = pos["clock"].isna().to_numpy()
    n_null = int(null.sum())
    excluded = 0
    if spec.clock and n_null:
        pos = pos.loc[~null]
        excluded = n_null
    pos = pos.reset_index(drop=True)
    if fit_id == "S3":
        games = games.loc[games["game"].isin(pos["game"]).to_numpy()].reset_index(drop=True)

    game_ids = games["game"].to_numpy(dtype=np.int64)
    p_game = pos["game"].to_numpy(dtype=np.int64)
    row_game = np.searchsorted(game_ids, p_game)
    if len(p_game) and (row_game.max() >= len(game_ids)
                        or not (game_ids[row_game] == p_game).all()):
        raise ValueError("a position has no game in the fit's game set")

    X, names = M.design_matrix(pos, class_terms=spec.class_terms, clock=spec.clock)
    y = M.response(pos)
    idx = {n: i for i, n in enumerate(names)}
    indicators = {c: X[:, idx[c]].astype(np.int8) for c in M.PATTERNS.values()}
    if spec.estimator == "ordered_logit":
        X = np.ascontiguousarray(X[:, 1:])
        names = names[1:] + THRESHOLD_NAMES

    if weights is None:
        base = np.ones(len(game_ids))
    else:
        keys = zip(games["band"].astype(int), games["cls"].astype(int), games["sample"])
        base = np.array([weights[k] for k in keys], dtype=np.float64)
        if not np.isfinite(base).all() or (base <= 0).any():
            raise ValueError("S5 base weights are not positive and finite")

    white = black = None
    if spec.resample_unit == "player":
        wp, bp = games["white_player"], games["black_player"]
        if wp.isna().any() or bp.isna().any():
            raise ValueError("S7: a game of the band has no player index")
        white, black = wp.to_numpy(dtype=np.int64), bp.to_numpy(dtype=np.int64)

    describe = M.describe_band(M.BandData(
        month=month, band=band, sample="main+s5" if fit_id == "S5-with" else "main",
        shards=tuple(shards), positions=pos, games=games, n_null_clock=n_null,
        n_excluded_null_clock=excluded))
    describe["fit_id"] = fit_id
    return PreparedFit(
        fit_id=fit_id, month=month, band=band, names=tuple(names), X=X, y=y,
        row_game=row_game.astype(np.int64), game_ids=game_ids,
        game_result=games["result"].to_numpy(dtype=np.float64), base_weight=base,
        white_player=white, black_player=black, indicators=indicators, mix=mix,
        n_excluded_null_clock=excluded, describe=describe)


# --------------------------------------------------------------------------- fitting


@dataclass
class FitResult:
    """Result of one fit. ``n_rows`` and ``warnings`` are additions to the interface."""

    params: np.ndarray
    converged: bool
    iterations: int
    error: str | None
    zero_columns: tuple[str, ...]
    separation: bool
    derived: dict[str, float]
    sparse: dict
    n_rows: int = 0
    warnings: tuple[str, ...] = ()


def fit(prep: PreparedFit, game_weight: np.ndarray | None = None, start_params=None) -> FitResult:
    """Fit ``prep`` with game weights (length G; None = ``prep.base_weight``).

    The row weight is ``game_weight[row_game]``; rows of weight 0 drop out. The bootstrap passes
    resample counts times ``base_weight``. ``derived`` is ``model.derived_quantities`` with the
    sparse rule (on this fit's rows and weights) applied by ``model.mask_insufficient``.
    """
    G = len(prep.game_ids)
    if game_weight is None:
        gw = prep.base_weight
    else:
        gw = np.asarray(game_weight, dtype=np.float64)
        if gw.shape != (G,):
            raise ValueError(f"game_weight must have length {G}")
    row_w = gw[prep.row_game]
    estimator = fit_ordered_logit if prep.spec.estimator == "ordered_logit" else M.fit_glm
    r = estimator(prep.X, prep.y, row_w, start_params=start_params)
    sparse = M.sparse_patterns(prep.game_ids[prep.row_game], prep.y, prep.indicators, row_w)
    derived = M.mask_insufficient(M.derived_quantities(r.params, prep.names, prep.mix), sparse)
    return FitResult(params=r.params, converged=r.converged, iterations=r.iterations,
                     error=r.error, zero_columns=tuple(prep.names[j] for j in r.zero_columns),
                     separation=r.separation, derived=derived, sparse=sparse,
                     n_rows=r.n_rows, warnings=r.warnings)


# --------------------------------------------------------------------------- ordered logit


def _logistic(z):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-z))


def _ol_terms(eta, cuts, cat):
    """Per-row log-likelihood pieces for categories 0..J with thresholds ``cuts`` (J,).

    Returns (p, fu, fl, du, dl) with u = cut_cat - eta (upper), l = cut_{cat-1} - eta (lower):
    p = F(u) - F(l), f = F', d = F''. Infinite bounds have F 1 or 0 and f = d = 0.
    """
    J = len(cuts)
    upper = cat < J
    lower = cat > 0
    Fu = np.ones_like(eta)
    Fl = np.zeros_like(eta)
    u = cuts[np.minimum(cat, J - 1)] - eta
    l = cuts[np.maximum(cat - 1, 0)] - eta
    Fu_ = _logistic(u)
    Fl_ = _logistic(l)
    Fu[upper] = Fu_[upper]
    Fl[lower] = Fl_[lower]
    fu = np.where(upper, Fu * (1 - Fu), 0.0)
    fl = np.where(lower, Fl * (1 - Fl), 0.0)
    du = fu * (1 - 2 * Fu)
    dl = fl * (1 - 2 * Fl)
    # top category: 1 - F(l) = F(-l), computed directly to keep precision
    p = np.where(upper, Fu - Fl, _logistic(-l))
    return p, fu, fl, du, dl


def _ol_loglik(X, cat, w, b, cuts):
    if not (np.diff(cuts) > 0).all():
        return -np.inf
    p = _ol_terms(X @ b, cuts, cat)[0]
    if (p <= 0).any():
        return -np.inf
    return float(w @ np.log(p))


def _ol_grad_hess(X, cat, w, b, cuts):
    """Gradient and Hessian of the weighted log-likelihood in (b, cuts)."""
    k, J = X.shape[1], len(cuts)
    p, fu, fl, du, dl = _ol_terms(X @ b, cuts, cat)
    ip = 1.0 / p
    a = (fu - fl) * ip
    g_eta = -a                               # d log p / d eta
    h_ee = (du - dl) * ip - a * a            # d2 / d eta2
    h_eu = -du * ip + a * fu * ip            # d2 / d eta d cut_upper
    h_el = dl * ip - a * fl * ip             # d2 / d eta d cut_lower
    h_uu = du * ip - (fu * ip) ** 2
    h_ll = -dl * ip - (fl * ip) ** 2
    h_ul = fu * fl * ip * ip
    up = np.stack([cat == j for j in range(J)], axis=1)       # cut j is the upper bound
    lo = np.stack([cat == j + 1 for j in range(J)], axis=1)   # cut j is the lower bound
    g = np.empty(k + J)
    g[:k] = X.T @ (w * g_eta)
    g[k:] = (w * fu * ip) @ up - (w * fl * ip) @ lo
    H = np.empty((k + J, k + J))
    H[:k, :k] = X.T @ (X * (w * h_ee)[:, None])
    H[:k, k:] = X.T @ (up * (w * h_eu)[:, None] + lo * (w * h_el)[:, None])
    H[k:, :k] = H[:k, k:].T
    Hc = np.diag((w * h_uu) @ up + (w * h_ll) @ lo)
    for j in range(J - 1):
        both = lo[:, j] & up[:, j + 1]   # lower bound cut j, upper bound cut j+1
        Hc[j, j + 1] = Hc[j + 1, j] = (w * h_ul)[both].sum()
    H[k:, k:] = Hc
    return g, H, p


def fit_ordered_logit(X, y, freq_weights=None, *, start_params=None) -> M.GLMFit:
    """Weighted ordered logit (loss < draw < win), returned as a ``model.GLMFit``.

    ``X`` (n, k): slope columns without a constant; ``y`` in {0, 0.5, 1}; ``freq_weights`` (n,)
    frequency weights (rows of weight 0 removed). ``params`` has length k + 2: the slopes, then
    the thresholds ``cut_0_draw`` < ``cut_draw_1`` (P(y <= j) = F(cut_j - x'b)). ``start_params``
    in the same layout may be given; entries of dropped columns are ignored, and it is not used
    if it is not finite or its thresholds are not increasing.

    Handled like ``model.fit_glm``: columns all zero on the rows used are dropped (NaN params,
    ``zero_columns``); if the remaining columns together with a constant are rank deficient, or
    an outcome has no positive-weight row, the fit is not run (``converged=False``, ``error``
    set). Non-finite input or no rows give a failed fit; invalid arguments raise ``ValueError``.
    ``iterations`` counts Newton steps; ``converged`` is False if ``maxiter`` is reached.
    ``separation``: every row's observed outcome is predicted with probability 1 (the
    complete-prediction check statsmodels' GLM uses). Holds no reference cycles.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError("X must be (n, k) and y (n,)")
    k = X.shape[1]
    J = 2
    K = k + J

    def failed(error, n_rows, zero=()):
        return M.GLMFit(params=np.full(K, np.nan), converged=False, iterations=0,
                        n_rows=n_rows, zero_columns=tuple(zero), error=error)

    if freq_weights is None:
        w = np.ones(len(y))
    else:
        w = np.asarray(freq_weights, dtype=np.float64)
        if w.shape != y.shape:
            raise ValueError("freq_weights must have length n")
        if not np.isfinite(w).all():
            return failed("non-finite input", len(y))
        if (w < 0).any():
            raise ValueError("freq_weights must be non-negative")
        keep = w > 0
        if not keep.all():
            X, y, w = X[keep], y[keep], w[keep]
    n = len(y)
    if n == 0:
        return failed("no rows", 0)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        return failed("non-finite input", n)
    if not np.isin(y, (0.0, 0.5, 1.0)).all():
        raise ValueError("y outside {0, 0.5, 1}")
    cat = np.rint(y * 2).astype(np.int64)
    nonzero = np.flatnonzero((X != 0).any(axis=0))
    zero = tuple(int(j) for j in np.setdiff1d(np.arange(k), nonzero))
    if zero:
        X = np.ascontiguousarray(X[:, nonzero])
    kk = X.shape[1]
    share = np.array([w[cat == j].sum() for j in range(J + 1)])
    if (share <= 0).any():
        return failed("outcome category missing", n, zero)
    if n < kk + J or np.linalg.matrix_rank(np.column_stack([np.ones(n), X])) < kk + 1:
        return failed("rank deficient", n, zero)

    cum = np.cumsum(share)[:J] / share.sum()
    b = np.zeros(kk)
    cuts = np.log(cum / (1 - cum))
    if start_params is not None:
        sp = np.asarray(start_params, dtype=np.float64)
        if sp.shape != (K,):
            raise ValueError(f"start_params must have length {K}")
        sb, sc = sp[:k][nonzero], sp[k:]
        if np.isfinite(sb).all() and np.isfinite(sc).all() and (np.diff(sc) > 0).all():
            b, cuts = sb.copy(), sc.copy()

    tol, maxiter = ORDERED_LOGIT_SETTINGS["tol"], ORDERED_LOGIT_SETTINGS["maxiter"]
    caught_msgs: list[str] = []
    converged = False
    it = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            ll = _ol_loglik(X, cat, w, b, cuts)
            if not np.isfinite(ll):  # bad start values: fall back to the default start
                b, cuts = np.zeros(kk), np.log(cum / (1 - cum))
                ll = _ol_loglik(X, cat, w, b, cuts)
            while it < maxiter:
                g, H, _ = _ol_grad_hess(X, cat, w, b, cuts)
                step = np.linalg.solve(-H, g)
                it += 1
                t = 1.0
                for _ in range(60):
                    nb, nc = b + t * step[:kk], cuts + t * step[kk:]
                    nll = _ol_loglik(X, cat, w, nb, nc)
                    if nll >= ll - 1e-12 * abs(ll):
                        break
                    t *= 0.5
                else:
                    # no ascent possible: at the optimum to machine precision, or stuck
                    converged = bool(abs(g @ step) < tol)
                    break
                b, cuts = nb, nc
                change = 2 * abs(nll - ll)
                ll = nll
                if change < tol:
                    converged = True
                    break
            p = _ol_terms(X @ b, cuts, cat)[0]
            separation = bool(np.allclose(p, 1.0))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            return failed(f"{type(exc).__name__}: {exc}", n, zero)
        caught_msgs = list(dict.fromkeys(str(c.message) for c in caught))
    params = np.full(K, np.nan)
    params[nonzero] = b
    params[k:] = cuts
    return M.GLMFit(params=params, converged=converged, iterations=it, n_rows=n,
                    zero_columns=zero, separation=separation,
                    warnings=tuple(caught_msgs))

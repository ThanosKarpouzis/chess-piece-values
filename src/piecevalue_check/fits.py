"""Fit definitions of spec 6.3 and Changes items 7, 8, 9 and 10, as data, and
the data selection each one implies.

A definition says which months and bands it covers, which games and rows enter
it, which terms the model has, how the games are weighted and what the
bootstrap resamples. ``select`` turns one definition, month and band into the
fit's data: the draw units (games, in ascending game index), their base
weights, the rows and the design matrix.

Game set. Game filters (class, rating difference, S5 shards and samples) keep
games that gave no position: they still count toward the quota and are draw
units of the bootstrap. A row filter (S3) removes rows; a game left with no row
leaves the fit (shared choice ``game_set``). Rows dropped because Clock is
missing do not remove their game.

S5 weights (spec Changes item 7, shared choice ``s5_weights``): each game gets
eligible / selected of its band x class x sample, the counts summed over the
two S5 shards' manifest lines (the cells item 7 names are band x class x
sample; ``pooling="shard"`` gives the per-shard reading instead). The main
sample uses ``filters_band_class[].eligible`` and ``selected``, the
time-forfeit sample the same fields under ``s5``. S5-without is the main sample
of the two S5 shards with the same weights as in S5-with.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import load
from .design import Design, build_design, net

N_BANDS = load.N_BANDS
ALL_BANDS = tuple(range(N_BANDS))
S8_MIN_GAMES = 50_000
TOP_BAND = 7

# Order of seeds.json ``fit_ids``; the index is the second element of the spawn key.
FIT_IDS = ("primary", "S1", "S2", "S3", "S4", "S5-without", "S5-with", "S6", "S7",
           "S8-blitz", "S8-rapid")


@dataclass(frozen=True)
class FitDef:
    id: str
    months: tuple[str, ...]
    bands: tuple[int, ...] | None          # None: decided from the data (S8-rapid)
    model: str = "glm"                     # "glm" or "ordered"
    class_terms: bool = True
    clock: bool = True
    cls: int | None = None                 # keep only games of this class
    max_abs_rating_diff: int | None = None  # keep games with |rating_diff| < this
    near_balanced: bool = False            # row filter: |Net| <= 3 and promoted == 0
    s5: str | None = None                  # None, "without" or "with"
    weights: str = "unit"                  # "unit" or "s5_inverse_fraction"
    resample_unit: str = "game"            # "game" or "player"
    n_replicates: int = 200
    alias_of: str | None = None
    notes: str = ""

    @property
    def fit_index(self) -> int:
        return FIT_IDS.index(self.id)

    @property
    def const(self) -> bool:
        return self.model == "glm"


BOTH = load.MONTHS
MAIN = (load.MAIN_MONTH,)

FITS: dict[str, FitDef] = {f.id: f for f in (
    FitDef("primary", BOTH, ALL_BANDS, n_replicates=1000,
           notes="spec 6.1: all rows, class terms, Clock"),
    FitDef("S1", BOTH, ALL_BANDS, model="ordered",
           notes="ordered logit, same terms, cuts instead of the constant"),
    FitDef("S2", BOTH, ALL_BANDS, class_terms=False, cls=0,
           notes="blitz only, no class terms (reference slope without wR, item 9)"),
    FitDef("S3", BOTH, ALL_BANDS, near_balanced=True,
           notes="|Net| <= 3 and promoted == 0"),
    FitDef("S4", BOTH, ALL_BANDS, clock=False,
           notes="no Clock; rows with missing Clock kept"),
    FitDef("S5-without", MAIN, ALL_BANDS, s5="without", weights="s5_inverse_fraction",
           notes="main sample of the two S5 shards, inverse selection-fraction weights (item 7)"),
    FitDef("S5-with", MAIN, ALL_BANDS, s5="with", weights="s5_inverse_fraction",
           notes="S5-without plus the time-forfeit sample of the same shards (item 7)"),
    FitDef("S6", BOTH, (TOP_BAND,), max_abs_rating_diff=200,
           notes="2200+, |rating_diff| < 200"),
    FitDef("S7", BOTH, (TOP_BAND,), resample_unit="player",
           notes="2200+, by-player bootstrap, product weights (item 8); point fit = primary"),
    FitDef("S8-blitz", BOTH, ALL_BANDS, class_terms=False, cls=0, alias_of="S2",
           notes="identical to S2 (item 10); no replicates of its own"),
    FitDef("S8-rapid", BOTH, None, class_terms=False, cls=1,
           notes="rapid only, no class terms, bands with >= 50,000 rapid games"),
)}


def resolve(fit_id: str) -> FitDef:
    """The definition that is actually fitted (S8-blitz -> S2)."""
    f = FITS[fit_id]
    return FITS[f.alias_of] if f.alias_of else f


def fitted_ids() -> list[str]:
    """Definitions with their own fits and replicates (aliases left out)."""
    return [k for k, f in FITS.items() if f.alias_of is None]


# ---------------------------------------------------------------------------
# Bands

def class_game_counts(games: pd.DataFrame) -> dict[int, dict[int, int]]:
    """{band: {cls: number of selected main-sample games}}."""
    g = games.loc[games["sample"] == "main"] if "sample" in games else games
    out: dict[int, dict[int, int]] = {b: {0: 0, 1: 0} for b in ALL_BANDS}
    for (b, c), n in g.groupby(["band", "cls"]).size().items():
        out[int(b)][int(c)] = int(n)
    return out


def bands_for(fit: FitDef, games: pd.DataFrame | None = None,
              month: str | None = None, root=None) -> tuple[int, ...]:
    """Bands of a definition; for S8 the bands with >= 50,000 games of its class
    (from the games tables of the month)."""
    if fit.bands is not None:
        return fit.bands
    if games is None:
        games = load.load_games(month, root=root, columns=["game", "band", "cls"])
    counts = class_game_counts(games)
    return tuple(b for b in ALL_BANDS if counts[b][fit.cls] >= S8_MIN_GAMES)


# ---------------------------------------------------------------------------
# S5 weights

def s5_shards(month: str, root=None) -> list[int]:
    """Shards with S5 files; checked against the first two of the permutation and
    the manifest's s5 flags."""
    have = sorted(load.shard_files("games", month, root, s5=True))
    perm = load.load_plan(month, root)["permutation"][:2]
    flagged = sorted(int(d["shard"]) for d in load.load_manifest(month, root) if d.get("s5"))
    if have != sorted(perm) or have != flagged:
        raise load.RefusalError(f"{month}: S5 files {have}, permutation start {perm}, "
                                f"manifest s5 flags {flagged} disagree")
    return have


def s5_fraction_table(manifest: list[dict], shards: list[int],
                      pooling: str = "pooled") -> pd.DataFrame:
    """Rows (band, cls, sample, eligible, selected, weight = eligible / selected),
    counts summed over ``shards``; with ``pooling="shard"`` one row per shard
    (with a ``shard`` column) instead."""
    if pooling not in ("pooled", "shard"):
        raise ValueError(pooling)
    recs = []
    for d in manifest:
        if int(d["shard"]) not in shards:
            continue
        for r in d["filters_band_class"]:
            for sample, src in (("main", r), ("s5", r.get("s5"))):
                if src is None:
                    raise load.RefusalError(f"shard {d['shard']}: no s5 counts")
                e, s = int(src["eligible"]), int(src["selected"])
                recs.append({"shard": int(d["shard"]), "band": int(r["band"]),
                             "cls": int(r["cls"]), "sample": sample, "eligible": e,
                             "selected": s})
    t = pd.DataFrame(recs)
    if pooling == "pooled":
        t = t.groupby(["band", "cls", "sample"], as_index=False)[["eligible", "selected"]].sum()
    t["weight"] = np.where(t["selected"] > 0, t["eligible"] / t["selected"].where(
        t["selected"] > 0, 1), np.nan)
    return t


def s5_weights(games: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Base weight per game (games need shard, band, cls, sample)."""
    keys = [k for k in ("shard", "band", "cls", "sample") if k in table.columns]
    j = games[keys].astype({k: int for k in keys if k != "sample"}).merge(
        table, on=keys, how="left", validate="many_to_one")
    w = j["weight"].to_numpy(np.float64)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise load.RefusalError("S5 game without a positive selection-fraction weight")
    return w


# ---------------------------------------------------------------------------
# Selection

@dataclass
class Selection:
    fit: FitDef
    month: str
    band: int
    game_ids: np.ndarray            # draw units for game resampling, ascending
    base_weight: np.ndarray         # per game, aligned with game_ids
    rows: pd.DataFrame              # rows entering the fit (before the Clock drop)
    design: Design
    row_game: np.ndarray            # index into game_ids for each design row
    players: np.ndarray | None = None       # sorted distinct player ids (S7)
    game_players: np.ndarray | None = None  # (G, 2) index into players: white, black
    info: dict = field(default_factory=dict)

    @property
    def n_units(self) -> int:
        return len(self.players) if self.fit.resample_unit == "player" else len(self.game_ids)

    def row_weights(self, game_weight: np.ndarray) -> np.ndarray:
        return np.asarray(game_weight, dtype=np.float64)[self.row_game]

    def counts(self) -> dict:
        rw = self.row_weights(self.base_weight)
        fitted_games = np.unique(self.row_game[rw > 0])
        return {"games": int(len(self.game_ids)),
                "games_with_positions": int(len(fitted_games)),
                "positions": int(len(self.row_game)),
                "n_excluded_null_clock": int(self.design.n_dropped_clock),
                "base_weight_sum": float(self.base_weight.sum())}


def select_games(fit: FitDef, band: int, games: pd.DataFrame,
                 s5_shard_list: list[int] | None = None) -> pd.DataFrame:
    """Games of the band passing the definition's game filters."""
    g = games.loc[games["band"] == band]
    if fit.s5 is None:
        g = g.loc[g["sample"] == "main"]
    else:
        if s5_shard_list is None:
            raise ValueError("S5 fits need the S5 shards")
        g = g.loc[g["shard"].isin(s5_shard_list)]
        if fit.s5 == "without":
            g = g.loc[g["sample"] == "main"]
    if fit.cls is not None:
        g = g.loc[g["cls"] == fit.cls]
    if fit.max_abs_rating_diff is not None:
        g = g.loc[g["rating_diff"].abs() < fit.max_abs_rating_diff]
    return g


def row_filter(fit: FitDef, rows: pd.DataFrame) -> np.ndarray:
    keep = np.ones(len(rows), dtype=bool)
    if fit.near_balanced:
        keep &= (np.abs(net(rows)) <= 3) & ~rows["promoted"].to_numpy(bool)
    return keep


def select(fit: FitDef, month: str, band: int, games: pd.DataFrame, rows: pd.DataFrame,
           manifest: list[dict] | None = None, s5_shard_list: list[int] | None = None
           ) -> Selection:
    """Data of one fit. ``games`` and ``rows`` are as loaded by piecevalue_check.load
    (with ``sample`` and ``shard``; S5 files included for S5 fits)."""
    fit = resolve(fit.id) if fit.alias_of else fit
    if month not in fit.months:
        raise ValueError(f"{fit.id} is not fitted for {month}")
    g = select_games(fit, band, games, s5_shard_list)
    if g["game"].duplicated().any():
        raise load.RefusalError(f"{month} {fit.id} band {band}: duplicate game index")
    r = rows.loc[rows["game"].isin(g["game"].to_numpy())]
    r = r.loc[row_filter(fit, r)]
    if fit.near_balanced:
        g = g.loc[g["game"].isin(r["game"].unique())]
    g = g.sort_values("game", kind="stable").reset_index(drop=True)
    r = r.sort_values(["game", "ply"], kind="stable").reset_index(drop=True)
    game_ids = g["game"].to_numpy(np.int64)

    if fit.weights == "unit":
        bw = np.ones(len(g))
    elif fit.weights == "s5_inverse_fraction":
        if manifest is None:
            raise ValueError("S5 weights need the manifest")
        bw = s5_weights(g, s5_fraction_table(manifest, s5_shard_list))
    else:
        raise ValueError(fit.weights)

    d = build_design(r, class_terms=fit.class_terms, clock=fit.clock, const=fit.const)
    row_game = np.searchsorted(game_ids, d.game)
    if len(game_ids) and not np.array_equal(game_ids[np.minimum(row_game, len(game_ids) - 1)],
                                            d.game):
        raise load.RefusalError("a row's game is not among the fit's games")
    sel = Selection(fit=fit, month=month, band=band, game_ids=game_ids, base_weight=bw,
                    rows=r, design=d, row_game=row_game)
    if fit.resample_unit == "player":
        wp = g["white_player"].to_numpy(dtype="float64", na_value=np.nan)
        if np.isnan(wp).any() or g["black_player"].isna().any():
            raise load.RefusalError("S7 game without a player index")
        w = g["white_player"].to_numpy(np.int64)
        b = g["black_player"].to_numpy(np.int64)
        players = np.unique(np.concatenate([w, b]))
        sel.players = players
        sel.game_players = np.column_stack([np.searchsorted(players, w),
                                            np.searchsorted(players, b)])
    return sel


def game_weights(sel: Selection, unit_counts: np.ndarray) -> np.ndarray:
    """Game frequency weights from unit counts: counts x base weight for game
    units, counts[white] x counts[black] x base weight for player units."""
    c = np.asarray(unit_counts, dtype=np.float64)
    if sel.fit.resample_unit == "player":
        return c[sel.game_players[:, 0]] * c[sel.game_players[:, 1]] * sel.base_weight
    return c * sel.base_weight


def with_months(fit: FitDef, months: tuple[str, ...]) -> FitDef:
    """A copy covering other months (tests)."""
    return replace(fit, months=months)

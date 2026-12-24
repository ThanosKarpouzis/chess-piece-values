"""Fits of the extension (docs/spec-low-ratings.md sections 4 and 6).

The backend of ``piecevalue_ext.bootstrap``. The estimator, the sparse rule and the derived
quantities are the main study's: ``fit`` is ``piecevalue.sensitivity.fit``, and ``prepare``
returns that module's ``PreparedFit``. Fit ids keep the main study's names and order, so that
the seed scheme gives the same fit indices.

| Fit id | Extension | Bands | Replicates | Resample unit |
|---|---|---|---|---|
| primary | sections 4 and 5 | 100, 101 | 1,000 | game |
| S3 | L1, near-balanced positions | 100, 101 | none (point only) | |
| S2 | L2, blitz games only | 101 | none (point only) | |
| S7 | L3, main sample | 100, 101 | 200 | player |

Band 0 (800-999 of the main study) can be prepared for primary, S2 and S3 only, for the check
that this module gives the main study's fits. Any other pair is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from piecevalue import model as M
from piecevalue import sensitivity as S
from piecevalue.sensitivity import FIT_IDS, ORDERED_LOGIT_SETTINGS, fit  # noqa: F401 (backend)
from piecevalue_ext import common
from piecevalue_ext.load import load_band

CHECK_BAND = 0


@dataclass(frozen=True)
class ExtSpec(S.FitSpec):
    """The main study's fit definition with the extension's bands and replicate count."""

    new_bands: tuple[int, ...] = ()
    check_bands: tuple[int, ...] = ()

    def months(self) -> tuple[str, ...]:
        return (common.MONTH,)

    def bands(self, root=None, month=common.MONTH) -> tuple[int, ...]:
        """The new bands this fit is run for (the check band is not among them)."""
        if month not in self.months():
            raise ValueError(f"{self.fit_id} is not fitted for {month}")
        return self.new_bands


def _spec(fit_id: str, n_resamples: int, new_bands, check_bands=()) -> ExtSpec:
    main = S.get_spec(fit_id)
    base = {f.name: getattr(main, f.name) for f in fields(main)}
    return ExtSpec(**base | {"n_resamples": n_resamples},
                   new_bands=tuple(new_bands), check_bands=tuple(check_bands))


_SPECS = {s.fit_id: s for s in (
    _spec("primary", 1000, common.LOW_BAND_IDS, (CHECK_BAND,)),
    _spec("S2", 0, (101,), (CHECK_BAND,)),
    _spec("S3", 0, common.LOW_BAND_IDS, (CHECK_BAND,)),
    _spec("S7", 200, common.LOW_BAND_IDS),
)}
SUPPORTED_FITS = tuple(_SPECS)


def get_spec(fit_id) -> ExtSpec:
    if fit_id not in _SPECS:
        raise ValueError(f"fit {fit_id!r} is not part of the extension; expected one of "
                         f"{SUPPORTED_FITS}")
    return _SPECS[fit_id]


def prepare(root, fit_id, month, band) -> S.PreparedFit:
    """Read and filter the rows of one (fit, band) and build its design.

    The same rules, in the same order, as ``piecevalue.sensitivity.prepare``, whose loader and
    band list stop at 800. Game sets: every selected game of the band (primary, S7), every
    selected blitz game (S2), or the games with an S3 position left after the null-clock
    exclusion (S3). Null clocks are counted over the fit's own rows. All base weights are 1.
    """
    spec = get_spec(fit_id)
    band = int(band)
    if month not in spec.months():
        raise ValueError(f"{fit_id} is not fitted for {month}")
    if band not in spec.new_bands + spec.check_bands:
        raise ValueError(f"{fit_id} is not fitted for band {band}")
    root = Path(root)
    mix = M.load_reference_mix(root)
    data = load_band(root, band, drop_null_clock=False)
    games, pos = data.games, data.positions

    if spec.cls is not None:  # S2
        games = games.loc[games["cls"].to_numpy() == spec.cls].reset_index(drop=True)
        pos = pos.loc[pos["game"].isin(games["game"]).to_numpy()]
    if fit_id == "S3":
        pos = pos.loc[S._s3_mask(pos)]
    null = pos["clock"].isna().to_numpy()
    n_null = int(null.sum())
    pos = pos.loc[~null].reset_index(drop=True)
    if fit_id == "S3":
        games = games.loc[games["game"].isin(pos["game"]).to_numpy()].reset_index(drop=True)

    game_ids = games["game"].to_numpy(dtype=np.int64)  # sorted and unique (load_band)
    p_game = pos["game"].to_numpy(dtype=np.int64)
    if not np.isin(p_game, game_ids).all():
        raise ValueError("a position has no game in the fit's game set")
    X, names = M.design_matrix(pos, class_terms=spec.class_terms, clock=spec.clock)
    indicators = {c: X[:, names.index(c)].astype(np.int8) for c in M.PATTERNS.values()}

    white = black = None
    if spec.resample_unit == "player":
        if games[["white_player", "black_player"]].isna().any(axis=None):
            raise ValueError(f"{fit_id}: a game of the band has no player number")
        white = games["white_player"].to_numpy(dtype=np.int64)
        black = games["black_player"].to_numpy(dtype=np.int64)

    describe = M.describe_band(M.BandData(
        month=month, band=band, sample=data.sample, shards=data.shards, positions=pos,
        games=games, n_null_clock=n_null, n_excluded_null_clock=n_null))
    describe["fit_id"] = fit_id
    return S.PreparedFit(
        fit_id=fit_id, month=month, band=band, names=tuple(names), X=X, y=M.response(pos),
        row_game=np.searchsorted(game_ids, p_game).astype(np.int64), game_ids=game_ids,
        game_result=games["result"].to_numpy(dtype=np.float64),
        base_weight=np.ones(len(game_ids)), white_player=white, black_player=black,
        indicators=indicators, mix=mix, n_excluded_null_clock=n_null, describe=describe)

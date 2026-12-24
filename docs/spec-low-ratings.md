# Extension specification: ratings below 800 and wider rating categories

Status: approved 22 December 2026. At approval, no game under 800 had been replayed and no model had been fitted for this extension. Every rule below is frozen from approval; a later change is recorded at the end with its date and reason.

This extends the study specified in `docs/spec.md` ("the main study"). Everything not stated here follows that document, including its definitions, filters and limits.

## 1. Purpose and standing

Produce one table of piece values over the whole rating range on Lichess, in these categories: under 400, 400-599, 600-799, 800-999, 1000-1399, 1400-1799 and 1800+.

The extension is **exploratory**. It was designed after the main study's results were known, uses one month for its new rows, and has no holdout. It therefore:

- tests no hypothesis, produces no p-value and gives no "supported" or "replicated" label;
- changes no result, label or headline of the main study, and its rows never enter that study's trend;
- is reported separately, with the words "exploratory, one month, not replicated" on every table and figure.

## 2. Categories and where each row comes from

| Category | Source | New fit |
|---|---|---|
| Under 400 | Empty by design: 400 is the lowest rating Lichess gives | None |
| 400-599 | New extraction | One |
| 600-799 | New extraction | One |
| 800-999 | The main study's result, copied from `reports/report.json` | None |
| 1000-1399 | The main study's fits for 1000-1199 and 1200-1399, combined | None |
| 1400-1799 | The main study's fits for 1400-1599 and 1600-1799, combined | None |
| 1800+ | The main study's fits for 1800-1999, 2000-2199 and 2200+, combined | None |

Boundaries follow the main study, so a player rated exactly 1000 is in 1000-1399 only.

**Combining bands.** The main study took 250,000 games from every 200-point band whatever the band's real size. The bands of a wide category are therefore averaged by their real share of eligible games, summed from `manifests/2025-09.jsonl` over the main study's 16 shards:

| Category | Shares |
|---|---|
| 1000-1399 | 1000-1199 38.8%, 1200-1399 61.2% |
| 1400-1799 | 1400-1599 48.3%, 1600-1799 51.7% |
| 1800+ | 1800-1999 59.0%, 2000-2199 28.2%, 2200+ 12.8% |

The average is taken over the fitted model coefficients (log-odds), and the values in pawns are then derived from the averaged coefficients with the main study's formulas. The same is done in each bootstrap replicate, matching replicate numbers across bands, with the shares held fixed. A wide row is thus the average material effect of its bands, not the result of refitting their games together. A replicate counts as failed for a wide row if it failed in any of its bands, and an imbalance is insufficient data for a wide row if it is so in any of its bands.

**Both players share one 200-point band** in every row, as in the main study. A wide category holds no game between, say, a 1150 and a 1250.

## 3. Data

**Month and files.** 2025-09, all 62 shards, in the main study's permutation order. Same pinned dataset revision, and each file's SHA-256 is checked against `manifests/2025-09-plan.json`. The whole month is needed because games at 400-599 are rare. The rows from 800 up rest on the main study's 16 shards of the same month.

**Selection.** The filters of `docs/spec.md` section 2 apply, except for the rating floor: both players rated 400-599, or both 600-799. Selection within a shard follows section 4 of that document (hash order, after the clock and replay filters).

- 400-599: every eligible game.
- 600-799: at most 4,033 games per shard, with no overall quota, so about 250,000 in all (at most 250,046), like each band of the main study.

**Expected size.** Shard 44 was counted on 22 December 2026 with these filters, before the clock and replay checks. The projection assumes that the other shards are similar.

| Band | Eligible in shard 44 | Blitz | Rapid | Projected sample, 62 shards |
|---|---|---|---|---|
| 400-599 | 803 | 289 | 514 | about 50,000 |
| 600-799 | 5,981 | 2,997 | 2,984 | about 250,000 (capped) |

If a band falls short, it is reported with the games it has. No other month is added without a recorded change.

**Positions and features** follow sections 5.1 to 5.4 of `docs/spec.md` unchanged.

**Storage.** The main study's `data/` is frozen and not touched. New files go under `extension/low-ratings/`: `games/`, `positions/`, `manifest.jsonl`, `replicates/` and `report.json`. `.gitignore` gets the exception `!extension/**/*.parquet`. The size check adds `extension/` to the existing total, git history included, and the sum stays under the 150 MB budget. About 6 MB is expected.

**Player index.** Both new bands store a number for each player, used only in sensitivity L3. It is the rank of the lower-cased username's SHA-256 among the band's players, assigned once after the last shard. Until then hashes stay in a git-ignored scratch file, and the games files are committed once, with the final numbers. The data are pseudonymous, not anonymous: as in the main study, the game index points to a row of the public dataset.

## 4. Model

The primary model of `docs/spec.md` section 6.1: same terms, estimator and convergence settings, and the same reference mix from `manifests/2025-09-reference-mix.json`. That mix is 24.6% rapid, while eligible games in shard 44 are 64% rapid at 400-599 and 50% at 600-799. The low rows are therefore adjusted to a mix unlike their own, which keeps the rows comparable and is stated in the write-up.

An imbalance is "insufficient data" under the main study's rule: fewer than 300 games showing it, or no White win or no Black win among them. The queen against two rooks is expected to fail this at 400-599.

## 5. Uncertainty and display

**Interval shown, in every row:** percentile 95%, from a cluster bootstrap by game with 1,000 resamples. The two new bands get new resamples, with the main study's seed scheme, band numbers 100 (400-599) and 101 (600-799), and its fit indices for the primary fit and, in L3, for S7. No seed is reused. The other rows use the committed replicates. Failures follow section 6.4 of `docs/spec.md`.

**Display rule, fixed before any new value is computed,** for the four piece values in all seven rows. "Relative half-width" is half the interval's width divided by the estimate.

| Condition | Shown as |
|---|---|
| Up to 10% | Value and interval |
| Above 10%, up to 25% | Value and interval, marked "indicative" |
| Above 25%, or interval unavailable | "Too uncertain"; the number is in the report only |
| The pawn slope's interval includes zero | The whole row is "not estimable" |

**Forecast.** At 800-999, with 250,000 games, relative half-widths are 3.9% to 4.5%. Scaled by the number of games alone, that gives about the same at 600-799 and about 9% to 10% at 400-599. The real intervals may be wider, because the pawn's own effect fell towards the bottom of the main study's range. The 400-599 row may therefore be marked "indicative".

**Imbalances** go in a second table, with intervals and no display label. They are much less precise: at 800-999 the relative half-width is already 41% for the bishop pair.

## 6. Sensitivities

For the new bands only. They change no value or label in the main table.

| Id | What | Bands | Output |
|---|---|---|---|
| L1 | Near-balanced positions only (S3 of the main study), since low-rated players may play on in lost positions more often | Both | Point values |
| L2 | Blitz only (S2) | 600-799 | Point values |
| L3 | Bootstrap by player, 200 resamples, scheme of Changes item 8 in `docs/spec.md` | Both | Interval width relative to section 5 |

The number of distinct players and the share of games of the ten most active accounts are reported for both bands, without identifying anyone.

One comparison is fixed now: each piece value at 600-799 minus the value at 800-999, with an interval from the game resamples of both bands matched by replicate number. It is reported whatever its sign, without a label.

## 7. Checks

Checks 1 to 4 pass before any new-band or wide-category value is printed.

1. **Same extraction.** Run on shard 44 for band 800-999 with the main study's cap, the extension's extractor gives the same games and positions rows as the committed files (values, not file bytes). Its eligible counts for the eight main bands match the manifest on the main study's 16 shards.
2. **Same model.** Its fit on band 800-999 reproduces the piece values in `reports/report.json` to a relative tolerance of 1e-6.
3. **Same combination.** Combining a single band with share 1 returns that band's values and intervals in `reports/report.json` to a relative tolerance of 1e-6.
4. **Main study untouched.** `data/`, `manifests/`, `reports/`, `src/piecevalue/` and `src/piecevalue_check/` have no changes, and the full test suite passes.
5. **Independent recomputation, before the write-up.** A separate script imports neither the extension's code nor `piecevalue`. From the manifest, the committed coefficients and the replicates, it recomputes the shares, combined values, intervals, differences and display labels.

**Code.** New code goes in `src/piecevalue_ext/`. It imports the main study's design matrix, estimator, derived quantities, sparse-pattern rule and resampling functions, and does not modify them. The shard query, data loader and bootstrap runner are written anew, because the originals fix the 800 floor and the eight bands. `pyproject.toml` lists the new package; `uv.lock` does not change. The size check is a new command there, and `scripts/check_month.py` is not modified.

## 8. Outputs

- `extension/low-ratings/report.json`: every number, written by one command.
- `docs/findings-low-ratings.md`: rendered from a template, every number inserted from that report. It opens with the seven-row table, then a second table of the 200-point bands from 400 to 2200+, then imbalances, sensitivities and limits.
- One figure: piece values by category with intervals, new rows visually distinct.
- In the main study's documents, only: an item under "Changes after approval" in `docs/spec.md` that points here, a layout line in the project notes, and one linking sentence in the README. Its findings do not change.

## 9. Limits to state with every result

- All limits of `docs/spec.md` section 10 apply.
- Exploratory, one month, no replication.
- 400-599 has about a fifth of the games of the other bands. It includes players held at Lichess's lowest rating, whose real strength may be lower.
- Lichess ratings are not FIDE or Chess.com ratings. A 600 on one site is not a 600 on another.
- A value in pawns is a ratio to the pawn's own effect, which was smallest in the main study's lowest band. A high queen value at low ratings means that a pawn decides little, not that a queen is stronger.

## 10. Licences

As the main study: code GPL-3.0-only, derived data CC0, documents and figures CC BY 4.0.

## 11. Disclosure

Before this specification was written, the main study's results had been read, and eligible games by band and class had been counted in shard 44. No result, material or move of a game under 800 had been read.

## Changes after approval

1. 22 December 2026, the owner's rulings on two points the text leaves open, made before any model of a new band was fitted or any wide-category value was computed. No rule above changes.
   - Ten most active accounts (section 6): the share is the number of selected games in which at least one of the band's ten accounts with the most selected games played, divided by the band's selected games. A game between two of them counts once. Ties go to the lower player number.
   - Display rule (section 5): if a piece value is zero or negative in a row that is estimable, no label is given. The report is not written, and the case goes to the owner. The program also stops if the pawn slope itself is zero or negative in such a row. That addition is not part of the ruling; it can only stop a report, never change a number or a label.
2. 22 December 2026, the owner's rulings after the fits and `extension/low-ratings/report.json` were finished and their values had been read. No rule, number or label changes.
   - Labels outside the main table (sections 5 and 8): a row of the main table keeps its display labels in the second table and in the figure. A value labelled "too uncertain" appears there with that label, without its number or a marker.
   - By-player intervals (L3): the write-up says that the shown intervals and labels are by game, and that the by-player scheme gives intervals about 1.5 to 2.0 times as wide, largely by construction: its product weights have about three times the variance of the game weights. It claims neither that the shown intervals are robust to recurring players nor that they are too narrow.
   - Near-balanced positions (L1): the main study's S3 results for 2025-09 may be shown beside L1. The write-up states that this comparison was chosen after the values were seen.
   - The program's extra stop in item 1, for a pawn slope of zero or less in an estimable row, is confirmed. It was not triggered.
   - Disclosure: a review after the report was built made computations that are not in the report: refits of the three lowest rows; values at the new bands' own class and phase mix; differences between 400-599 and 600-799; the share of near-balanced and of lopsided positions; the length of games without a position; the spread of the pawn and queen slopes across replicates; a simulation of the by-player scheme with random outcomes on the real player pairings; and a comparison of L1 with the main study's S3. Apart from the S3 comparison ruled on above, the write-up quotes none of their numbers. No rule, code or result was changed because of them.

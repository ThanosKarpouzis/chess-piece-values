# Study specification

Status: approved 20 December 2026, with the rulings in section 12. Every rule below is frozen from approval, before any game is replayed. A change after approval is recorded in "Changes after approval" at the end, with its date and reason, and never applied quietly. Points that need an explicit ruling at approval are listed in section 12.

"The plan" in sections 6, 7 and 12 is the author's unpublished project plan, written before this specification, and "the check plan" in Changes items 13 and 14 is the unpublished plan for the independent check. Neither is in this repository. The study's rules are stated in full here, and this specification is the only binding text for them; the checker's own choices and tolerances are in `src/piecevalue_check/` and `reports/check.json`.

Numbers about the data source come from a probe of shards 0 and 1 of 2025-09, made before this specification (not part of this repository, see Changes item 19).

## 1. Question and hypotheses

Does the practical value of chess material differ by player rating? The study estimates, per rating band, how a material difference that has persisted in a position relates to the game result, with a control for the rating difference between the players.

What is estimated is a **practical conversion value**: how well players in a band turn a material edge that has survived four plies into points, including whatever positional edge came with it. It is not an intrinsic worth of the pieces. Tables and figures use that term, so the comparison with the textbook 1/3/3/5/9 is not overread.

- **H1b (relative values).** Pawn-normalised conversion values of the knight, bishop, rook and queen differ across rating bands.
- **H2 (imbalances).** The conversion values of the bishop pair, the exchange, two minor pieces against a rook, and the queen against two rooks differ across rating bands.
- **H1a (absolute scale), by-product only.** The log-odds of the result per pawn rises with rating. It is reported, but the study does not set out to establish it.

H1b and H2 are the study's hypotheses. The refutation rule in section 7 is fixed before any data are read.

## 2. Data source and game filters

Source: Hugging Face dataset `Lichess/standard-chess-games` (Lichess open database, CC0), parquet, one directory per month. Downloads are pinned to a dataset revision: commit `de4e636e`, the revision seen by the probe, unless Phase 2 finds a newer one, in which case the revision used is recorded in the manifest before the first chunk.

A game is **eligible** when all of the following hold. The first five are the filters measured in the probe.

| Filter | Rule |
|---|---|
| Rated | `WhiteRatingDiff` is not null |
| Termination | `Termination = 'Normal'` (mate, resignation, draw by agreement or rule; excludes time forfeit, abandonment and rules infractions) |
| Result | `Result` is `1-0`, `0-1` or `1/2-1/2` |
| Time control | `TimeControl` parses as `base+increment`; estimated duration d = base + 40 × increment; blitz if 179 ≤ d ≤ 478 s, rapid if 479 ≤ d ≤ 1,498 s; bullet, classical and correspondence are excluded |
| Band | both `WhiteElo` and `BlackElo` fall in the same band (section 3); a player under 800 excludes the game |
| No bots | neither `WhiteTitle` nor `BlackTitle` is `BOT` (Phase 2 confirms the columns exist; if they do not, this is recorded as a deviation) |
| Clock | the movetext contains `[%clk ...]` comments (99.7% of games in the probe) |
| Replay | the movetext replays legally with python-chess |

The game key is the Lichess game id, taken from `Site` (`https://lichess.org/<id>`).

For every shard the manifest records, per band × class, the number of games removed by each filter, including the number of time forfeits, which come free from the header columns.

Excluding time forfeits removes about a third of normally rated games (464,052 of 1,404,031 in shard 0 ended on time). It selects on the outcome, and forfeit rates differ by time control and so by band. The filter stays, and sensitivity S5 (section 6.3) measures its effect.

## 3. Rating bands and quotas

Eight bands on the players' Lichess ratings at the start of the game: 800-999, 1000-1199, 1200-1399, 1400-1599, 1600-1799, 1800-1999, 2000-2199 and 2200+ (open-ended). Both players must be in the same band.

Quota: **250,000 eligible games per band** for the main month, 2,000,000 in total. Blitz and rapid count toward the quota in the proportions they occur. In probe shard 0 blitz is 62% of eligible games at 800-999 and 91% at 2200+, so the class mix differs by band; section 6.1 handles this by fitting class-specific material slopes.

Each band's position on the rating scale, used in the trend (section 6.2), is the mean of both players' ratings over the band's selected games, computed from the data rather than set by hand. This matters for the open 2200+ band.

## 4. Months, shard order and sampling

| Role | Month | Notes |
|---|---|---|
| Main | 2025-09 | 62 shards of about 1 GB, about 1.40 million games each; the latest month on Hugging Face |
| Holdout | 2024-09 | One year earlier; 372 shards of about 170 MB (checked in Phase 2) |

Read route: each shard is downloaded whole over https to scratch, read locally with DuckDB, replayed with python-chess, and deleted. Peak scratch is one shard plus output, under 2 GB.

**Shard order.** Shards are processed in a fixed pseudo-random permutation of their indices, drawn with `numpy.random.default_rng(seed)` where the seed is the month as an integer (`202509`, `202409`). The permutation is written to the manifest before the first chunk. The manifest also records each shard's first and last `UTCDate` and `UTCTime`, to confirm how shards map to dates.

**Per-shard cap.** Each shard contributes at most c = 15,625 games per band (250,000 / 16). So the quota needs at least 16 shards, every band is drawn from the same shards, and no band comes from only one or two days of the month. In the probe the smallest per-shard yields were 19,265 (2200+) and 21,825 (800-999) eligible games before the bot, clock and replay filters, so the cap leaves a margin. If a shard yields fewer than c games for a band, that band takes fewer from that shard, and processing continues with further shards in permutation order until every band reaches its quota. A band that has reached its quota is skipped in later shards.

**Selection within a shard.** For each band, eligible games are ordered by a hash of the game id (the first 8 bytes of SHA-256 of the id, as an unsigned integer) and taken in that order until c games pass the clock and replay filters. This is random with respect to time of day, and deterministic, so rerunning a chunk gives the same games and the selected game ids can be regenerated from the manifest.

**Holdout.** The same rules, quotas and cap apply to 2024-09. If a holdout band cannot reach its quota within the month, it is reported with the games it has (see section 7 for the effect on the tests).

## 5. Positions and features

### 5.1 Material signature

At each ply t (the position after t half-moves), the signature is the count of pawns, knights, bishops, rooks and queens for each side, plus each side's bishop-pair flag: two or more bishops with at least one on a light square and one on a dark square. Kings are not counted. Promoted pieces count as the piece they became, and a position is flagged as **promoted** if either side has more than the starting number of any piece type or has ever promoted in the game.

### 5.2 Persistence rule

A position at ply t is a **candidate** when:

1. the signature at plies t-4, t-3, t-2, t-1 and t is identical (no capture or promotion in the last 4 plies);
2. the side to move at ply t is not in check;
3. t ≥ 16, so that opening pawn sacrifices and early trades still in progress are excluded;
4. the game does not end at ply t (a later move exists).

### 5.3 Positions per game

- An **imbalanced candidate** is a candidate in which any of the ten piece counts, or the bishop-pair flags, differ between the sides.
- From each game, at most **2 imbalanced positions** are chosen. The first is drawn uniformly from the game's imbalanced candidates; the second uniformly from those at least **12 plies** from the first. If none remain, the game gives one; a game with no imbalanced candidates gives none.
- The **anchor**: in games whose hash (section 4) is divisible by 4, one balanced position is added: the first candidate in which every count and both bishop-pair flags are equal, and which is at least 12 plies from each chosen imbalanced position. If there is none, the game gives no anchor. Anchors pin down the intercept and the covariates at zero material difference.
- Random draws use `numpy.random.default_rng` seeded with the game hash, so they are reproducible.

### 5.4 Feature definitions

All differences are White minus Black. The result y is White's score: 1, 0.5 or 0.

| Feature | Definition |
|---|---|
| dP, dN, dB, dR, dQ | Difference in counts of each piece |
| BP | Bishop pair: +1 if only White has it, -1 if only Black, else 0 |
| EXCH | Exchange: +1 if dQ = 0, dR = +1 and dN + dB = -1; -1 for the mirror; else 0 |
| MvR | Two minors against a rook: +1 if dQ = 0, dR = -1 and dN + dB = +2; -1 for the mirror; else 0 |
| QvRR | Queen against two rooks: +1 if dQ = +1, dR = -2 and dN + dB = 0; -1 for the mirror; else 0 |
| dRating | (WhiteElo - BlackElo) / 100, continuous |
| STM | 1 if White is to move, else 0 |
| Phase | Non-pawn material of both sides together, with N = B = 3, R = 5, Q = 9 (62 at the start): heavy above 40, middle 21-40, light 20 or less |
| Class | 1 if rapid, 0 if blitz |
| Clock | ln((tW + 1) / (tB + 1)), clipped to [-3, 3], where tW and tB are each side's remaining seconds from its most recent `[%clk]` comment at or before ply t; before a side's first move, its first `[%clk]` value is used (this is correct for berserked arena games) |
| Net | Conventional net material, dP + 3·dN + 3·dB + 5·dR + 9·dQ; used only to define the near-balanced subset in S3 |

The imbalance indicators are defined on the non-pawn pattern only, so pawns are free. They are mutually exclusive. Because the piece-count differences are also in the model, each indicator's coefficient γ is the imbalance's departure from the sum of its pieces' values.

### 5.5 Stored data

Only the columns the models need are committed, to keep within the data budget (section 9).

- **Games table** per chunk: game index (shard and row in one integer), band, class, rating difference, result, number of plies, and, for the 2200+ band only, a per-month integer index for each player (assigned in order of first appearance; it is used only for the by-player bootstrap S7). Game ids, the selection hash and player names are not committed; they are regenerated from the manifest and the deterministic selection when needed. (Superseded for the player index and for re-identification by Changes item 2. The test fixture is the one place where game ids are committed.)
- **Positions table** per chunk: game index, ply, plies to the end of the game, dP, dN, dB, dR, dQ, BP, phase bin, side to move, Clock rounded to 0.025, promoted flag and anchor flag.
- **Counts table**: positions aggregated by band × class × phase × side to move × (dP, dN, dB, dR, dQ, BP) × rating-difference bin (25 points) × clock bin (five bins: below -1, -1 to -0.25, -0.25 to 0.25, 0.25 to 1, above 1) × result. It is published as derived data, used for checks, and is the fallback in section 9. Its size is measured on the first chunk in Phase 2. The primary model is fitted on the position rows, so rating difference stays continuous.

Parquet with zstd compression, one file per chunk: `data/positions/<month>/shard-NNNNN.parquet` and `data/games/<month>/shard-NNNNN.parquet`.

## 6. Model

### 6.1 Per band (primary)

A fractional logit: a binomial GLM with a logit link on y ∈ {0, 0.5, 1}, so draws count as half, estimated by quasi-likelihood. For band b, with d = (dP, dN, dB, dR, dQ):

logit E[y] = α + Σk βk·dk + Σk βk^R·(Class·dk) + Σk βk^M·(Mid·dk) + Σk βk^L·(Light·dk) + γBP·BP + γEX·EXCH + γMR·MvR + γQR·QvRR + θ1·dRating + θ2·STM + θ3·Mid + θ4·Light + θ5·Class + θ6·Clock

where Mid and Light are the phase indicators. Each piece term has its own slope by time-control class and by phase, so a difference in class or phase mix between bands cannot appear as a rating trend.

**Reference mix.** Values are reported at one fixed mix of class and phase, the same for every band: wR, wM and wL are the shares of rapid, middle-phase and light-phase positions over all selected positions of the main month, all bands together. They are computed once at the end of main-month extraction, written to the manifest, and used unchanged for the holdout. The reference slope of piece k is Bk = βk + wR·βk^R + wM·βk^M + wL·βk^L.

Quantities reported per band:

- **Piece values (H1b):** vk = Bk / BP for k = N, B, R, Q.
- **Imbalance values (H2)**, the total value of each imbalance at the reference mix with pawns level:
  - bishop pair: γBP / BP;
  - exchange: (BR - (BN + BB)/2 + γEX) / BP;
  - two minors against a rook: (BN + BB - BR + γMR) / BP;
  - queen against two rooks: (BQ - 2·BR + γQR) / BP.
- **Secondary:** the departures from additivity γ/BP; minor-normalised ratios BB/BN, BR/BN and BQ/BN, which separate a change in the pawn's value (the numeraire) from a change among the pieces; BP itself (H1a); every coefficient in log-odds.
- The draw rate, positions, games, class split, phase split and the number of positions showing each imbalance.

**Sparse patterns.** An imbalance's per-band value is reported as "insufficient data", and left out of test B (section 7), if fewer than 300 games in that band show the pattern or if those games do not include both a White win and a Black win.

### 6.2 Trend across bands

The trend in each quantity q is the slope of q on m = (band rating - 1500) / 1000, where band rating is the data-derived mean rating of section 3. It is estimated by weighted least squares over the eight per-band estimates, with weights equal to the inverse of each band's bootstrap variance of q. The same weights are used in every bootstrap replicate, so the slope's interval comes from the per-band replicates and no pooled model needs refitting. Bands reported as "insufficient data" for q are left out of its trend.

This slope is the study's reading of the plan's "pooled interaction": the change across bands in the pawn-normalised quantity, not in the raw log-odds coefficient, since a raw coefficient trend would pass on H1a alone.

### 6.3 Sensitivities (frozen, reported, not part of the primary rule except as the robustness condition in section 7)

| Id | Sensitivity | Bootstrap resamples |
|---|---|---|
| S1 | Ordered logit (loss < draw < win) per band with the same terms | 200 |
| S2 | Blitz games only, without the class terms | 200 |
| S3 | Near-balanced positions only: \|Net\| ≤ 3 and no promoted pieces, which removes lopsided late positions where low bands play on and high bands resign | 200 |
| S4 | Primary model without Clock, since remaining time is partly a consequence of the material situation | 200 |
| S5 | Time forfeits included: in the first two shards of the permutation, time-forfeit games are also selected (same cap and hash order, as a separate sample), and the model is fitted on those shards with and without them | 200 |
| S6 | 2200+ restricted to \|WhiteElo - BlackElo\| < 200, matching the range of the other bands | 200 |
| S7 | 2200+ with a by-player bootstrap (resampling players), since the band takes about 81% of eligible games per shard and prolific players recur | 200 |
| S8 | Separate blitz and rapid fits for each band with at least 50,000 games in that class | 200 |

### 6.4 Uncertainty

Cluster bootstrap by game: 1,000 resamples of games with replacement within each band for the primary fits of each month, refitting the full model on each. Resamples are drawn as game-level frequency weights rather than copied rows. Percentile 95% intervals for every reported number, including the derived values, imbalance totals and slopes. Seeds are fixed and recorded, as are library versions and the GLM convergence settings (IRLS, tolerance 1e-8, at most 100 iterations).

Resamples that fail to converge are counted and reported for each quantity, never dropped silently. If more than 1% of a quantity's resamples fail, its interval is reported as unavailable.

Resamples are computed in batches by band on 4 processes and written to disk, so a reclaimed machine loses at most one batch.

## 7. Refutation rule (frozen before any data)

From the plan, unchanged in substance: H1b and H2 are **not supported** if the pooled interaction intervals include zero **and** no pawn-normalised value moves more than 0.25 pawns between 1000-1199 and 2000-2199.

The plan names pawn-normalised piece values; this specification applies the same rule to the four imbalance values of section 6.1, which are also in pawns, because H2 is about them.

Made operational, for each of the eight tested quantities (vN, vB, vR, vQ for H1b; the four imbalance values for H2):

1. **Test A** passes if the 95% bootstrap interval of the quantity's trend slope (section 6.2) excludes zero. Multiplicity: within each hypothesis, the four test-A p-values (each the two-sided bootstrap p-value of the slope, twice the smaller share of replicates on either side of zero) are Holm-adjusted, and test A passes only if the adjusted p-value is below 0.05.
2. **Test B** passes if the per-band estimate at 2000-2199 minus the estimate at 1000-1199 is larger than 0.25 pawns in absolute value **and** the 95% bootstrap interval of that difference excludes zero. The interval condition is an addition to the plan's wording, so that a point estimate alone cannot pass.
3. A quantity shows a rating effect if test A or test B passes. Its sign is the sign of the slope (A) or of the difference (B). Each quantity with an effect carries one of two frozen labels: **materially supported** if test B passes, otherwise **statistically supported**.
4. **Hypothesis status.** H1b is supported if at least one of vN, vB, vR, vQ shows a rating effect; H2 if at least one of the four imbalance values does. Otherwise the hypothesis is not supported.
5. **Replication.** The same tests are run on the holdout month. A quantity's rating effect is replicated only if the **same test** passes in both months **with the same sign**. If 1000-1199 or 2000-2199 in the holdout has fewer than half its quota, or a quantity is "insufficient data" there, test B is not run for the holdout and only test A can replicate; the report says so.
6. **Headline wording**, frozen, for each hypothesis: "supported and replicated" (at least one quantity replicated); "supported in the main month, not replicated" (at least one quantity shows an effect in the main month, none replicates); "not supported".
7. **Robustness label.** A replicated effect is described as robust only if its sign is the same in S2 (blitz only) and S3 (near-balanced positions). Otherwise the write-up reports it with the sensitivity that reverses or removes it.
8. When an H1b quantity passes, the write-up states whether the minor-normalised ratios move too, or whether the change is in the pawn's value alone, so a numeraire shift is not presented as a change in the pieces' relative values.

## 8. Reporting

- `reports/report.json` is produced by one command from the committed data, and holds every number used in written results. Prose never computes a number.
- Primary results pool blitz and rapid, with class-specific material slopes and values at the reference mix. Per-class fits (S8) are reported where the class has at least 50,000 games in a band; rapid at 2200+ is expected to fall short (1,733 rapid games in the band in probe shard 0).
- Figures: pawn-normalised piece values by band with intervals, imbalance values by band, draw rate by band, and main versus holdout.
- Tables and figures say "practical conversion value", and the limits in section 10 appear in every written result.

## 9. Budget and procedure

From the probe, with the cap in section 4. Figures marked (est.) are estimates, measured in Phase 2.

| Item | Estimate |
|---|---|
| Shards per month | at least 16 (cap), about 16 to 18 expected |
| Download per month | about 17 GB, one shard at a time, about 35 s each |
| Replay per chunk | about 125,000 games while all bands are open: about 75 s with `read_game` on 4 cores, 35 s with the SAN path, plus feature work (est.) |
| Extraction per month | under 45 minutes, inside one background command (est.) |
| S5 extra replay | time forfeits in two shards, about 250,000 games, under 5 minutes (est.) |
| Peak scratch | under 2 GB |
| Position rows | about 2.25 per game, about 4.5 million per month |
| Committed data | positions about 35 to 50 MB per month and games about 5 to 10 MB per month with the minimal columns of section 5.5 (est.); main plus holdout is close to the 100 MB limit |
| Bootstrap | 1,000 resamples × 8 bands per month for the primary fits, 200 per sensitivity; several hours of compute in total, split into resumable batches across background commands. One fit is timed in Phase 2 and the estimate fixed then. |

**Data budget rule.** Committed data stays under 100 MB. If the first-chunk measurement projects main plus holdout above 90 MB, the main month's position rows are committed in full and the holdout is committed as its counts table, and the holdout fit uses the 25-point rating-difference bin instead of the continuous value, which is recorded as a deviation. If even that exceeds the budget, both months are committed as counts tables only.

**Chunk procedure.** One shard is one chunk and one idempotent unit: download, filter, select, replay, write the games and positions files, append one manifest line (month, shard, dataset revision, date range, per-band games taken, games removed by each filter, positions, row counts, code commit, seeds, library versions), delete the shard, commit and push. A rerun of a chunk whose manifest line exists is skipped; a chunk without one is redone from scratch.

## 10. Limits

- Observational data. A material imbalance usually arises from a mistake, so the side ahead is often also better placed in other ways. The controls reduce this; they do not remove it. The estimates are practical conversion values, not intrinsic piece values.
- The persistence rule favours quiet positions.
- Time-forfeit games are excluded from the primary sample, so the results describe games decided on the board or by agreement (S5 measures the effect).
- Resignation habits differ by rating: low bands play on in lost positions more often (S3 measures the effect).
- Ratings are noisy, more so for provisional ratings, which are commoner in low bands. The rating-difference control is linear and no measurement-error correction is applied.
- The 2200+ band is open-ended and draws on fewer players, so its games are less independent (S6 and S7 measure the effect).
- Lichess ratings differ from FIDE ratings and from other sites.
- One main month and one holdout month.

## 11. Licences

Code GPL-3.0. Derived data (positions, games and counts tables) CC0. Reports and figures CC BY 4.0.

## 12. Rulings given at approval (20 December 2026)

All four were accepted as proposed: (1) Holm within each hypothesis as part of the primary rule, with the two labels, now in section 7; (2) test B's interval condition; (3) H2 tested on total imbalance values; (4) CC BY 4.0 for reports and figures. The text of the requests follows for the record.


1. **Multiplicity and effect size in test A.** Without a correction, four 95% tests per hypothesis pass by chance about 18% of the time under no effect, and with 2 million games a trend of a few hundredths of a pawn passes test A. Proposed, which tightens the plan's rule: (a) Holm adjustment across each hypothesis's four test-A results, as part of the primary rule; (b) two frozen labels for a supported quantity: "statistically supported" (passes the rule in section 7) and "materially supported" (passes test B, so a change of more than 0.25 pawns with its interval excluding zero). The alternative is to keep the plan's rule unadjusted and report Holm as secondary.
2. **Test B's interval condition** (section 7, item 2), an addition to the plan's wording.
3. **The H2 test quantity**: total imbalance values at the reference mix with pawns level, rather than departures from additivity (section 6.1).
4. **Report licence**: CC BY 4.0.

## Changes after approval

1. 20 December 2026, Phase 2 checks the specification left open (no rule changes):
   - Dataset revision: the latest is still commit `de4e636eddf568a9394cc01fb0b9e1da04a6babf` (last modified 16 October 2025). Every download is pinned to it.
   - 2024-09 has 372 shards (63.4 GB, about 170 MB each), not 62. The per-shard cap of section 4 is unchanged, so at least 16 shards are still needed; with smaller shards the cap will often not be reached and more shards are read.
   - `WhiteTitle` and `BlackTitle` exist, so the bot filter applies as written.
   - The 2025-09 permutation (seed 202509) starts 44, 19, 41, 10, 4.
2. 20 December 2026, details fixed in Phase 2 while building the extractor:
   - Player index (section 5.5, 2200+ only): the first 8 bytes of SHA-256 of the lower-cased username, as a signed 64-bit integer, instead of an index in order of first appearance. Reason: an order-of-appearance index needs a name table kept across chunks and sessions, which the chunk procedure cannot hold without committing names. The by-player bootstrap (S7) only needs a stable identifier, so its result is unaffected.
   - Filter counts (section 2): the rated, result, time-control and band filters are counted per shard, because a game that fails them has no band or class. Termination (with time forfeits), bots and every later filter are counted per band × class.
   - Selection hash (section 4): the first 8 bytes of SHA-256 of the ASCII game id, read big-endian.
   - Promoted flag (section 5.1): set at ply t if a promotion happened at or before ply t, or either side has more than the starting number of a piece type. A promotion later in the game does not flag earlier positions.
   - Rating difference is stored as the integer WhiteElo - BlackElo; dRating = rating_diff / 100 is derived at fit time.
   - Site check (section 2): a game whose `Site` is not `https://lichess.org/` followed by 8 letters or digits has no valid game id and is removed, counted as `invalid_site` per band × class. Zero such games were found in the first shard.
   - Replay failures (section 2): a movetext longer than 100,000 characters counts as a replay failure. An error during replay other than an illegal or unparsable move counts as a replay failure and is also tallied separately; if such errors exceed the larger of 3 games and 0.1% of the games examined in a band, the chunk aborts, so a code fault cannot pass as bad input.
   - S5 (section 6.3): the time-forfeit sample is drawn in the first two shards of each month's permutation, the holdout included, following section 4's "same rules" for the holdout.
   - Integrity: every shard's SHA-256 is checked against the dataset's published digest for the pinned revision before it is read, and recorded in the manifest.
   - Re-identification (section 5.5): the 2200+ player index is a pseudonym, not anonymisation. Anyone can hash the public list of usernames, and the game index identifies the row of the pinned public dataset. Both point to public CC0 data only.
   - Clock (section 5.4): if a side's latest move before ply t carries no `[%clk]` value, Clock is missing for that position rather than falling back to an earlier comment. In the first shard no game had clocks on only some moves (0 of 20,000 checked), and games with no clock are removed by the clock filter, so this affects no selected position.
   - Rating difference is stored as a 32-bit integer, so an extreme rating in the open 2200+ band cannot overflow the column.
3. 20 December 2026, first-chunk measurements (shard 44 of 2025-09; all figures from `docs/phase2-measurements.json`, written by `scripts/measure_chunk.py`):
   - About 1.56 positions per selected game, below the 2.25 estimated in section 9; about 14% of selected games give no position and still count toward the quota (section 4).
   - Chunk time 72 s for 125,000 games with every band open (replay 67 s on 4 processes), plus about 35 s download.
   - Projected committed data: 42.2 MB of games and positions rows per month, and at most 3.1 MB per month of counts. Main plus holdout with full rows comes to 90.6 MB before the S5 files, above the 90 MB threshold. Stronger zstd settings save about 5% and do not change this. **The data budget rule of section 9 therefore applies as written:** the main month's rows are committed in full, the holdout is committed as its counts table, and the holdout fit uses the 25-point rating-difference bin, which is reported as a deviation.
   - One primary GLM fit on a band of full-quota size (about 390,000 positions, 31 columns) takes about 2.8 s and converges in 9 IRLS iterations. The bootstrap upper bound is about 4.1 hours per month on 4 processes, about 8.2 hours for both months, inside the "several hours" of section 9.
4. 20 December 2026, after the phase-gate review of Phase 2:
   - Each manifest line records, per band × class, the sum of both players' ratings and the number of selected games, so the band rating of sections 3 and 6.2 comes from committed data. Shard 44 was re-extracted with this code; the earlier files remain in git history (about 5 MB, counted against the budget).
   - Games and positions files are written sorted by game index (positions by game, then ply). Selection is unchanged, still in hash order, and so is the file content apart from row order.
   - Rows of the holdout month are written under `data/local/`, which git ignores; its counts table is written under `data/counts/` as before.
   - Re-measured on the sorted shard 44 files (`docs/phase2-measurements.json`): 35.5 MB of rows per month. Main plus holdout with full rows, counts tables and S5 files comes to 84.6 MB, under the 90 MB threshold, where item 3's 90.6 MB had left out S5. The holdout's 372 smaller shards are not yet measured. **Pending the owner's ruling:** whether this re-measurement replaces item 3's application of the budget rule, so that the holdout is committed as rows and fitted exactly as the main month. Until that ruling, item 3 stands.
   - The phase-gate review also found that under item 3 the holdout counts table cannot support the cluster bootstrap by game (section 6.4), the continuous Clock control, or S3. Sections 6.4 and 7.5 then conflict with section 9's fallback, and the ruling above settles it.
5. 20 December 2026, the owner's ruling on item 4: the re-measurement replaces item 3's application of the budget rule. The holdout is committed as rows and fitted exactly as the main month, so sections 6.4 and 7.5 apply to both months unchanged and the conflict noted in item 4 is gone. `ROWS_COMMITTED` now lists 2024-09 as committed. The size is re-checked after the first holdout shard. If the projected total (rows, counts tables and S5 files of both months) then exceeds the 90 MB threshold, section 9's rule applies as written.
6. 20 December 2026, Phase 3 (extraction):
   - The holdout size was re-checked after its first shard (2024-09 shard 236), as item 5 requires. The projection is in `docs/phase3-holdout-budget.json`, written by `scripts/measure_chunk.py --main-month 2025-09`. It counts the main month's actual bytes, the `data/` blobs left in git history (item 4) and both combined counts tables. The projected total was under the 90 MB threshold, so the holdout is committed as rows.
   - The reference mix (section 6.1) is written to its own manifest file, `manifests/2025-09-reference-mix.json`, by `python -m piecevalue.counts reference`. The command reads the committed main-sample rows of 2025-09 (S5 files excluded), checks them against the manifest and the counts tables, and refuses a dirty tree or an incomplete month. The holdout uses this file unchanged.
   - The exit test is `scripts/check_month.py`, which writes `docs/phase3-check-<month>.json`. Its size check gates on the repository total, including `data/` in git history.
7. 20 December 2026, the owner's rulings after the Phase 3 gate review, made before any model was fitted:
   - Data budget: bootstrap replicate coefficients are committed as float32 parquet, written once and never rewritten, and count against the 100 MB budget. The committed `data/` is frozen: no shard is re-extracted and no counts table is rebuilt without a new recorded ruling, since every rewrite adds permanent git history.
   - S5 (section 6.3): the pooled fit weights each game by the inverse of its sample's selection fraction per band × class × sample (normal or time forfeit), computed from each S5 shard's manifest counts of eligible and selected games. S5 is reported for the main month only. The holdout's two S5 shards both fall on 20 September 2024 and give too few games for the rare patterns, so its S5 files are kept as data but not fitted. This replaces item 2's "the holdout included" for reporting; the sample was still drawn as item 2 says. S5 is not part of section 7, so the refutation rule is unchanged.
   - Sparse patterns inside sensitivities: section 6.1's rule (at least 300 games showing the pattern, including a White win and a Black win) applies within every sensitivity fit, on that fit's own data.
   - Robustness label (section 7.7): a replicated effect is described as robust if the statistic that passed (the slope for test A, the 2000-2199 minus 1000-1199 difference for test B) has the same sign in the main month's S2 and S3 fits. If that statistic cannot be computed in S2 or S3 (insufficient data), the label is "robustness not assessable", and the write-up says which sensitivity lacks the data.
   - Disclosure: during the Phase 3 gate review, to check that shards were homogeneous, raw outcomes were read: draw rates, and the mean score of the side one pawn up with all other differences zero, per band, shard and month. No model was fitted and no trend, piece value or imbalance value was computed. No rule was changed because of what was seen. This is also stated in the write-up's specification record.
8. 20 December 2026, method details fixed at the start of Phase 4, before any model is fitted. Confirmed by the owner as written, 20 December 2026, before any fit.
   - S7 resampling scheme (section 6.3). For each month, the 2200+ band's players are the distinct values of `white_player` and `black_player` over its selected games, N in all. A replicate draws N players with replacement (multinomial, equal probabilities), so player i gets a count c_i. A game between players i and j gets the frequency weight c_i · c_j (product), and every position of the game carries that weight. A game with a weight of zero leaves the fit. The product keeps a game only if both of its players were drawn. It is the standard pigeonhole bootstrap for two crossed factors, and the most conservative of the three options: a sum or a mean of the two counts keeps games whose players were not both drawn, so the dependence between them is understated. The full primary model is refitted on each of 200 replicates, with the convergence rule of section 6.4. S7 reports every 2200+ quantity of section 6.1 with its percentile interval, the ratio of its interval width to the primary interval's, and each tested quantity's trend slope (section 6.2) recomputed with the 2200+ replicates replaced by the S7 replicates, matched by replicate number, with the other bands' first 200 primary replicates and the primary weights. Both months are fitted. S7 does not enter section 7.
   - Per-shard pawn-slope diagnostic. Its purpose is to show whether a band's shards, drawn over different days, agree on the pawn's value before the per-band numbers are read. For each month and band, the band's games are split into shard groups: shards taken in permutation order, each group closed once it holds at least 5,000 of the band's games, and a short last group merged into the one before it. In the main month every shard is its own group (15,625 games per band). The primary model of section 6.1 is fitted on each group, and the reference pawn slope B_P = β_P + wR·β_P^R + wM·β_P^M + wL·β_P^L is recorded with its standard error from the cluster-robust covariance (clusters are games). Reported per band and month: each group's B_P with its error and date range, Cochran's Q = Σ (B_P,g - B̄)² / se_g² with B̄ the inverse-variance mean, its degrees of freedom and p-value, and I². For the holdout only, the difference between B_P from the groups within the first 16 shards of the permutation and from the later groups, with its z-score. A group whose fit fails to converge is reported as failed and left out of Q. The diagnostic is descriptive. It changes no test, interval or label in sections 6 and 7. A band with p < 0.01 is named in the report and in the write-up's limits.
   - Reference mix for both months (section 6.1; Changes item 6). Every fit of either month, including the sensitivities, reads wR, wM and wL from the one path `manifests/2025-09-reference-mix.json`. It refuses to run if the file is missing, if its `month` is not 2025-09 or its `role` is not `main`, or if it was written from a dirty tree or an incomplete month. The values used are copied into `reports/report.json` with the file's SHA-256.
9. 20 December 2026, the owner's rulings during the Phase 4 build:
   - Fits without class terms (S2 blitz only; S8 per class) use the reference slope Bk = βk + wM·βk^M + wL·βk^L, with wM and wL unchanged from the reference-mix file and no wR term. Their values are labelled "at Class = c, reference phase mix". The phase shares are not re-based to the subset, so every fit uses one fixed mix.
   - Draw rate (section 6.1): the headline figure is over all selected games of the band, including games that gave no position, because they count toward the quota. The rate over games with at least one position is reported beside it, and both are labelled.
   - Disclosure: while the model code was being checked, after item 8 was confirmed, derived quantities from one fit of the 2200+ band on a single 2025-09 shard were printed once. No rule was changed because of what was seen, and all later checks before the full fits use synthetic data or compare code paths only. This is also stated in the write-up's specification record.
10. 20 December 2026, the owner's rulings on rule details that sections 6.2 and 7 leave open, confirmed before any primary or sensitivity bootstrap was run and before any result was read:
    - Sparse patterns: "insufficient data" is decided once per fit, month and band, on the full-data fit, and applies to all of its bootstrap replicates.
    - Trend bands (6.2): only bands reported as insufficient data, or whose point estimate is missing or not finite, are left out. A band whose interval is unavailable stays in. A slope replicate fails if any band used fails in that replicate, and section 6.4's 1% rule then applies to the slope's replicates. Weights use the bootstrap variance with ddof = 1. A slope is computed only from at least 3 usable bands.
    - Test A (7.1): it passes only if the Holm-adjusted p-value is below 0.05 and the slope's 95% interval excludes zero. A quantity whose slope is unavailable enters the Holm adjustment with p = 1 and cannot pass.
    - Conflicting signs (7.3): if tests A and B both pass with opposite signs, the report flags a conflict and shows the slope's sign. Replication and robustness use each test's own sign.
    - Robustness (7.7, item 7): signs of point statistics are compared, using each sensitivity's own data, weights and sparse statuses. A statistic cannot be computed in S2 or S3 if a band it needs is missing, insufficient, or has no finite point estimate; an unavailable interval does not prevent it. If one sensitivity reverses or removes the effect, the label is "not robust", whatever the other shows. Otherwise, if one cannot be computed, the label is "robustness not assessable". If both tests replicated, the worse label applies (not robust, then not assessable, then robust).
    - Minor-normalised ratios (7.8): a ratio moves only if its trend passes test A, with Holm adjustment across the three ratios. The band 2000-2199 minus band 1000-1199 differences of the ratios are reported with intervals, descriptively.
    - S8-blitz: in every band of both months blitz has at least 50,000 games, so S8-blitz is the same fit as S2 (identical data and terms). No S8-blitz replicates are run. The report shows S2's results under S8-blitz and says so.

11. 21 December 2026, the owner's ruling on the data budget: the budget for committed data is raised from 100 MB to 150 MB for this project, git history included, measured as before (`scripts/check_month.py`, files under `data/` and their history). At the end of the model phase the total was 95.0 MB. The data freeze of item 7 still holds. `scripts/measure_chunk.py` keeps its 100 MB figure, because it records the extraction-time rule of section 9 that was applied in items 3 to 5.

12. 21 December 2026, disclosure recorded at the owner's request:
   - Disclosure: during the Phase 4 gate review, after every bootstrap had run and `reports/report.json` had been built, the key structure of `reports/report.json` was printed. Its `ratios_item8` field has keys for both months, and those keys exist only when an H1b quantity shows an effect. So it became known that at least one H1b quantity shows an effect in each month. No value, sign, quantity name or label was read. All rules and code had been frozen before this, and nothing was changed because of it.

13. 21 December 2026, the check phase (owner's approval of the check plan, before any check was run). An independent checker recomputes `reports/report.json` from the committed data and writes `reports/check.json`. Besides checking `replication`, it writes a descriptive `holdout_comparison` block. For each of the eight tested quantities, the block gives the main and holdout trend slopes, and whether test A and test B agree between the months in pass and sign. It has no per-band difference intervals and no overlap or "excludes zero" flags, so it adds no test and no label. It is check output, not report output, and written results do not quote it: every number in them still comes from `reports/report.json` (section 8).

14. 21 December 2026, disclosure recorded at the owner's request:
   - Disclosure: while the check plan was written and reviewed, the key structure of `reports/report.json` was printed. Two things followed from it:
     - `robustness` has keys for seven of the eight tested quantities, and `by_test` for the bishop-pair imbalance contains "A". This implies which quantities have a replicated effect, and by which test for one of them.
     - `diagnostics` lists one flagged band for 2024-09 and none for 2025-09; no band was named.
   - No value, sign, label or headline was read. All rules and code had been frozen before this, and nothing was changed because of it.

15. 21 December 2026, disclosures from the check phase, recorded at the owner's request. While the independent checker was built and run:
   - **While the rules component (C3) was built:** a key-structure print of `reports/report.json` showed leaf types and list lengths. These imply which tests replicated for each quantity, and that one holdout H2 quantity has no label.
   - **While the fits component (C2) was built:** smoke runs printed the checker's own sparse flags for some sensitivity fits (queen against two rooks insufficient in S5 band 7 of 2025-09 and S8-rapid band 5 of 2024-09), and the point files' `converged` and `zero_columns` fields.
   - **While the comparison component (C5) was built:** leaf types showed that S6, S7 and S8-rapid have no sensitivity trends, and the checker's choice to compute sensitivity trends only for fits covering all eight bands was set after that. Exclusion counts implied how many replicated quantities replicated by both tests, that some trends drop bands, and how many intervals are unavailable.
   - **During review of the checker:** masked structure counts implied that the holdout split has no later side in two bands.
   - **Check runs:** mismatch records containing report values existed during the check runs. The text of one replication note was read to diagnose a checker rule (checker change 13 in `reports/check.json`). The alternative readings recorded in `reports/check.json` show which reading the report follows.
   - **Effect on results:** none. `reports/report.json` had been built and frozen before any of this (a15cf55). A rebuild at the end of the phase is identical except for build metadata, and no rule or pipeline code was changed.
   - Also ruled by the owner at the same time:
     - the robustness label follows the lenient reading of item 10: the slope is computed by section 6.2's rule on the sensitivity's own data, so only bands that are missing, insufficient or non-finite there are left out;
     - fit labels and the estimator wording are checked as spec-derived properties, and free-text leaves are not compared;
     - checker change 13 is accepted;
     - `reports/check.json` is kept in full under `reports/`, outside the `data/` budget.

16. 21 December 2026, disclosure from the write-up phase, recorded at the owner's request. The strict reading of item 10's robustness rule, recorded beside the lenient reading in `reports/check.json`, changes one effect's label: the queen against two rooks under test A (`robustness.imb_queen_vs_rooks.by_test.A.label` and the overall label for that quantity), because S2 leaves out band 800-999 as insufficient data for that pattern. The check output that records this was committed before the item 15 ruling; the record does not show whether it was read before the ruling. The difference was first described during the write-up phase's gate review, and `docs/findings.md` states it. No code, rule or result changed.

17. 21 December 2026, wording changes before publication, approved by the owner. Four labels in item 15 now name the component being built. A paragraph after the status line says what "the plan" and "the check plan" are. Section 5.5 points to item 2. Items 7 and 9 use the write-up section's new name, "Specification record". No rule, code, data or result changed.

18. 22 December 2026, an exploratory extension to ratings below 800 and to wider rating categories is specified separately in `docs/spec-low-ratings.md`, approved by the owner. It changes no rule, data, code or result of this study.

19. 24 December 2026, the public copy. This repository is a clean copy of the private repository in which the study was done, published as a single commit. No rule, estimate or result changed. What differs:
   - The unsalted username hashes of item 2 (2200+ band, `data/games/`) are replaced by whole numbers: each player's rank among the hashes of the month, so their order is kept. The S7 bootstrap depends only on that order. `src/piecevalue/extract.py` still writes hashes if it is run again.
   - `manifests/2025-09-reference-mix.json` records the SHA-256 of the changed game files, so those entries were updated, and so was that file's own SHA-256 where the reports and diagnostics quote it. No estimate in them changed.
   - The real games in `tests/fixtures/` have made-up game ids, dates and tournament links.
   - The environment probe (`scripts/probe.py`, `docs/env-probe.*`) and working notes are left out.
   - Commit ids recorded in manifests, replicates and reports belong to the private repository and cannot be looked up here. The checker accepts the report's commit by its id. The extension's build gate compares with such a commit, so `piecevalue_ext.modelcheck` and `piecevalue_ext.report build` do not run in this copy; `scripts/check_low_ratings.py` does.
   - `reports/check.json` and `extension/low-ratings/report-check.json` were written again by full runs of the checkers on this copy, before it was reduced to one commit. The checker commit recorded in `reports/check.json` (6a84c91) belonged to that working copy and exists in neither repository. The new file has no `figures_rebuild` record: the byte-identical rebuild of the figures described in the findings was done in the private repository.
   - `file_bytes.games` and `file_bytes.s5_games` in `manifests/<month>.jsonl` still give the sizes of the earlier game files.
   - The README, the package name, `.gitignore`, and a few sentences about the repository's history in the findings and the specifications were reworded.
   - One test compared fitted numbers bit for bit, which only holds on the same processor type. It now allows rounding differences.

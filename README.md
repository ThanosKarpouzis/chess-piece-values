# Chess piece values by rating

What are chess pieces worth at different ratings? The textbook says 1, 3, 3, 5 and 9 pawns. This hobby study estimates it from about 4.3 million rated Lichess blitz and rapid games.

**Result.** From a Lichess rating of 800 up, the knight, bishop, rook and queen are all worth fewer pawns as ratings rise, in two separate months. The pieces do not get weaker: an extra pawn counts for more and more, and the pawn is the unit.

## Piece values in pawns

September 2025, with 95% intervals:

| Lichess rating | Knight | Bishop | Rook | Queen |
|---|---|---|---|---|
| Under 400 | no games | | | |
| 400-599 * | 4.33 (3.49 to 5.40) † | too uncertain | 6.92 (5.52 to 8.75) † | 14.31 (11.69 to 17.64) † |
| 600-799 * | 3.53 (3.34 to 3.72) | 3.59 (3.39 to 3.82) | 5.15 (4.87 to 5.45) | 12.61 (12.00 to 13.26) |
| 800-999 | 3.48 (3.35 to 3.63) | 3.70 (3.55 to 3.86) | 4.83 (4.63 to 5.07) | 12.06 (11.63 to 12.58) |
| 1000-1399 | 3.32 (3.24 to 3.39) | 3.52 (3.44 to 3.60) | 4.54 (4.41 to 4.66) | 10.83 (10.58 to 11.10) |
| 1400-1799 | 3.32 (3.26 to 3.38) | 3.42 (3.36 to 3.48) | 4.34 (4.23 to 4.43) | 10.19 (10.00 to 10.40) |
| 1800+ | 3.08 (3.03 to 3.12) | 3.10 (3.05 to 3.14) | 3.90 (3.83 to 3.97) | 9.30 (9.15 to 9.46) |

\* Exploratory: one month, not replicated. The 600-799 values cannot be told apart from those at 800-999. † Indicative only: a wide interval. Lichess gives no rating below 400.

![Piece values by 200-point band, 800 and up](reports/figures/piece-values-by-band.svg)

These are associations in real games, not the pieces' intrinsic worth, and not advice on what to trade. The full results, tests and limits are in [docs/findings.md](docs/findings.md).

## How it works

Positions are taken where material has been unequal and unchanged for four half-moves. For each rating band, a fractional logit model relates the game result to the piece differences, with controls for the rating gap, side to move, game phase, time control and clocks. A piece's value in pawns is its effect divided by the pawn's. Intervals come from a bootstrap by game. September 2024 is the replication month.

The rules are in [docs/spec.md](docs/spec.md), with every later change listed. The extension below 800 has its own specification, [docs/spec-low-ratings.md](docs/spec-low-ratings.md). It was designed after the main results were known; its numbers are in `extension/low-ratings/report.json`, and a separate findings page has not been written.

## What is here

| Path | Contents |
|---|---|
| `docs/` | Specifications and findings |
| `reports/` | Every number of the main study (`report.json`), the independent check (`check.json`) and figures |
| `extension/low-ratings/` | Data and report of the extension below 800 |
| `data/`, `manifests/` | Derived data, model fits and bootstrap replicates |
| `src/piecevalue/` | Extraction, model, bootstrap and report |
| `src/piecevalue_check/` | Independent checker; imports nothing from `piecevalue` |
| `src/piecevalue_ext/` | The extension |
| `scripts/`, `tests/` | Helper scripts and tests |

## Check it yourself

You need [uv](https://docs.astral.sh/uv/) and a `git clone` (some steps use git, so the ZIP download is not enough). No account or key is needed.

```bash
uv sync
uv run pytest -q                                # the tests, several minutes
uv run python -m piecevalue.findings check      # findings.md matches the reports; silent if it does
uv run python scripts/check_low_ratings.py      # rechecks the extension's arithmetic
uv run python -m piecevalue_check run           # refits the main study and compares, many minutes
```

The last one writes `reports/check.json` again with a new time stamp. `uv run python -m piecevalue.report build` rebuilds the main report from the stored fits and replicates; it stamps a new commit and time into it and redraws the figures, which can differ by a few pixels between machines. `git checkout -- .` restores the committed files.

This repository is a clean, single-commit copy of the private one in which the study was done. Commit ids inside manifests and reports refer to that private history, or to the working copy this one was prepared from, and cannot be looked up here, and neither can the dates in the specification. Item 19 of the changes in `docs/spec.md` lists what differs, including two extension commands that do not run here.

## Data and privacy

The games come from the [Lichess open database](https://database.lichess.org/) (CC0), through the Hugging Face dataset [Lichess/standard-chess-games](https://huggingface.co/datasets/Lichess/standard-chess-games).

The derived data hold no usernames, game links or individual ratings. They are not anonymous: each game row carries its position in one fixed version of the public dataset, which names the players. Players in the 2200+ band and below 800 have a plain number, used only to resample by player. The test games keep the real moves and ratings of about 180 public games, so those can be found in the Lichess database too. The data are fixed so that the results stay reproducible, so I cannot promise to remove single rows. For questions, open an issue, and please do not post your username in it.

## Licences

| What | Licence |
|---|---|
| Code: `src/`, `scripts/`, `tests/` and the project files at the top level | GPL-3.0-only, see [LICENSE](LICENSE) |
| Derived data: `data/`, `manifests/`, and `extension/low-ratings/` apart from its four JSON files | CC0 1.0, see [LICENSES/CC0-1.0.txt](LICENSES/CC0-1.0.txt) |
| Text, reports and figures: `docs/`, `reports/`, the four JSON files in `extension/low-ratings/`, this README | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

To credit the text, reports or figures: "Thanos Karpouzis, chess-piece-values", with a link to this repository. The games in `tests/fixtures/games-200.pgn` come from the Lichess database (CC0), apart from a few made up for the tests.

## Credits

By Thanos Karpouzis. [Claude](https://claude.com/product/overview), Anthropic's AI assistant, helped design the study, wrote most of the code, the independent checker and the text, under the author's direction. The author set the question, approved the specifications and made the decisions recorded in them.

Closest earlier work: Steven Pav, [Inferring Piece Value in Chess and Chess Variants](https://arxiv.org/abs/2509.04691) (2025), and Marcus Buffett, [How some common material imbalances affect your win rate](https://lichess.org/@/marcusbuffett/blog/how-some-common-material-imbalances-affect-your-win-rate/kxVKLBTj) (2023).

This is personal research, done in my own time on public data only. The views are my own and not my employer's. Lichess has not reviewed or endorsed it.

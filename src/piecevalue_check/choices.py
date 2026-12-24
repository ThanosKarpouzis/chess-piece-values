"""Open choices and interpretations made by the checker, recorded so they can be
compared with the pipeline's. ``source`` says where the choice comes from:
a spec section, report.json ``settings`` (documented choices, read as key text),
a storage encoding read from the extraction code, or the checker's own choice."""

SHARED_CHOICES = [
    {"id": "percentile_method",
     "choice": "Percentile intervals use numpy.percentile with method 'linear' (Hyndman-Fan "
               "type 7) at 2.5 and 97.5 over the replicates that did not fail.",
     "source": "spec 6.4; report.json settings.rules.percentile_method / percentiles; "
               "implemented in rules.percentile_interval (C3)"},
    {"id": "bootstrap_p_denominator",
     "choice": "Two-sided bootstrap p = min(1, 2 x min(#{r <= 0}, #{r >= 0}) / n_ok), n_ok the "
               "number of replicates that did not fail (the denominator); a replicate exactly "
               "at zero counts on both sides (conservative).",
     "source": "checker choice; spec 7.1 leaves the denominator open; implemented in "
               "rules.bootstrap_p (C3)"},
    {"id": "missing_clock",
     "choice": "Rows with a missing Clock are dropped when the Clock term is in the model "
               "(and counted), kept when it is not (S4). The sparse rule is evaluated on the "
               "rows that enter the fit. No committed position has a missing Clock.",
     "source": "spec Changes item 2 (Clock missing); checker choice for the handling"},
    {"id": "n_count",
     "choice": "Rows with weight 0 are removed. Two counts are kept: n_rows (positive-weight "
               "rows) and n_weight (sum of frequency weights). The dispersion uses "
               "N = n_weight (the expanded-rows reading, as statsmodels' df_resid = wnobs - "
               "rank with freq_weights). The cluster-robust factor uses N = n_rows by default "
               "(see cluster_robust). K is the number of estimated coefficients after "
               "all-zero columns are removed. Point fits have unit weights, so all readings "
               "agree there.",
     "source": "checker choice, matched to statsmodels (verified in tests); report.json "
               "settings.glm.zero_weight_rows / scale_covariance"},
    {"id": "cluster_robust",
     "choice": "Cluster-robust covariance (clusters = game): (X'WX)^-1 B (X'WX)^-1 with B the "
               "sum over clusters of the outer products of the per-cluster score sums "
               "(score = w (y - mu) x), times G/(G-1) x (N-1)/(N-K), G the number of clusters "
               "with positive weight and N the number of positive-weight rows by default "
               "(statsmodels' cov_type='cluster' uses the row count even with freq_weights; "
               "fit_glm(cluster_n='weight') uses the sum of weights instead). No dispersion "
               "factor (the raw-residual sandwich is already quasi-likelihood robust). Under "
               "frequency weights a game drawn c times is one cluster with c times the score, "
               "not c clusters.",
     "source": "spec Changes item 8 (pawn-slope diagnostic: cluster-robust, clusters are "
               "games); factor form and N count match statsmodels (verified in tests with "
               "unit and frequency weights)"},
    {"id": "dispersion",
     "choice": "Dispersion = Pearson chi2 / (N - K), chi2 = sum w (y - mu)^2 / (mu (1 - mu)), "
               "computed after convergence; the model-based covariance is dispersion x "
               "(X'WX)^-1. IRLS itself uses scale 1 (does not affect coefficients).",
     "source": "spec 6.1 (quasi-likelihood); report.json settings.glm.scale_covariance"},
    {"id": "irls_start",
     "choice": "IRLS start mu = (y + 0.5)/2, eta = logit(mu), first iteration a weighted least "
               "squares solve; later iterations as Newton steps b + (X'WX)^-1 X'w(y - mu), "
               "which is the same IRLS update. Or eta = X start_params when given.",
     "source": "checker choice (usual binomial GLM start)"},
    {"id": "irls_stopping",
     "choice": "Two modes. 'pipeline': |deviance change| <= 1e-8, at most 100 iterations, the "
               "first change measured from the deviance at the start values. 'tight': "
               "max |db_j| / max(|b_j|, 1) < 1e-12, at most 200 iterations. Not reaching the "
               "rule within the limit is 'not converged'.",
     "source": "spec 6.4; report.json settings.glm (tol, tol_criterion, maxiter); tight mode "
               "is the checker's"},
    {"id": "glm_degenerate",
     "choice": "All-zero columns (over positive-weight rows) are removed and their "
               "coefficients are NaN; a rank-deficient remaining design is not fitted and "
               "counts as not converged. Rank via numpy.linalg.matrix_rank of X.",
     "source": "report.json settings.glm.all_zero_columns / rank_deficient"},
    {"id": "separation",
     "choice": "GLM result flag separation = True if any |b_j| > 15, any coefficient is not "
               "finite, or any fitted mu on a positive-weight row is within 1e-10 of 0 or 1. "
               "Descriptive only: it does not change 'converged'.",
     "source": "checker choice; the replicate files carry a 'separation' column whose rule "
               "is not documented in report.json settings"},
    {"id": "mu_clipping",
     "choice": "mu is clipped to [eps, 1 - eps], eps = machine epsilon (2.22e-16), in the IRLS "
               "weights, the working response, the deviance and the Pearson statistic (as "
               "statsmodels' Binomial family does).",
     "source": "checker choice, following statsmodels"},
    {"id": "wls_solver",
     "choice": "Each IRLS step solves the normal equations X'WX s = r with numpy.linalg.solve "
               "(first step on the working response, later steps as Newton increments). The "
               "pipeline records wls_method 'lstsq' (statsmodels least squares on sqrt(W) X); "
               "the two agree to rounding (tests: 1e-6 against statsmodels).",
     "source": "checker choice; report.json settings.glm.wls_method"},
    {"id": "ordered_model",
     "choice": "Cumulative logit P(y <= j) = F(cut_j - x'b), loss < draw < win, no constant; "
               "cuts estimated directly, named cut_0_draw and cut_draw_1. Newton-Raphson with "
               "analytic gradient and Hessian, step halving when the log-likelihood falls or "
               "the cuts would not increase. Start: slopes 0, cuts at logits of weighted "
               "cumulative shares. 'pipeline' stop: |change in 2 x weighted log-likelihood| < "
               "1e-8, at most 100. 'tight' stop: Newton decrement |g' H^-1 g| < 1e-12 (at the "
               "iteration's start values) or max |change_j| / max(|theta_j|, 1) < 1e-10 over "
               "slopes and cuts, at most 200 (a relative-step rule alone at 1e-12 stalled at "
               "rounding level on S1 2025-09 band 5); a failed step halving (50 halvings) stops "
               "the fit as not converged. An outcome with no positive-weight row, or slopes rank "
               "deficient with a constant: not fitted.",
     "source": "spec 6.3 S1; report.json settings.ordered_logit"},
    {"id": "sparse_rule",
     "choice": "Literal reading: for each pattern, count distinct games with at least one "
               "fitted position where the indicator (BP, EXCH, MvR, QvRR) is non-zero; "
               "insufficient if fewer than 300 such games, or if those games include no White "
               "win (result 1) or no Black win (result 0). Sign of the indicator and which side "
               "holds the pattern are ignored. Decided once on the full-data fit (positive-"
               "weight rows of that fit) and applied to all replicates.",
     "source": "spec 6.1 'Sparse patterns'; Changes items 7 and 10"},
    {"id": "delta_covariance",
     "choice": "Delta-method standard errors of the quantities use the cluster-robust "
               "covariance (clusters = game) of the GLM fit.",
     "source": "spec Changes item 8 (B_P error from the cluster-robust covariance)"},
    {"id": "no_class_reference",
     "choice": "Without class terms B_k = b_k + wM b_k^M + wL b_k^L (no wR term), wM and wL "
               "unchanged from the reference-mix file.",
     "source": "spec Changes item 9"},
    {"id": "reference_mix_refusals",
     "choice": "Refuse if manifests/2025-09-reference-mix.json is missing, month != 2025-09, "
               "role != main, allow_dirty is not false or code_commit.dirty is not false, "
               "allow_incomplete is not false, any band's games_per_band is below quota, or "
               "quota or games_per_band is missing, wR/wM/wL are not shares (or wM + wL > "
               "1). verify_inputs also checks each recorded file's SHA-256, that the set of "
               "committed 2025-09 main row files equals the recorded set, the manifests "
               "against report.json inputs.manifests, and the replicate file count against "
               "inputs.replicates.files. inputs.replicates.sha256 is one aggregate digest "
               "whose construction report.json does not document, so it is recorded, not "
               "compared; per-file hashes are recorded instead. recompute_reference_mix "
               "recomputes wR, wM, wL from the 2025-09 main rows for comparison.",
     "source": "spec Changes items 6 and 8; key names of the file"},
    {"id": "quantities",
     "choice": "Quantities B_P..B_Q, v_N..v_Q, imb_*, dep_*, ratio_B_N, ratio_R_N, ratio_Q_N "
               "as in spec 6.1 (names from report.json primary[month].bands[b].quantities "
               "keys). Delta-method errors use the analytic Jacobian; a quantity whose "
               "gradient touches a NaN coefficient or covariance entry gets NaN. A removed "
               "(all-zero) _R column has a NaN coefficient, so with class terms the wR term "
               "of that B_k is NaN, and every quantity using B_k (all of them when it is "
               "B_P) is NaN. This cannot occur on the real data (every band has both "
               "classes and non-zero piece differences).",
     "source": "spec 6.1; report.json key names"},
    {"id": "design_columns",
     "choice": "Columns const, dP..dQ, dP_R..dQ_R (Class x d), dP_M..dQ_M (Mid x d), "
               "dP_L..dQ_L (Light x d), BP, EXCH, MvR, QvRR, dRating = rating_diff/100, STM, "
               "Mid, Light, Class, Clock, in the order of the replicate files; without class "
               "terms no _R columns and no Class; without Clock no Clock column.",
     "source": "spec 6.1, 5.4, Changes item 2; replicate parquet schema"},
    {"id": "replicate_numbers",
     "choice": "Each replicate batch must hold exactly the replicate numbers of its file "
               "name's range, and a (month, fit, band) set exactly 0..n-1; a missing final "
               "batch is caught against an expected n.",
     "source": "checker choice; spec 6.4 (batches written once)"},
    {"id": "join",
     "choice": "Positions are joined to games on the game index within each file pair "
               "(shard-N, or s5-shard-N); S5 files are excluded unless asked for.",
     "source": "checker choice; spec 5.5"},
    {"id": "enc_phase",
     "choice": "phase: 0 heavy (non-pawn material > 40), 1 middle (21-40), 2 light (<= 20); "
               "Mid = phase 1, Light = phase 2.",
     "source": "storage encoding, read from src/piecevalue/features.py (phase_bin); "
               "also stated in the reference-mix file's definition"},
    {"id": "enc_stm",
     "choice": "stm = 1 when White is to move (even ply), else 0; STM = stm.",
     "source": "storage encoding, read from src/piecevalue/features.py (position_row)"},
    {"id": "enc_cls",
     "choice": "cls = 0 blitz, 1 rapid; Class = cls.",
     "source": "storage encoding, read from src/piecevalue/extract.py (candidates SQL) and "
               "counts.py (reference mix, cls = 1 rapid)"},
    {"id": "enc_result",
     "choice": "result is White's score stored as float32: 1-0 -> 1.0, 0-1 -> 0.0, "
               "1/2-1/2 -> 0.5.",
     "source": "storage encoding, read from src/piecevalue/extract.py (_RESULT_SCORE)"},
    {"id": "enc_clock",
     "choice": "clock is already the Clock feature ln((tW+1)/(tB+1)), seconds, clipped to "
               "[-3, 3] and rounded to 0.025, stored as nullable float32 (null = missing).",
     "source": "storage encoding, read from src/piecevalue/features.py (clock_feature) and "
               "extract.py (POSITIONS_SCHEMA)"},
    {"id": "enc_bp_pieces",
     "choice": "dP..dQ and BP are White minus Black (BP +1 only White has the pair, -1 only "
               "Black); rating_diff is the int32 WhiteElo - BlackElo.",
     "source": "storage encoding, read from src/piecevalue/features.py (position_row) and "
               "extract.py (GAMES_SCHEMA)"},
    {"id": "enc_game_index",
     "choice": "game = shard x 10,000,000 + row in the shard; white_player/black_player are "
               "nullable int64 (2200+ only), loaded as pandas Int64 to stay exact.",
     "source": "storage encoding, read from src/piecevalue/extract.py (GAME_INDEX_STRIDE, "
               "GAMES_SCHEMA)"},
    {"id": "desc_definitions",
     "choice": "games = selected games of the band in the main games files; "
               "games_with_positions = distinct games with a position row; positions = all "
               "position rows of the band's games (positions_excluded_null_clock of them have "
               "a missing Clock); *_by_class blitz = cls 0, rapid = cls 1; positions_by_phase "
               "heavy 0, mid 1, light 2; *_by_pattern: a game counts once if any of its "
               "positions has BP / EXCH / MvR / QvRR non-zero, positions count rows; draw "
               "rate = share of games with result 0.5, over all selected games and over games "
               "with a position. draw_rate_labels is free text and not derived.",
     "source": "spec 6.1 last bullet, Changes item 9; report.json descriptives key names"},
    {"id": "band_rating",
     "choice": "band_rating = sum over manifest lines and classes of filters_band_class "
               "rating_sum (sum of both players' ratings) / (2 x sum of rating_n), rating_n "
               "being the number of selected games (it equals games_per_band); m = "
               "(band_rating - 1500) / 1000. rating_sum and rating_n are reported as in the "
               "manifest.",
     "source": "spec section 3 and Changes item 4; manifest line fields"},
    {"id": "band_status_basis",
     "choice": "descriptives status_basis gives games, the quota (250,000), reached_quota "
               "(games >= quota) and below_half_quota (games < 125,000); the report's status "
               "strings are not guessed.",
     "source": "spec sections 3, 4 and 7.5"},
    {"id": "diag_grouping",
     "choice": "Shards present in both manifest and data, in plan permutation order; a band's "
               "group closes when its cumulative band games (games files; equal to the "
               "manifest's games_per_band) reach >= 5,000; a short last group is merged into "
               "the previous one, a lone short group stays; a band with no game has no group. "
               "Shards with zero games of the band are not part of any group, so shards read "
               "after the band reached its quota do not extend the last group, its dates or "
               "the straddle test.",
     "source": "spec Changes item 8 (per-shard pawn-slope diagnostic)"},
    {"id": "diag_fit_and_stats",
     "choice": "Group fit: primary model with class terms and Clock, unit weights, fit_glm "
               "tight mode, cluster-robust covariance (clusters = games, default cluster_n). "
               "B_P = bP + wR bP_R + wM bP_M + wL bP_L, se from the cluster covariance "
               "(linear combination). A group fails if not converged, no covariance, or B_P/se "
               "not finite or var <= 0; failed groups are left out. Q = sum (B_g - B-bar)^2 / "
               "se_g^2, df = used - 1, p = chi2 sf; with one used group Q = 0, p = 1, I2 = 0; "
               "I2 = max(0, (Q - df) / Q), 0 if Q = 0; flag p < 0.01; pooled_se = "
               "(sum 1/se^2)^-1/2. Group date_first/date_last = min utc_first / max utc_last "
               "of the shards' manifest lines; games = manifest games_per_band sum, "
               "games_in_files = games-file count, positions = rows entering the fit.",
     "source": "spec Changes item 8; report.json diagnostics key names"},
    {"id": "diag_holdout_split",
     "choice": "Holdout (2024-09): a group is early if all its shards are among the first 16 "
               "shards of the full permutation, otherwise later; a group straddling the 16th "
               "shard is assigned to later (the alternative, early, is stored as "
               "holdout_split_straddle_early). Each side: inverse-variance mean B_P, its se "
               "and group count over used groups; difference = early - later, se = "
               "sqrt(se1^2 + se2^2), z = difference / se; with no group on a side later, "
               "difference, se and z are None.",
     "source": "spec Changes item 8 (the straddling rule is left open there; checker choice)"},
    {"id": "rules_quantity_failure",
     "choice": "A replicate fails for a quantity if the replicate failed (not converged or "
               "error), if the quantity's value is not finite, or if it is missing (fewer "
               "replicates than expected). Per-band failure counts give the replicate failures, "
               "the non-finite values among the others (nan) and the missing ones; the 1% rule "
               "uses all three over the expected count.",
     "source": "spec 6.4; checker choice for non-finite values (report.json "
               "bands[b].quantities[q].failures has a 'nan' key)"},
    {"id": "rules_interval_fields",
     "choice": "Interval: available iff share failed <= 1% and at least one replicate is left "
               "('more than 1%' is strict); lo/hi NaN when unavailable; excludes_zero iff "
               "available and (lo > 0 or hi < 0), strict; replicates = expected count (failed "
               "and missing included); complete iff none is missing.",
     "source": "spec 6.4, 7.1, 7.2; checker choice for the field readings"},
    {"id": "rules_trend",
     "choice": "Trend bands: left out if insufficient data (imb_*/dep_* only, by the band's "
               "pattern status), point missing or not finite, or band missing. Weight 1/var "
               "(ddof 1) over the band's non-failed replicates of that quantity; a kept band "
               "with fewer than 2 such replicates, or zero or non-finite variance, makes the "
               "trend unavailable. WLS with intercept on m = (band rating - 1500)/1000; slope "
               "= sum_b c_b y_b with c_b = w_b (m_b - mbar_w) / sum w (m - mbar_w)^2, the same "
               "c_b for every replicate r. Slope replicates: n = the largest expected count of "
               "the bands used; a band failing (or missing) r fails slope replicate r. "
               "'available' = point computed and slope interval available.",
     "source": "spec 6.2, Changes item 10"},
    {"id": "rules_unavailable_slope_p",
     "choice": "A slope whose interval is unavailable (more than 1% of slope replicates "
               "failed), as well as one that cannot be computed, enters Holm with p = 1 "
               "(p_holm_input), though its bootstrap p is still reported as 'p'.",
     "source": "Changes item 10 ('a quantity whose slope is unavailable enters the Holm "
               "adjustment with p = 1'), reading 'unavailable' to include the 1% rule"},
    {"id": "rules_holm",
     "choice": "Holm step-down: sort p ascending (stable), adjusted p_(i) = max over j <= i "
               "of min(1, (m - j + 1) p_(j)); m = 4 within each hypothesis, m = 3 across the "
               "ratios. Test A passes iff the slope is available, p_holm < 0.05 (strict) and "
               "the interval excludes zero.",
     "source": "spec 7.1, Changes item 10"},
    {"id": "rules_test_b",
     "choice": "Test B: band 6 minus band 1 (2000-2199 minus 1000-1199), replicate r paired; "
               "a difference replicate fails if either band fails r. Not run if either band "
               "is missing, insufficient for the quantity, or has a non-finite point, or (the "
               "holdout) if band 1 or 6 has fewer than 125,000 games. material iff |d| > "
               "0.25 (strict); passes iff material and the interval excludes zero.",
     "source": "spec 7.2, 7.5, Changes item 10"},
    {"id": "rules_signs",
     "choice": "A.sign = sign of the slope point whenever it is finite (also when A fails); "
               "B.sign = sign of the difference when B runs, else 0. Quantity sign: the "
               "slope's if A passes (so the slope's in a conflict), else the difference's if B "
               "passes, else 0. Label: 'materially supported' if B passes, 'statistically "
               "supported' if only A passes, None without an effect. Hypothesis status "
               "'supported' / 'not supported'.",
     "source": "spec 7.3, 7.4, Changes item 10; checker choice for signs of failed tests. "
               "Note (comparison): rules.py keeps these internal signs, but the comparison "
               "treats a test's sign as defined only when it passes: the report's sign of a "
               "test that did not pass on both sides must be 0 (checker change "
               "test_sign_failed_is_zero)"},
    {"id": "rules_replication",
     "choice": "Replicated test = passes in both months with the same (non-zero) sign; "
               "replication.tests lists them in the order A, B. A note is added whenever test "
               "B was not run in the holdout for the quantity (half-quota rule or insufficient "
               "/ non-finite there). Headline from the replication flags and main-month "
               "effects with the frozen wording of 7.6.",
     "source": "spec 7.5, 7.6"},
    {"id": "rules_robustness",
     "choice": "For each replicated test of a replicated quantity, the main-month S2 and S3 "
               "point statistic is recomputed with the sensitivity's own points, replicates "
               "(weights) and sparse statuses: the slope by the trend rule (insufficient or "
               "non-finite bands left out, at least 3 bands, usable variances), or the band 6 "
               "- band 1 difference. Compared with the main-month sign of that test: same "
               "sign; 'reverses' = opposite sign; 'removes' = |statistic| < 1e-12, i.e. zero "
               "up to rounding (read from item 10's 'signs of point statistics are compared'; "
               "a flat synthetic slope is ~1e-17, not exactly 0; whether the test "
               "would still pass in the sensitivity is not used); 'not computable' = no finite "
               "statistic. Label 'not robust' if either reverses or removes, else 'robustness "
               "not assessable' if either is not computable, else 'robust'; the worse label "
               "over the replicated tests. 'sensitivities' lists the sensitivities behind a "
               "non-robust label (reversing/removing, else not computable).",
     "source": "spec 7.7, Changes items 7 and 10; 'removes' is the checker's reading"},
    {"id": "rules_robustness_missing_band",
     "choice": "Two readings of the robustness slope are computed and both recorded. Lenient "
               "(default 'label'): the 6.2 trend rule on the sensitivity's own data, a band "
               "missing, insufficient or non-finite there is left out, and the slope needs at "
               "least 3 usable bands and usable variances. Strict ('label_strict'): in "
               "addition, a band that the main-month primary slope used and that is missing, "
               "insufficient or has a non-finite point in S2/S3 makes the slope not "
               "computable. 'readings_differ' flags a different label, per test and overall, "
               "so the comparison step can show which reading the report used. For the "
               "difference (test B), bands 1 and 6 are needed under both readings.",
     "source": "Changes item 10 ('a band it needs is missing, insufficient...'): ambiguous "
               "for slopes; checker choice to record both"},
    {"id": "rules_ratios_trigger",
     "choice": "ratios_item8[month] has one entry per H1b quantity that shows a rating effect "
               "(test A or B passes) in that month; the ratio block itself is the same for "
               "each. A ratio moves iff its test A passes with Holm across the three ratios; "
               "any_ratio_moves = any ratio moves; pawn_value_only = not any_ratio_moves. The "
               "band 6 - band 1 ratio differences and intervals are descriptive.",
     "source": "spec 7.8 ('when an H1b quantity passes'), Changes items 10 and 12"},
    {"id": "rules_s7_swap",
     "choice": "Swapped slope: bands used, points and weights as in the primary trend "
               "(weights from all primary replicates of each band); replicates 0..199 of the "
               "other bands, S7 replicates 0..199 for band 7; slope replicate fails if any band "
               "fails r; 1% rule over 200. Width ratio = (hi - lo) of S7 / (hi - lo) of the "
               "primary 2200+ interval, NaN if either is unavailable or the primary width is 0.",
     "source": "spec Changes item 8"},
    {"id": "rules_band_rating_sensitivities",
     "choice": "The trend regressor of every fit is computed from the band rating the caller "
               "passes; rules.py does not decide whether S2/S3 use the primary band ratings or "
               "their own subsets' mean ratings (spec 3 defines it over the band's selected "
               "games, i.e. the primary).",
     "source": "spec 3, 6.2; open point for the comparison step"},
    {"id": "fit_definitions",
     "choice": "Fit definitions as data (fits.FITS): primary (all rows, class terms, Clock, both "
               "months, bands 0-7); S1 ordered logit, same terms without const; S2 blitz (cls 0) "
               "without class terms; S3 |Net| <= 3 and promoted == 0; S4 without Clock; "
               "S5-without / S5-with main month only, the two S5 shards; S6 band 7, "
               "|rating_diff| < 200; S7 band 7, by-player bootstrap, point fit = primary band "
               "7 data; S8-rapid cls 1 without class terms, bands with >= 50,000 selected rapid "
               "games of the month (games tables, main sample; bands 0-5 in both months); "
               "S8-blitz an alias of S2. fit_index from the order of seeds.json fit_ids.",
     "source": "spec 6.3; Changes items 7, 8, 9, 10; seeds.json fit_ids"},
    {"id": "game_set",
     "choice": "Game filters (class, rating difference, S5 shards and sample) keep games with "
               "no position; they are draw units. A row filter (S3) drops rows, and a game "
               "left with no row leaves the fit (so S3's K = its games with positions). Rows "
               "dropped for a missing Clock do not remove their game (no committed position "
               "has a missing Clock, so this is moot on the real data).",
     "source": "spec 6.4 and Changes item 9 (games with no position count toward the quota); "
               "the S3 reading was identified from the point files' fingerprint games and rows "
               "counts (games == games_with_positions in S3), and confirmed by game_ids_sha256"},
    {"id": "s5_weights",
     "choice": "S5 base weight of a game = eligible / selected of its band x class x sample, "
               "the manifest counts (filters_band_class[].eligible / selected for the main "
               "sample, the same fields under 's5' for the time-forfeit sample) summed over the "
               "two S5 shards. S5-without is the main sample of the two S5 shards with the same "
               "weights as its games carry in S5-with (not unit weights). Other fits: base "
               "weight 1.",
     "source": "spec Changes item 7 ('per band x class x sample', 'from each S5 shard's "
               "manifest counts'); the text also allows a per-shard reading (fits."
               "s5_fraction_table(pooling='shard')). The pooled reading reproduces the point "
               "files' base_weight_sha256 and counts.base_weight_sum (S5-without 45,687 = the "
               "pooled eligible count for band 0), the per-shard reading does not: a disclosed "
               "alignment with the pipeline found through the fingerprint"},
    {"id": "fingerprint_hashes",
     "choice": "Reproduced constructions of the point-file fingerprint: game_ids_sha256 = "
               "SHA-256 of the fit's game indices ascending as little-endian int64; "
               "row_game_sha256 = each design row's index into those game ids (int64); "
               "base_weight_sha256 = per-game base weights (float64); y_sha256 = y per row "
               "(float64); names_sha256 = json.dumps(names). X_sha256 was not reproduced (tried "
               "C/F order, float64/float32, -0.0 normalised) and is not compared; counts games "
               "and rows are compared as well.",
     "source": "checker; field names of point-band<b>.json fingerprint"},
    {"id": "replicate_unit_order",
     "choice": "Bootstrap draw units in ascending order: games by game index (seeds.json "
               "'in the order of PreparedFit.game_ids', which game_ids_sha256 shows to be "
               "ascending), players by id ('sorted by id'). K for game units is the number of "
               "the fit's games, including games with no position. src/piecevalue/bootstrap.py "
               "was not read.",
     "source": "seeds.json units / draw / game_weight; point-file fingerprint"},
    {"id": "spot_refit",
     "choice": "Spot refits (total = 400 requested, checker change spot_refit_count) "
               "rebuild the weights from seeds.json (SeedSequence(entropy, "
               "spawn_key=(month_int, fit_index, band, replicate)), default_rng, counts = "
               "bincount(rng.integers(0, K, size=K), minlength=K); game weight = counts x base "
               "weight, S7 counts[white] x counts[black] x base weight) and fit in 'pipeline' "
               "mode from the point file's params (NaN -> 0). Replicates chosen with "
               "default_rng(20261221): at least one per batch file, uniform within its range "
               "(with a total, total // files per file and the remainder on random files). "
               "Match: every coefficient |diff| <= max(1e-6, 2e-6 |stored|) (both NaN match, "
               "one NaN does not) and the same converged flag.",
     "source": "seeds.json; check plan"},
    {"id": "failed_replicate",
     "choice": "A replicate failed if its converged flag is false or its error field is "
               "non-empty; failed replicates are left out of the distributional check.",
     "source": "spec 6.4; replicate parquet columns converged / error"},
    {"id": "distributional_check",
     "choice": "Per month x fit x band x coefficient: replicate SD (ddof 1, non-failed, finite) "
               "over the checker's cluster-robust SE, warned outside [0.8, 1.25]; |median - "
               "checker point estimate| > 0.25 SE warned. Warnings, not mismatches. S7 skipped "
               "(player bootstrap against a game-clustered SE). S1 included through the ordered "
               "sandwich. S5 included (game-clustered SE under the base frequency weights).",
     "source": "check plan; checker choice"},
    {"id": "ordered_sandwich",
     "choice": "S1 SEs: cluster-robust sandwich (-H)^-1 B (-H)^-1 of the weighted ordered "
               "log-likelihood at the estimate, H the analytic Hessian, B the sum over games of "
               "outer products of the per-game weighted score sums (slopes and both cuts), "
               "times G/(G-1) (N-1)/(N-K), N positive-weight rows, K slopes + 2 cuts. S1 "
               "quantities use the GLM formulas on the S1 slopes with class terms; delta-method "
               "SEs from this covariance.",
     "source": "checker choice (spec 6.3 S1 'same terms'); verified against numerical scores "
               "and Hessian in tests"},
    {"id": "point_refit_counts",
     "choice": "Point refit counts: games = draw units (fit's games), games_with_positions = "
               "games with at least one fitted row, positions = fitted rows, "
               "n_excluded_null_clock = rows dropped for a missing Clock, base_weight_sum = "
               "sum of per-game base weights. Sparse statuses on the fit's own rows (item 7). "
               "Point refits use the 'tight' stopping mode. As a guard only, if it reaches its "
               "iteration limit without an error, the fit is redone in 'pipeline' mode from the "
               "default start and the result records mode 'pipeline (tight not reached)' and "
               "tight_converged false (needed once, for S1 2025-09 band 5, before the ordered "
               "tight rule gained its Newton-decrement criterion). sparse_match compares each "
               "pattern's 'sufficient' flag with the point file's sparse field.",
     "source": "point-band<b>.json counts field names; spec Changes items 7 and 10"},
    # --- C5: integration and comparison (decided before any real comparison run) ---
    {"id": "sensitivity_band_ratings",
     "choice": "The trend regressor of every sensitivity fit (S1-S5, S8) uses the primary band "
               "ratings of the same month (from the manifest rating sums of all selected "
               "games of the band), not the mean rating of the sensitivity's subset.",
     "source": "spec 3 (band rating defined over the band's selected games) and 6.2; "
               "checker choice, fixed in C5 before any real comparison run"},
    {"id": "sensitivity_trend_scope",
     "choice": "Trends and band 6 - band 1 differences are computed only for fits covering "
               "all eight bands (primary, S1-S5, S8-blitz); for fits with fewer bands (S6, "
               "S7, S8-rapid) the checker's trends and differences are None.",
     "source": "spec 6.2 ('over the eight per-band estimates'); checker choice"},
    {"id": "s8_blitz_as_s2",
     "choice": "S8-blitz is the S2 result block (same data and terms, item 10), with its own "
               "s8_bands: eligible = bands with >= 50,000 blitz games (games files), present "
               "= bands with S8-blitz's own point files on disk (none: no S8-blitz replicates "
               "are run, item 10), missing = eligible without one, "
               "ineligible_point_files = point files (relative paths) of bands not eligible, "
               "eligibility_error None. S8-rapid uses the same rule with rapid games and its "
               "own point files.",
     "source": "spec 6.3 S8, Changes item 10; report.json s8_bands key names"},
    {"id": "white_score",
     "choice": "descriptives white_score = mean of White's score (result) over all selected "
               "games of the band; the mean over games with at least one position is "
               "recorded as an alternative reading.",
     "source": "checker choice by analogy with the headline draw rate (Changes item 9); the "
               "spec does not define white_score"},
    {"id": "coefficient_insufficient",
     "choice": "Coefficient records are never 'insufficient data' (the sparse rule concerns an "
               "imbalance's per-band value, spec 6.1); the reading where the gamma "
               "coefficient of a pattern (BP, EXCH, MvR, QvRR) carries its pattern's status "
               "is recorded as an alternative.",
     "source": "spec 6.1 'Sparse patterns'; checker choice"},
    {"id": "failure_counts",
     "choice": "failures.not_converged and failures_overall.not_converged = replicates whose "
               "converged flag is false; failures_overall.failed = replicates failed by "
               "'failed_replicate' (not converged or error) plus missing ones; per-quantity "
               "failures as in rules_quantity_failure.",
     "source": "report.json failures key names; spec 6.4; checker choice"},
    {"id": "comparison_tolerances",
     "choice": "exact: integers, counts, booleans, spec labels and statuses, band lists, "
               "hashes, seeds and seeds.json copies; point (refit coefficients, quantities, "
               "trend and difference points, diagnostic B_P and se): |d| <= 1e-6 + 1e-4 SE "
               "(SE = checker's cluster-robust or delta-method SE; for trends and "
               "differences the bootstrap SD, ddof 1, of their replicates); replicate-based "
               "(interval bounds, trend weights, width ratios): |d| <= max(1e-10, 1e-7 "
               "|report|), else up to max(1e-10, 1e-5 |report|) as 'float32 arithmetic' "
               "(a match); bootstrap and Holm p: |d| <= 1e-12; diagnostic Q and I2: "
               "relative 1e-4 (absolute 1e-6 when the report value is 0), df exact, p: |d log10 p| <= 0.01 or both < 1e-12, z: |d| "
               "<= 1e-6 + 1e-4; floats from integer counts (band ratings, draw rates, "
               "white score, share_failed, reference mix): |d| <= 1e-12 max(1, |report|).",
     "source": "approved check plan; implemented in compare.RULES"},
    {"id": "comparison_missing",
     "choice": "None and NaN both mean missing and match each other; missing on one side "
               "only is a mismatch, as is a mapped path the checker has no value for. A "
               "report interval that is None matches a checker interval that was never "
               "computed (available false, 0 replicates). Key sets of result-dependent "
               "containers (robustness, by_test, ratios_item8, bands, groups, ...) are "
               "compared as well. A reverse walk flags every checker leaf with a "
               "non-excluded rule that the report lacks as 'missing in report' (a "
               "mismatch), except the documented checker-only leaves of "
               "compare.CHECKER_ONLY and leaves under a report leaf (already compared).",
     "source": "approved check plan; checker choice for the interval representation; "
               "reverse walk added after the C5 review"},
    {"id": "status_consistency",
     "choice": "Excluded status strings are checked by counts: per family (band status vs "
               "point_converged, trend status vs available, diagnostic group status vs B_P "
               "not None, descriptives status vs the C4 status_basis booleans) the report's "
               "distinct values must map one-to-one onto the checker's equivalent values. "
               "check.json status_consistency records the counts, the flag and the mapping; "
               "printed output shows counts and the flag only. A family with report entries "
               "whose mapping is not one-to-one is a mismatch ('status mapping not "
               "one-to-one', path = the family name), and so is one whose checker basis is "
               "missing ('status basis missing'); either fails the exit test.",
     "source": "C5 review; checker choice"},
    {"id": "comparison_exclusions",
     "choice": "Excluded: free text without a spec-derived string (notes, reasons, "
               "coefficients_note, draw_rate_labels, swap_rule, descriptions, item10 "
               "texts); pipeline vocabulary (status strings, bands_dropped reasons, "
               "robustness detail strings), compared through available, bands_used, "
               "point_converged, B_P, statistics and labels, status strings also by the "
               "one-to-one status_consistency check (a failure is a mismatch); "
               "created_utc, schema_version, "
               "inputs.replicates.sha256, library_versions.python, glm/ordered_logit "
               "documentation text. The licence must contain 'CC BY 4.0'; paths match if "
               "the report path ends with the expected relative path; figures as the set "
               "of file names in reports/figures; code_commit.commit must be an ancestor of "
               "HEAD; allow_* flags must be false. Fit labels and estimators are compared as "
               "spec-derived properties (checker change fit_labels_property); replication "
               "notes must be non-empty where spec 7.5 requires a note and are excluded as "
               "explanatory free text otherwise (checker change "
               "replication_notes_required_only, superseding replication_notes_presence).",
     "source": "approved check plan; implemented in compare.RULES"},
    {"id": "point_file_comparison",
     "choice": "Each committed point file is compared with the checker's refit: names "
               "(exact), params and derived (point tolerance with the checker's SE), sparse "
               "(exact on n_games, white_win, black_win, sufficient), counts games, "
               "games_with_positions, positions, n_excluded_null_clock (exact) and "
               "base_weight_sum (1e-12 relative), converged (exact), code.commit starting "
               "with 9632575 and code.dirty false. counts draw_rate, white_score, "
               "games_by_pattern and describe_band are not compared.",
     "source": "point-band<b>.json key names; approved check plan"},
    {"id": "dirty_tree",
     "choice": "The working tree is dirty if 'git status --porcelain' prints anything "
               "(modified, staged or untracked files); the run refuses it unless "
               "--allow-dirty, which is recorded in check.json.",
     "source": "checker choice"},
    {"id": "figures_rebuild",
     "choice": "figures: a detached git worktree of HEAD in a scratch directory, 'uv run "
               "--frozen python -m piecevalue.report build' there as a subprocess, then every "
               "file under reports/ except check.json compared byte for byte with the "
               "committed copy; report.json is compared leaf by leaf, ignoring only "
               "code_commit.commit and created_utc (build metadata); any other difference "
               "fails.",
     "source": "approved check plan; checker choice for the created_utc reading"},
]

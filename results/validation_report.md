# 验收与正确性检查报告

本报告由 src/validation_report.py 生成；每一行都是对已落盘结果的重新核对（含用 scipy 的独立重算）。

检查总数 48，通过 48，未通过 0。

| # | 检查项 | 结果 | 说明 |
|---|---|---|---|
| 1 | data: every audit check passes | PASS | {'rows': True, 'matrix_shape': True, 'train_rows': True, 'future_rows': True, 'year_2027_all_in_future': True, 'train_all_elements_present': True, 'future_all_elements_present': True, 'binary_no_missing': True, 'legacy_8 |
| 2 | data: rows / train / future / year-2027 = 7890 / 6235 / 1655 / 21 | PASS | (7890, 6235, 1655, 21) |
| 3 | data: 7890 x 27 matrix with the fixed element order | PASS | [7890, 27] |
| 4 | data: DOI audit (null DOIs are not grouped, no DOI union) | PASS | unique non-null 7464, null rows 5, DOIs with several records 285 |
| 5 | data: the 21 records dated 2027 are listed and flagged as included in the evaluation | PASS | 21 |
| 6 | data: no source file touches the legacy 8,815-record npz | PASS | none |
| 7 | scope: no bootstrap / rolling-window output; baseline outputs only in the supplementary results/baselines folder | PASS | none |
| 8 | protection: documents D1-D2 and code C1-C7 are byte-identical to the recorded hashes | PASS | 9 files unchanged |
| 9 | protection: the input Excel is byte-identical to the recorded hash | PASS | 2aa47afc0d6ecb02 |
| 10 | protection: the new project does not live inside an original source folder | PASS | separate tree |
| 11 | background (future): BiCM converged, degree residuals and MM/NN/MN pair totals within 1e-6, E finite and symmetric | PASS | row 8.3e-14, column 2.7e-14, pair totals 8.8e-15, iterations 46 / 92 |
| 12 | background (train): BiCM converged, degree residuals and MM/NN/MN pair totals within 1e-6, E finite and symmetric | PASS | row 9.9e-14, column 1.1e-13, pair totals 1.9e-15, iterations 42 / 106 |
| 13 | background: all 351 pairs eligible in both windows and both backgrounds, no E = 0, no C above min(n_i, n_j) | PASS | train/bicm C=0: 39, train/simple C=0: 39, future/bicm C=0: 63, future/simple C=0: 63 |
| 14 | fit: 12 training priors (2 backgrounds x 2 prior kinds x 3 shape caps) | PASS | 12 |
| 15 | fit: shape in [0.05, cap], rate in [0.001, 1000], weight in [0.01, 0.99], components ordered by prior mean | PASS | all 12 inside the bounds |
| 16 | fit: at least 4 starts per fit, exactly one selected start, and it converged | PASS | fits 14, minimum starts 7 |
| 17 | fit: nested bounds, the negative log-likelihood does not worsen as the cap grows | PASS | [True, True, True, True] |
| 18 | future fit: two single-Gamma priors (one per background), cap fixed at 150, inside the bounds | PASS | a = [9.9663, 10.6826] |
| 19 | EB05: 4,212 numerical root-finding records, all converged, CDF residual <= 1e-8 | PASS | max residual 4.14e-15, max iterations 15 |
| 20 | EB05: every root lies inside its stored adaptive bracket | PASS | widest bracket 1 in log units |
| 21 | EB05: the posterior CDF recomputed with scipy.stats.gamma.cdf equals 0.05 at every stored quantile (12 configurations) | PASS | max /F - 0.05/ = 4.25e-15 |
| 22 | EBGM: stored log EBGM equals the posterior mean of log lambda (digamma form, not the arithmetic mean) | PASS | max deviation 0 |
| 23 | EBGM: log EBGM equals the posterior expectation of log lambda by numerical integration (25 pairs, double Gamma, BiCM, cap 150) | PASS | max deviation 1.07e-13 |
| 24 | rankings: 48 full ranking files, 24 per task | PASS | {'4M1X': 24, '5M': 24} |
| 25 | rankings: 15,504 (5M) and 33,915 (4M1X) rows per file, every candidate scoreable | PASS | {'5M': 15504, '4M1X': 33915} |
| 26 | candidates: counts, five distinct elements, no duplicates, ten distinct edges inside each candidate, 6 MM + 4 MN for 4M1X | PASS | {'5M': 15504, '4M1X': 33915} |
| 27 | rankings: 4M1X score equals 0.6 x MM mean + 0.4 x MN mean (max deviation <= 1e-12) | PASS | 4.4e-16 |
| 28 | candidates: hand example (six MM scores 1, four MN scores 0) gives 0.6 for every 4M1X candidate, not 0.2 | PASS | min 0.600 max 0.600 |
| 29 | rankings: all 48 files recomputed from the training pair scores (mean of ten log scores, weakest-edge score) | PASS | max deviation 5e-12 |
| 30 | rankings: the named weakest pair carries the stated weakest score, and display order is non-increasing in score | PASS | name mismatches 0, order violations 0 |
| 31 | future: four fixed targets x 351 pairs, all valid, one window (2025+ including 2027) | PASS | ['T2_BiCM_EB', 'T2_BiCM_c05', 'T2_Simple_EB', 'T2_Simple_c05'] |
| 32 | future: EB targets = psi(a+C) - log(b+E) with the single cap-150 future prior; c=0.5 targets = log((C+0.5)/(E+0.5)) | PASS | max deviation 7.57e-12 |
| 33 | future: C_future equals the co-occurrence recomputed from the 1,655 Excel records dated 2025+; zero-co-occurrence pairs are kept | PASS | records 1655, pair totals {'MM': 2442, 'MN': 2541, 'NN': 292}, pairs with C=0: 63 |
| 34 | future: candidate targets are the mean of the same ten pair targets (5M 15,504 and 4M1X 33,915 candidates, four targets) | PASS | rows 197676, max deviation 4.9e-12 |
| 35 | metrics: row counts T2 384 / popularity 96 / affinity per seed 3840 / affinity summary 192, none NA | PASS | (384, 96, 3840, 192) |
| 36 | evaluation ids: 351 common pairs (190 / 140 / 21), all 15,504 and 33,915 candidates common, no short seed list | PASS | id hashes 24e23a8e / 3e8a5b11 / 2a15f167 |
| 37 | affinity: 20 common seed lists in every MM and MN summary row (at least 4 partners each) | PASS | summary rows 192 |
| 38 | metrics: T2 Spearman recomputed with scipy.stats.spearmanr (average ranks) for 4 configurations x MM/MN/5M/4M1X | PASS | max deviation 4.98e-13 |
| 39 | metrics: training-popularity correlation recomputed the same way, popularity from training counts only | PASS | max deviation 4.68e-13 |
| 40 | metrics: per-seed affinity and the equal-weight macro average recomputed independently (MM and MN, 20 seeds each) | PASS | max deviation 4.29e-13 |
| 41 | baselines: paper cosine equals the explicit mean of all pairwise record cosines (metal and non-metal channels; 8 pairs on the training data) | PASS | max deviation 4.48e-13 |
| 42 | baselines: binary cosine C/sqrt(n_i n_j) and popularity log n_i + log n_j recomputed from the 6,235 training records | PASS | max deviation 4.94e-11 |
| 43 | baselines: 6 full ranking files (3 baselines x 5M / 4M1X, all candidates) recomputed as the mean of ten raw edge scores | PASS | files 6, max deviation 8e-11 |
| 44 | baselines: T2 Spearman recomputed with scipy (2 targets x 3 baselines x 4 categories); no NA; main affinity seed lists unchanged | PASS | max deviation 5.73e-09 |
| 45 | baselines: adding the baselines left all main result files byte-identical (SHA-256 snapshot taken before) | PASS | 77 files unchanged |
| 46 | baselines: scores depend only on training records (flipping every 2025+ cell leaves them unchanged) | PASS |  |
| 47 | tests: the pytest suite passes | PASS | 16 passed, 1 warning in 2.31s |
| 48 | isolation: replacing the content of all 2025+ records by random 0/1 changes neither the training outputs nor the 48 ranking files (SHA-256) | PASS | future cells changed 22405, training files identical True, ranking files identical True |

## 补充信息（不是通过或失败项）

- fits_touching_a_bound: ["bicm/double/cap50: a2_at_hi", "bicm/double/cap150: a2_at_hi", "bicm/double/cap500: a2_at_hi", "simple/double/cap50: a2_at_hi", "simple/double/cap150: a2_at_hi", "simple/double/cap500: a2_at_hi"]
- single_gamma_parameters_identical_across_caps: true
- pairs_with_EB05_above_EBGM_no_assertion_made: {"A_BiCM_SG_cap50": 0, "A_BiCM_SG_cap150": 0, "A_BiCM_SG_cap500": 0, "B_BiCM_MGPS_cap50": 0, "B_BiCM_MGPS_cap150": 0, "B_BiCM_MGPS_cap500": 0, "C_Simple_SG_cap50": 0, "C_Simple_SG_cap150": 0, "C_Simple_SG_cap500": 0, "D_Simple_MGPS_cap50": 0, "D_Simple_MGPS_cap150": 0, "D_Simple_MGPS_cap500": 0}

## 失败与修复记录

- Diagnostic printouts during the build used a %.3g format, so pair totals appeared as 9570, 1280 and 2440; the full-precision values (9566, 1285, 2442) agree exactly with the degree identity. This was a display issue, not a calculation error; saved diagnostics are full precision.
- Before the evaluation stage the training files, the 48 ranking files and the future-target files were re-hashed and found unchanged.
- Apart from the display issue above, no numerical defect had to be repaired during this build (the table above is authoritative).

## 本轮刻意不做的内容

- Resampling rank stability, bootstrap, rolling windows, ALS / WALS / HeatS / ProbS, three-tier affinity, AP / AUC / Top-k hit rates, significance tests and performance prediction were deliberately not implemented. On 2026-11-20 the user asked for three supplementary baselines (paper cosine, binary cosine, pure popularity); they live in results/baselines, are evaluated on the same four targets, and did not change any main output.

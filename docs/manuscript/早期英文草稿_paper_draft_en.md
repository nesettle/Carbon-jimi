# Popularity-Aware Empirical Bayes Scoring of Literature-Derived Element Compatibility for Carbon-Supported High-Entropy Electrocatalysts

*Draft skeleton, 2026-11-22. Every number in the final text must be copied from the result files of the integration project (results/ and results/baselines/); nothing is quoted from memory or from earlier reports.*

<!-- THESIS: Element-compatibility scores built on literature co-occurrence similarity largely follow how often elements are studied. Scoring compatibility as a shrunk excess over a background expectation removes most of that dependence and agrees better with the excess co-occurrence seen in later literature. The claim is limited to literature co-occurrence; it is not a claim about synthesis success, stability or HER activity. -->

<!-- MINI-OUTLINE: (1) Problem: cosine-type scores mix popularity and low-count noise. (2) Method: background expectation (simple independence or block-wise BiCM with a pair-count correction) + Gamma-Poisson shrinkage (single Gamma or two-Gamma MGPS) -> log EBGM and EB05 per element pair -> ten-edge mean for 5M and 4M1X candidates. (3) Protocol: train on records dated 2024 or earlier (6,235), evaluate on 2025+ (1,655, incl. 21 dated 2027); four fixed future targets; T2 Spearman, partner affinity, popularity correlation. (4) Evidence: comparison with popularity, paper cosine and binary cosine; background and prior ablations; EBGM vs EB05; shape-cap sensitivity. (5) Limits: retrospective, same-family target, no intervals or significance tests, no performance labels. -->

## Abstract

Literature-derived element compatibility can narrow the composition space of carbon-supported high-entropy alloy electrocatalysts for the hydrogen evolution reaction (HER), but the two cosine-type pair scores we examine (the reduced paper cosine and the binary cosine) largely follow how often elements are studied: on 6,235 training records they correlate with training popularity at 0.65 to 0.93, so a high score does not necessarily mean compatibility. We start from the view that compatibility should measure the excess of co-occurrence over a background expectation, shrunk for pairs with little evidence. On a background given by independence or by a block-wise bipartite configuration model (BiCM), a single-Gamma or two-Gamma (MGPS) empirical-Bayes model gives each element pair a posterior geometric mean (EBGM) and a 5% posterior quantile (EB05) obtained by numerical root finding, and the mean of ten pair scores ranks 5M and 4M1X candidates. We predict from records dated 2024 or earlier and evaluate retrospectively against four fixed targets built from 1,655 records dated 2025 or later: all 24 configurations (combinations of method, shape cap and score type) exceed the best of three baselines in all 24 comparison cells, by margins of 0.019 to 0.180, and log EBGM of the BiCM-based methods correlates with training popularity between −0.058 and 0.067. Further comparisons show that the advantage of the BiCM background depends on the target (on 5M it is 0.098, 0.037, 0.064 and 0.003 under the four targets), that under the two empirical-Bayes targets the mixture prior gives no visible gain for log EBGM (differences between −0.003 and 0.008), that log EB05 brings the popularity dependence back (correlation 0.32 to 0.63), and that changing the shape cap from 50 to 500 leaves the rank correlation of candidate rankings at 1.000 to three decimals, with at most one of the 20 leading candidates changing. Our conclusions are limited to agreement with later literature co-occurrence: the evaluation is retrospective, predictions and targets are statistics of the same family, there are no intervals or significance tests, and there are no performance labels, so we make no claim about synthesis success, stability or HER activity.

## 1 Introduction

Literature-derived element compatibility is increasingly used to narrow the composition space of carbon-supported high-entropy alloy (HEA) electrocatalysts for the hydrogen evolution reaction (HER). Choosing five elements from twenty metals already gives 15,504 combinations (the 5M task), and choosing four metals plus one non-metal from seven gives 33,915 more (the 4M1X task); this is far more than first-principles screening or periodic-table heuristics can cover (Jiao et al., 2026). A recent framework therefore extracts elements from abstracts with language models, scores each element pair by the cosine similarity of the record contexts in which the two elements appear, and ranks candidate combinations by the mean pair score (Jiao et al., 2026).

Cosine-type scores, however, do not measure compatibility alone; the reduced paper cosine and the binary cosine that we examine largely follow how often elements are studied. When two elements both appear in many records, their record contexts overlap even if they co-occur no more often than their frequencies imply. When an element appears in few records, its context rests on a handful of extractions, so a few co-occurrences can dominate its scores. On the 6,235 training records used here, a reduced version of the cosine score (metal and non-metal channels, no carbon-structure channel) correlates with log-popularity at 0.65 for metal–metal pairs, 0.73 for metal–non-metal pairs, 0.73 for 5M candidates and 0.79 for 4M1X candidates, and every one of its 20 top-ranked 5M candidates contains both Ni and Co. Validating such scores by whether a recommended combination is reported later is confounded in the same way, because popular elements are reported more often; we do not run that check in this study.

We therefore score an element pair by how far its co-occurrence exceeds a background expectation, shrunk toward a population-level prior. The background is either the independence expectation n_i n_j / N or a block-wise bipartite configuration model (BiCM) with a within-block pair-count correction that respects how many metals and non-metals each record contains. Observed counts and background expectations enter a Gamma–Poisson empirical-Bayes model with either a single Gamma prior or the two-component mixture of the Multi-item Gamma Poisson Shrinker (MGPS; DuMouchel, 1999). Each pair receives the log of the posterior geometric mean (log EBGM) and the log of the 5% posterior quantile (log EB05), the latter obtained by numerical root finding of the posterior distribution function. A candidate is scored by the mean of its ten pair scores, so 5M and 4M1X candidates are ranked by one rule.

The two steps address the two failure modes separately. The background removes the part of a co-occurrence count that popularity already explains, and the shrinkage pulls pairs with little evidence toward the population level instead of reporting their raw ratio. Accordingly, log EBGM from the BiCM-based methods correlates with training popularity between −0.058 and 0.067 across metal–metal pairs, metal–non-metal pairs and both candidate types, whereas the conservative log EB05 summary correlates between 0.40 and 0.63, because a pair with more evidence receives a smaller downward adjustment and more evidence mostly means a more popular pair.

We evaluate retrospectively. Predictions use only the 6,235 records dated 2024 or earlier. They are compared with four fixed targets built once from the 1,655 records dated 2025 or later (including 21 dated 2027): two empirical-Bayes excess-co-occurrence targets, one under each background, and two smoothed log-ratio targets. We report the Spearman correlation with the future target (T2 Spearman), a partner-ordering affinity computed for each seed metal, and the correlation with training popularity as a diagnostic. All 24 configurations of four methods, three Gamma shape caps and two score types exceed the best of three baselines (pure popularity, the reduced cosine score, and the binary cosine score) in all 24 comparison cells, by margins of 0.019 to 0.180. Three further results qualify this. The advantage of the BiCM background over independence on 5M candidates is +0.098, +0.037, +0.064 and +0.003 under the four targets, so it depends on how the future target is defined. Under the two empirical-Bayes targets the two-Gamma mixture gives no visible gain for log EBGM (differences between −0.003 and +0.008, and between −0.005 and +0.013 over all four targets) and raises the EB05 summary of candidates by 0.024 to 0.036. Changing the shape cap from 50 to 500 leaves candidate rankings unchanged to three decimals.

The prediction and the future target are statistics of the same family (excess co-occurrence over a background), the 2025+ records had been inspected before this study, and we report no intervals or significance tests. Our claims are therefore limited to agreement with later literature co-occurrence and say nothing about synthesis success, stability or HER activity. Our contributions are:

1. We quantify how strongly a reduced paper cosine score and a binary cosine score follow element popularity on 6,235 training records, for pairs and for both candidate types.
2. We give a scoring pipeline (background expectation, bounded empirical-Bayes shrinkage, EBGM and numerically solved EB05, ten-edge candidate scores) and a retrospective protocol with four fixed future targets, shared evaluation identifiers and one ten-edge index for scores and targets.
3. We report which design choices matter and which do not: the background choice depends on the target, under the two empirical-Bayes targets the mixture prior gives no visible gain for log EBGM, the EB05 summary brings popularity back, and changing the shape cap from 50 to 500 leaves the rank correlation of candidate rankings at 1.000 to three decimals.

*Citation note: the references above are named from the project record and must be checked against the original sources before submission.*

## 2 Related Work

Our study draws on three lines of work: literature-based prediction of compatible elements and materials, the dependence of such predictions on popularity, and association measures that compare observed counts with expected counts.

**Literature-based materials discovery.** Unsupervised word embeddings trained on materials-science abstracts have been used to rank candidate materials for a property years before they were reported (Tshitoyan et al., 2019), and related text-mining work has addressed high-entropy alloy design (Pei et al., 2023) and electrocatalyst screening (Zhang & Stricker, 2025). CarbonCat-LLMs replaces word embeddings with structured extraction by language models and scores an element pair by the mean cosine similarity between the record contexts of the two elements; candidates are ranked by the mean pair score (Jiao et al., 2026). That pair score is the dot product of two mean unit vectors, so it contains neither an expected co-occurrence nor a measure of how much evidence supports a pair. We keep the pair-to-candidate aggregation and replace the pair score. We do not compare against embedding-based methods; our baselines are cosine-type scores computed from the same extracted table.

**Popularity in the prediction of research directions.** Work on predicting scientific connections reports that such predictors largely anticipate where researchers will direct their attention. Sourati and Evans (2023) argue this and propose recommending hypotheses that avoid crowded areas; concept-network predictions of research trends (Krenn & Zeilinger, 2020) and analyses of the Science4Cast competition, which report that new concept links arise mostly between already popular concepts, point the same way. Recommender systems offer related tools. Item-based collaborative filtering with cosine similarity (Sarwar et al., 2001) is the family closest to the CarbonCat score; the HeatS/ProbS hybrid (Zhou et al., 2010) moves between popular and unpopular items with one parameter; and shrinking the similarity of weakly supported pairs toward zero (Bell & Koren, 2007) addresses noise. These tools tilt a ranking toward or away from popular items, whereas we define the expected co-occurrence explicitly and score the excess over it, and our shrinkage target is a population-level ratio rather than zero. Our evaluation also differs: it does not ask whether a pair is reported later, which popularity predicts well, but whether its excess over the background reappears in later literature.

**Observed-versus-expected association.** Pharmacovigilance faces the same structure: common drugs and common events produce large counts, and rare pairs produce unstable ratios. The Multi-item Gamma Poisson Shrinker (DuMouchel, 1999) compares each observed count with the count expected under independence, places a Gamma or two-Gamma mixture prior on the ratio, and reports the posterior geometric mean (EBGM) and a lower posterior quantile (EB05). Bipartite configuration models supply expected counts that preserve the degree of every element and every record (Saracco et al., 2015). Both ingredients are established. What we add is their combination for element compatibility, adaptations to the structure of extracted records (block-wise degree classes with a pair-count correction, bounded Gamma shapes, EB05 by numerical root finding), and a retrospective protocol with fixed future targets.

*Citation note: the works above are named from the project record and have not been checked against the original sources in this session; verify authors, years and the statements attributed to Pei et al. (2023), Zhang & Stricker (2025) and the Science4Cast analysis before submission. Squartini & Garlaschelli's configuration-model papers and a 2026 Nature Machine Intelligence paper on language-model concept graphs for materials research directions were noted earlier but not read, and should be checked for overlap.*

## 3 Method

### 3.1 Overview and data

The method scores how far the co-occurrence of two elements exceeds a background expectation, shrinks that excess toward a population-level prior, and averages pair scores into candidate scores. Given a table of element-set records extracted from HER literature, the task is to score every element pair and to rank two candidate families: 5M (five of 20 metals; 15,504 candidates) and 4M1X (four of 20 metals plus one of 7 non-metals; 33,915 candidates). Only records dated 2024 or earlier may be used for prediction. We replace the cosine pair score of earlier work with the shrunk excess and keep the pair-to-candidate aggregation as the mean over ten pair scores.

The pipeline has four steps, one per following subsection. Section 3.2 computes the background expectation E_ij of each pair under one of two background models. Section 3.3 turns the observed count C_ij and E_ij into a posterior of the excess ratio with a Gamma–Poisson model and reads off log EBGM and log EB05. Section 3.4 averages the ten pair scores of each candidate and ranks the candidates. Section 3.5 lists parameter bounds, optimiser settings and numerical checks. Two backgrounds and two priors give four methods: A (BiCM background, single Gamma), B (BiCM background, two-Gamma MGPS), C (independence background, single Gamma) and D (independence background, two-Gamma MGPS).

**Data and notation.** The input is one worksheet of 7,890 records with 40 columns, of which 27 are binary element indicators. We arrange them in a fixed order: the 20 metals Ni, Mo, Co, Fe, Ru, Pt, Cu, W, Ti, Pd, Mn, V, Zn, Rh, Au, Ce, Ag, Cr, Ir, Sn first, then the 7 non-metals S, N, P, Se, B, Te, F. For a window of N records with indicator matrix X, n_i = sum_r X_ri is the number of records containing element i, and C_ij = sum_r X_ri X_rj is the number of records containing both i and j (i < j). The 27 elements form 351 pairs: 190 metal–metal (MM), 140 metal–non-metal (MN) and 21 non-metal–non-metal (NN). Elements outside the 27-element vocabulary stay in the table for traceability but not in the matrix.

**Windows.** Records dated 2024 or earlier form the training window (6,235 records), and records dated 2025 or later form the future window (1,655 records: 910 from 2025, 724 from 2026 and 21 from 2027). All 27 elements occur in both windows. In the training window 39 of the 351 pairs never co-occur; in the future window 63 do not. We keep these pairs, because an expected count that is not matched by any observed co-occurrence is evidence that the shrinkage model needs.

**Unit of observation.** A record is one extracted element set and is not necessarily an independent paper. The table holds 7,464 distinct non-null DOIs, 5 rows with a null DOI, and 285 DOIs shared by several records. We do not merge records by DOI, because a union would create co-occurrences that no single record contains, and we perform no further deduplication or row deletion. The consequence is that records from one paper can inflate counts, which we return to in Section 6.

**Temporal isolation.** Counts, backgrounds, priors, pair scores, candidate rankings and the popularity diagnostic used for prediction all come from the training window. The future window enters only the evaluation (Section 4.1). To check this, we replaced the content of every 2025+ record by random 0/1 values and re-ran the prediction stage: the training outputs and all 48 ranking files were byte-identical by SHA-256.

*Data note: the authors should state the origin and licence of the extraction table before submission; this draft does not assert either.*

### 3.2 Background expectation of co-occurrence

**Motivation.** A raw co-occurrence count C_ij mixes two things: how often elements i and j are studied at all, and whether they are combined more often than that. To isolate the second, we need an expected count E_ij for a world in which elements have no preference for each other beyond their frequencies and the composition of each record. We use two such backgrounds, because the background fixes what a ratio of 1 means and we do not know in advance which one later literature follows.

**Independence background.** The first background uses element frequencies only: E_ij = n_i n_j / N, with N the number of records in the window. It ignores that a record holding k elements of one block (metals or non-metals) contributes exactly k(k−1)/2 pairs inside that block, so a record with a single metal contributes none. On the training window the 190 metal–metal pairs are observed 5,840 times in total, which equals the sum over records of k_r(k_r−1)/2, whereas the independence expectation sums to 8,251.9 (1.41 times the observed total). For metal–non-metal pairs the expectation sums to 10,761.0 against 9,566 observed (1.12 times), and for non-metal pairs to 2,250.2 against 1,285 (1.75 times). Of the 6,235 training records, 2,506 (40.2%) contain exactly one metal. Under this background a ratio of 1 is therefore not the average ratio, and the fitted single-Gamma prior has mean 0.770 under independence against 0.942 under the BiCM background (Section 5.2).

**Block-wise BiCM background.** The second background keeps the number of metals and of non-metals in every record. We fit the metal block and the non-metal block separately. For block B, let k_r be the number of elements of B in record r. The probability that record r contains element i is p_ri = x_k y_i / (1 + x_k y_i), where x_k depends only on the degree class k of the record and y_i only on the element. The parameters are solved by fixed-point iteration so that the expected row degrees equal k_r and the expected column sums equal n_i. We stop on these residuals, not on the change of the parameters: the maximum row-degree residual and the maximum standardised column residual |expected − observed| / max(1, observed) must both fall below 1e-13 (the acceptance threshold is 1e-6). On the training window this took 42 iterations for the metal block and 106 for the non-metal block, with residuals of 9.9e-14 and 1.1e-13. Records of the same degree class share one row of probabilities, so the grouped fit and the per-record expectation coincide; a unit test compares the grouped computation with an explicit loop over records.

**Pair-count correction inside a block.** Independent Bernoulli indicators with probabilities p_ri imply a number of pairs that differs from k_r(k_r−1)/2, because the record holds exactly k_r elements and its indicators are negatively dependent. We rescale each record by u_r = k_r(k_r−1) / (k_r² − sum_i p_ri²) for k_r ≥ 2 and u_r = 0 otherwise. This follows from sum_i p_ri = k_r, which gives sum over i<j of p_ri p_rj = (k_r² − sum_i p_ri²)/2. The expected count inside a block is E_ij = sum_r u_r p_ri p_rj. Records with one element of the block contribute nothing to E_ij. For metal–non-metal pairs we use E_ij = sum_r p^M_ri p^X_rj, without correction, because the two indicators belong to different blocks, and the metal and non-metal degrees are paired record by record.

**Technical advantage and checks.** With the correction the expected pair totals equal the observed totals up to numerical precision: relative residuals are at most 1.9e-15 for metal–metal, metal–non-metal and non-metal–non-metal pairs on the training window, and the same holds on the future window. For three pairs the two backgrounds give E_ij of 3.118 (BiCM) against 3.570 (independence) for Pd–Au with C = 16, 499.33 against 799.83 for Ni–Co with C = 756, and 49.87 against 68.34 for Pd–Mo with C = 22. For Ni–Co this moves the ratio C/E from 0.95 to 1.51.

**What the correction is not.** The factor u_r matches the total pair count of each record; it is a moment correction, not the exact conditional distribution given the degrees, under which the marginal probabilities would no longer be p_ri. We therefore do not claim that every single pair is exactly calibrated. Whether this background gives better rankings than independence is an empirical question that Section 5.2 answers; we do not assume it.

**Eligibility of pairs.** Pairs with C_ij = 0 are kept. A pair with E_ij = 0 and C_ij > 0 would signal an error in the background or in the indexing and would stop the run; a pair with E_ij = 0 and C_ij = 0 would be flagged and excluded. We apply no threshold on C or E. All 351 pairs are eligible in both windows under both backgrounds, E_ij is positive for all of them (smallest values: 0.706 under independence and 0.587 under BiCM in the training window; 0.144 and 0.117 in the future window), and no pair has C_ij above min(n_i, n_j).

### 3.3 Empirical-Bayes shrinkage: EBGM and EB05

**Motivation.** A raw ratio C_ij / E_ij is an unstable estimate of excess co-occurrence when E_ij is small. In the training window the smallest expected counts are 0.587 under the BiCM background and 0.706 under independence; for such a pair one more or one fewer co-occurrence moves the ratio by 1/E_ij, which is at least 1.4. We therefore score the posterior distribution of the ratio instead of the ratio itself, so that pairs with little evidence are pulled toward a population-level value and a point score (EBGM) and a conservative score (EB05) come from one model.

**Model.** Let λ_ij be the excess ratio of pair (i, j), where λ_ij = 1 means co-occurrence at the background level. We assume C_ij | λ_ij ~ Poisson(E_ij λ_ij) and give λ_ij a Gamma prior in shape–rate form, Gamma(a, b), with mean a/b and variance a/b². Integrating λ_ij out gives a negative-binomial marginal, P(C = c) = Γ(a+c) / (Γ(a) c!) · (b/(b+E))^a · (E/(b+E))^c, and the posterior is Gamma(a + C, b + E). The two-Gamma prior (MGPS) is a mixture with weight w on component 1 and 1 − w on component 2, ordered so that component 1 has the smaller prior mean. Its marginal is the corresponding mixture of negative binomials, and its posterior is a mixture of Gamma(a_k + C, b_k + E) whose weights Q_k are the prior weights multiplied by the marginal probability of the observed count under component k and normalised to sum to 1.

**Prior fit.** Each prior is fitted by maximising the marginal likelihood of the observed counts over all eligible pairs of the training window, with metal–metal, metal–non-metal and non-metal–non-metal pairs pooled (351 pairs). One prior is shared by all pair categories; a separate fit for the non-metal block would rest on 21 pairs. Two backgrounds, two prior families and three Gamma shape caps give 12 fitted priors; Section 3.5 gives the bounds and the optimiser. The single-Gamma shape does not reach any bound, so its fit does not depend on the cap beyond optimiser tolerance (about 4e-8 in the scores of method A). On the training window the single-Gamma prior has a = 4.2726 and b = 4.5344 under the BiCM background (prior mean 0.942) and a = 4.0343 and b = 5.2415 under independence (prior mean 0.770). The lower prior mean under independence is consistent with the overestimated expectations described in Section 3.2.

**Shrinkage as a weighted average.** For a single-Gamma fit the posterior mean is (a + C)/(b + E) = [b/(b + E)] · (a/b) + [E/(b + E)] · (C/E), a weighted average of the prior mean and the raw ratio with weight E/(b + E) on the data. Under the BiCM single-Gamma fit b = 4.5344, so a pair whose expected count is well below 4.5 is moved mostly toward the prior mean, whereas a pair whose expected count is in the hundreds keeps essentially its own ratio. We do not score the posterior mean; the identity only shows what the shrinkage does.

**EBGM.** We score a pair by log EBGM = E[log λ_ij | C_ij, E_ij], the log of the posterior geometric mean. For a Gamma(α, β) distribution E[log λ] = ψ(α) − log β, with ψ the digamma function. A single-Gamma fit therefore gives log EBGM = ψ(a + C) − log(b + E), and a two-Gamma fit gives the Q-weighted sum over components of ψ(a_k + C) − log(b_k + E). All scores use natural logarithms, so the arithmetic mean of ten pair scores in Section 3.4 is the log of a geometric mean of ten ratios.

**EB05.** The conservative score is log EB05, the log of the 5% posterior quantile q. It solves F(q) = 0.05, where F is the posterior distribution function, the Q-weighted sum over components of the regularised lower incomplete gamma function P(a_k + C, (b_k + E) q). We solve for t = log q: the root is bracketed adaptively by expanding the interval until F(e^t) − 0.05 changes sign, and Brent's method then finds it. There is no sampling, no fixed search interval, no floor on E, and no assertion on the order of EB05 and EBGM. We store the bracket, the iteration count and the residual |F(q) − 0.05| for every score. All 4,212 pair-score rows (4 methods × 3 caps × 351 pairs) converged, and the largest residual is 4.1e-15 against an acceptance threshold of 1e-8.

**Why EB05 follows the amount of evidence.** For a Gamma(α, β) posterior the standard deviation of log λ is the square root of ψ'(α), which is approximately 1/√α. The log distance between EBGM and EB05 of a single-Gamma fit is therefore approximately 1.645/√(a + C) when a + C is large enough for the normal approximation to hold, so a pair with more co-occurrences receives a smaller downward adjustment. Because counts grow with element frequency, this adjustment favours popular pairs. We report the consequence in Sections 5.1 and 5.3: across the four methods, log EB05 correlates with training popularity between 0.32 and 0.63 for the pair categories and candidate types, whereas log EBGM correlates between −0.257 and 0.143. For single-Gamma fits the gap depends on C alone, and Section 5.3 checks on the 351 pair scores that it falls as C grows (rank correlation −0.999 for methods A and C). The approximation itself is an explanation of the mechanism, not a separate test.

**Technical advantage.** The posterior is available in closed form, so scoring is deterministic and reproducible, and the only numerical step is the root of one monotone function. One posterior serves both scores, and single-Gamma and two-Gamma priors share the same interface, so methods A to D differ only in the background and the prior and not in how scores are read off.

**What the model does not provide.** First, pair counts are not independent: one record contributes to many pairs, and records from one paper can contribute several times (Section 3.1). The marginal likelihood treats pairs as independent draws, so it is a working likelihood, and EB05 is a model-based summary without a coverage guarantee. Second, E_ij is treated as known, so uncertainty in the background does not enter the posterior. Third, pairs are assumed exchangeable within one prior, although the three pair categories may differ. Fourth, the high component of the two-Gamma prior takes a shape equal to the cap in all six fits and carries a weight of about 2.2% to 2.6% (roughly 8 to 9 of 351 pairs), so its shape is set by the cap and not by the data; we assign it no chemical meaning, and Section 5.2 reports what it changes in the scores.

### 3.4 From pair scores to candidate rankings

**Motivation.** The task asks for a ranking of whole combinations, not of pairs. A combination of five elements has ten pairwise relations, and we want one rule that treats 5M and 4M1X candidates in the same way, that can be computed from the pair scores of Section 3.3 without further fitting, and that does not let one strong pair hide weak ones without saying so. We keep the mean over ten pair scores used by earlier work (Jiao et al., 2026) and add a record of the weakest edge to every ranked candidate.

**Edge sets.** A 5M candidate has five metals and therefore ten metal–metal edges. A 4M1X candidate has four metals and one non-metal x, and therefore six metal–metal edges among the metals and four metal–non-metal edges between each metal and x. Every candidate has exactly ten edges. The 5M task has 15,504 candidates (5 of 20 metals) and the 4M1X task has 33,915 (4 of 20 metals times 7 non-metals). A validation step checks the candidate counts, that the ten edges of every candidate are distinct, and that the edge categories are ten MM for 5M and six MM plus four MN for 4M1X. Non-metals are indexed in the global 27-element order, so an offset error between the metal and non-metal blocks would be caught by this check.

**Candidate score.** For method m, shape cap c and score type s (log EBGM or log EB05), the score of a candidate is the arithmetic mean of the ten pair scores of its edges, S = (1/10) · sum over its ten edges of s_ij. Each edge has weight 1/10, so the four metal–non-metal edges of a 4M1X candidate carry 40% of its score. All pairs of one method share one prior (Section 3.3), so MM and MN edge scores are on a common scale. Because the pair scores are logarithms, S is the log of the geometric mean of ten posterior summaries. For log EB05 this is the log of the geometric mean of ten pair-level 5% quantiles. It is not a quantile of any distribution of the candidate, and we call it the pair-EB05 summary of the candidate, not a lower bound of the combination.

**One edge index.** The ten pair identifiers of every candidate are stored once in a candidate catalogue. The same index is used to average the training pair scores, to average the future pair targets (Section 4.1), to compute the baselines (Section 4.3) and to look up the weakest edge. This guarantees that a method and a target differ only in the pair values and never in which pairs a candidate contains.

**Ranking.** Within each task, candidates are sorted by S in decreasing order and ties receive the average rank. The 5M and 4M1X tasks are ranked separately, because their edge mixes differ and their scores are not meant to be compared across tasks. Two tasks, four methods, three shape caps and two score types give 48 complete rankings, none truncated. Each ranking row stores the candidate, its ten edge identifiers, S, the rank, the weakest edge (the edge with the smallest pair score among the ten) with its score, and, for 4M1X, the means of the MM and MN edge scores separately. We apply no hard filter on the weakest edge: it is reported, not used to reorder or remove candidates.

**Technical advantage.** The rule is identical for both tasks and is linear in the pair scores, so a candidate score can be decomposed exactly into its edge contributions and into an MM part and an MN part. Fixing the edge index and the tie rule leaves the pair score as the only element that varies between methods, which is what the comparisons in Section 5 need. Reporting the weakest edge makes it visible when a high mean hides one poorly supported relation, which is how we read the 4M1X results in Section 5.5.

**What the aggregation does not provide.** First, the ten edges of a candidate share elements and often share records, so they are not independent observations, and S carries no joint probability or confidence statement. Second, the equal weights are a convention inherited from earlier work and were not tuned, on the training window or on the future window. Third, the score contains no information about stoichiometry, the carbon support, cost or synthesis route, and a non-metal in a 4M1X candidate is not necessarily a dopant in the underlying records. Fourth, the baselines of Section 4.3 are not logarithms, so for them the candidate score is the mean of ten raw edge scores, which keeps the aggregation step the same while leaving each baseline's own scale untouched.

### 3.5 Implementation details

**Motivation.** The scores of Section 3.3 depend on fitted priors and on a numerically solved quantile, and the backgrounds of Section 3.2 depend on an iterative solver. Their values are only as reliable as the bounds, the stopping rules and the checks around them, and a mixture prior in particular can fit the counts by letting one component degenerate. This subsection fixes every bound, setting and check before any future-window result is computed, and states what the checks do and do not establish.

**Fixed configuration.** All research choices are written in one configuration file and were not tuned on the 2025+ results: the four methods, the shape caps 50, 150 and 500 with 150 fixed in advance as the reference cap, the four future targets, the ten-edge aggregation and the metrics. The configuration records the SHA-256 prefix of the input table (2aa47afc0d6ecb02) and the expected row counts of both windows, and the run compares them with the file it reads. The two caps other than 150 serve only as sensitivity checks, and no method, cap or score type is selected with a future-window metric.

**Parameter bounds.** The shape of every Gamma component is bounded to [0.05, cap], the rate to [0.001, 1000] and the mixture weight to [0.01, 0.99]. The lower bounds keep the likelihood finite for pairs with C = 0. The upper shape bound keeps the high component of the mixture from collapsing to a point mass, so the cap is a modelling constraint and not an estimate. The single-Gamma prior uses the same shape and rate bounds. The future targets of Section 4.1 use single-Gamma priors fitted under the same bounds with the cap fixed at 150.

**Optimisation.** The objective is the negative log marginal likelihood of Section 3.3, a negative binomial for one Gamma and a two-component mixture of negative binomials for MGPS. We minimise it with L-BFGS-B (at most 5,000 iterations) over log shape, log rate and logit weight, and the bounds are imposed on these coordinates themselves. We do not clip parameters inside the objective or after the fit, because clipping would make the reported optimum differ from the likelihood that was evaluated. Each fit starts from fixed starting points plus seeded random starting points (base seed 20261112), between 7 and 8 per fit with a required minimum of 4, and the optimum of the preceding cap is added as a warm start when the caps are fitted in increasing order. Every start is stored with its objective value and convergence flag, and the fit keeps the start with the lowest objective. After the fit the two components are ordered by prior mean, from small to large, and the weight is exchanged accordingly, so that component labels can be compared across caps.

**Checks on the fitted priors.** For each of the 12 fits we record whether any parameter lies on a bound and whether the two components coincide. The single-Gamma fits lie in the interior for both backgrounds. In all six two-Gamma fits the shape of the high component lies on the cap, which is why we do not interpret that component (Section 3.3), and the two components never coincide. Because a larger cap contains the feasible set of a smaller one, the optimal negative log-likelihood must not increase with the cap, and it does not: under the BiCM background it is 1170.2764, 1170.0532 and 1169.9655 for caps 50, 150 and 500, and under independence 1174.5471, 1174.3481 and 1174.2737; the single-Gamma values are 1177.3083 (BiCM) and 1183.2393 (independence).

**Checks on the scores.** The BiCM solver stops only when the row-degree and column-degree residuals are below 1e-13 and the pair totals agree with the observed totals (Section 3.2). The quantile solver stores the bracket, the iteration count and the distribution-function residual for every score (Section 3.3). Beyond these, the project has 16 unit tests (among them a comparison of the grouped BiCM computation with an explicit loop over records, and checks of the EB05 root against the distribution function) and a validation script that runs 48 acceptance checks on the output files; all pass. Adding the baselines of Section 4.3 after the main run left the hashes of all 77 main output files unchanged, and the temporal-isolation test of Section 3.1 showed that prediction does not read the content of 2025+ records.

**Reproducibility.** The pipeline runs from one entry point with one configuration file in four stages (data audit, prediction, evaluation, baselines), followed by the validation script. It uses Python 3.12 with numpy, pandas, scipy, openpyxl, pyyaml and pytest. The run manifest stores the full hashes of the input, the source documents and the code the pipeline was derived from, and Appendix A lists the commands and the output files.

**What these checks do not show.** First, multistart optimisation lowers the risk of a poor local optimum but does not prove that the reported optimum is global. Second, the validation checks establish that the code agrees with its specification and that the outputs are internally consistent; they do not establish that the specification is the right model for literature co-occurrence. Third, the temporal-isolation test shows that the prediction code does not read future content, but it cannot undo the fact that the 2025+ records had been inspected before this study (Section 6). Fourth, the bounds and the reference cap were fixed in advance, yet they remain modelling choices, and Section 5.4 reports how much the scores change when the cap changes.

## 4 Experimental Setup

### 4.1 Temporal protocol and fixed future targets

**Motivation.** A prediction made from records dated 2024 or earlier has to be compared with something observed later, and for extracted element sets the only later observation is co-occurrence. The comparison should not reward popularity: a target that asks whether a pair is reported again is largely answered by how popular its elements are (Section 1). We therefore build targets from the excess of future co-occurrence over a future background, and we build them in four fixed forms so that each conclusion can be checked against the form of the target.

**Split.** There is one split. Records dated 2024 or earlier (6,235) form the training window, the only input to prediction (Section 3.1). Records dated 2025 or later (1,655: 910 from 2025, 724 from 2026 and 21 from 2027) form the future window, which is used only to build the targets and to compute the metrics. The 21 records dated 2027 are kept as they appear in the table and are listed in a separate file; we did not evaluate a variant without them. We use no rolling windows, no second cut point and no resampling.

**Target construction.** For a pair in the future window, let C'_ij be its future co-occurrence count and E'_ij its expected count computed on the future window (Section 3.2) under a background g, which is either BiCM or independence. Two pair values are defined for each background. The empirical-Bayes value is T2 = ψ(a'_g + C'_ij) − log(b'_g + E'_ij), the log posterior geometric mean of Section 3.3 evaluated on the future counts. Its single-Gamma prior (a'_g, b'_g) is fitted once per background on all eligible future pairs (metal–metal, metal–non-metal and non-metal–non-metal pooled), under the bounds of Section 3.5 and with the shape cap fixed at 150. The smoothed value is T2 = log((C'_ij + 0.5) / (E'_ij + 0.5)) and uses no prior. Two backgrounds and two values give four targets (Table 1). The fitted future priors are a' = 9.9663 and b' = 11.0351 under BiCM, and a' = 10.6826 and b' = 14.0870 under independence; neither lies on a bound. We keep the pairs with C'_ij = 0: 63 pairs do not co-occur in the future window, and dropping them would discard the pairs that were least reported later and push the target upward.

**Table 1.** The four fixed future targets. Higher T2 means more future co-occurrence relative to the future background.

| Target | Background of E' | Pair value | Role |
| --- | --- | --- | --- |
| T2_BiCM_EB | BiCM | log EBGM, single Gamma, cap 150 | primary |
| T2_Simple_EB | independence | log EBGM, single Gamma, cap 150 | required cross-check |
| T2_BiCM_c05 | BiCM | log((C'+0.5)/(E'+0.5)) | supplementary |
| T2_Simple_c05 | independence | log((C'+0.5)/(E'+0.5)) | supplementary |

**Why four targets.** The background of the target fixes what a ratio of 1 means, and the smoothing decides how pairs with small E' are treated: the smallest future expected counts are 0.117 under BiCM and 0.144 under independence, so a raw ratio would be dominated by a few such pairs. Methods A and B share a background family with the BiCM targets, and methods C and D with the independence targets, so a single target would favour one pair of methods by construction. Crossing background and smoothing lets Section 5.2 report which comparisons survive a change of target. The primary target and the required cross-check were designated in the configuration before any future-window result was computed; the two smoothed targets are supplementary.

**Candidate targets.** The target of a candidate is the mean of the ten pair targets of its edges. It uses the same ten-edge index as the rankings, and the run compares the SHA-256 of the index with the one stored by the ranking stage and stops if they differ. A candidate target is therefore built from the same pairs as the candidate score it is compared with, and the two differ only in which window and which model produced the pair values.

**Generated once.** Each target is built once and read by all evaluation code. All 24 configurations (4 methods × 3 shape caps × 2 score types) are scored against the same target arrays, and the cap of the future prior does not follow the cap of the prediction under evaluation, so the cap sensitivity of Section 5.4 changes predictions only. The future stage also checks by hash that no training output changed while it ran.

**Technical advantage.** The targets are deterministic functions of the future counts, they involve no sampling, and they share the estimator of Section 3.3, so a difference between a prediction and a target cannot come from a different shrinkage implementation. Shrinking the target keeps pairs with small E' from dominating the rank correlation, and the smoothed targets show whether that choice matters.

**What the targets do not provide.** First, a prediction and a target are statistics of the same family, excess co-occurrence over a background, so agreement partly reflects shared construction; Section 5.2 shows that this changes the size of the background effect. Second, the 2025+ records had been inspected before this study, so the evaluation is retrospective and not a blind forecast (Section 6). Third, each target is estimated from finite future counts (2,442 metal–metal, 2,541 metal–non-metal and 292 non-metal pair co-occurrences in total), so it contains noise that limits any attainable correlation; we estimate neither a noise ceiling nor an interval for it. Fourth, a target carries no information about synthesis, stability or HER activity, and agreement with it says nothing about those properties.

### 4.2 Metrics

**Motivation.** One correlation over all pairs cannot show whether a score helps with the question a chemist asks, which is which partner to add to a given metal. It can also be driven by element popularity without saying so. We therefore use three metrics with different roles: a global rank agreement with the future target, a within-seed partner ordering, and a diagnostic of dependence on training popularity. Each is computed from the same pair identifiers, the same ten-edge index and the same four targets for every method and every baseline (Table 2).

**Table 2.** Metrics. T2 Spearman and affinity are agreement measures; the popularity correlation is a diagnostic with no preferred direction.

| Metric | Computed over | Categories | Direction |
| --- | --- | --- | --- |
| T2 Spearman | all pairs or candidates of a category | MM, MN, 5M, 4M1X | higher is better |
| Partner affinity | partners of each seed metal, averaged over seeds | MM, MN | higher is better |
| Popularity correlation | all pairs or candidates of a category | MM, MN, 5M, 4M1X | diagnostic only |

**T2 Spearman.** For a category, we compute the Spearman rank correlation between the predicted scores and the target over the items of that category. For the pair categories MM and MN the items are the pairs of that kind in the common pair set, which contains the pairs that are eligible in the training window and have a finite value in all four targets. For the candidate categories 5M and 4M1X the predicted score is the mean of ten pair scores (Section 3.4) and the target is the mean of the ten pair targets of the same edges (Section 4.1). Ties receive average ranks. Scores and targets are rounded to 12 decimals before ranking, so that floating-point noise cannot break a tie. A category with fewer than three valid items or with a constant score or target returns a missing value and a recorded reason, not zero. Four categories, four targets and 24 configurations give 384 rows, each with its item count and status.

**Partner affinity.** For a seed metal m we take its partners within one category. For MM these are the other 19 metals, and for MN the 7 non-metals. We keep the partners whose pair is in the common pair set. If fewer than four remain, the seed is not valid for that list. Otherwise the affinity of the seed is the Spearman correlation between the predicted scores and the target over its partners. The affinity of a configuration is the equal-weight mean over the seeds in the common list, which holds the seeds that are valid for every configuration of that target and category, so all methods and baselines are averaged over the same seeds and none is dropped for one method only. All 20 seed metals are valid in both categories for every method and every baseline, so no list is excluded. Per-seed values, partner counts, validity and reasons are stored. MM and MN are not pooled, because the two partner sets differ in size and in kind. We use no support strata and no threshold on the evidence behind a pair.

**Popularity correlation.** The training popularity of a pair is H_ij = log n_i + log n_j, with counts from the training window only, and the popularity of a candidate is the mean of H over its ten edges. The diagnostic is the Spearman correlation between a score and H over the training-eligible items of the category, computed with the same rank rules as T2 Spearman. It has no preferred direction. A correlation near zero shows that the ranking carries little popularity information, but it does not show that the ranking is informative, so we never read it alone; Section 5.2 shows cases in which a lower popularity correlation goes with lower T2 agreement.

**Reading rules.** All values are point estimates on one split, and we compute no intervals and no significance tests. We therefore read differences of less than 0.01 as not interpretable and do not use them to rank methods. We do not select a method, a score type or a shape cap with any of these metrics, and the reference cap of 150 was fixed before the future window was evaluated.

**Technical advantage.** Rank correlations do not depend on the scale of a score, so log EBGM, log EB05 and the baselines, whose raw scales differ, can be compared on one footing. The affinity compares scores only among partners of one seed metal, which removes the part of the T2 correlation that comes from differences between metals, such as one metal having more partners with a high target than another. A common seed list and one common identifier set remove the risk that a method looks better because it was evaluated on an easier subset.

**What the metrics do not provide.** First, pairs share elements and records, and candidates share edges (each of the 15,504 5M candidates shares edges with many others), so the items are not independent and the effective sample size is far below the item count; a correlation over candidates is not more precise than one over pairs. Second, a seed's MN list has only 7 partners, so a single seed's rho is coarse and the MN affinity rests on 20 short lists. Third, the equal-weight mean treats a seed metal with few records like one with many. Fourth, none of the metrics measures whether a recommended combination can be synthesised, is stable or is active for HER, and a high correlation with a target of the same statistical family does not show that. Fifth, the popularity diagnostic uses training counts only and is not corrected for the metals' different frequency ranges.

### 4.3 Baselines

**Motivation.** Whether the shrunk excess adds anything depends on what simpler scores from the same table already achieve. We therefore compare with three reference scores. Pure popularity carries no co-occurrence information and shows how much of each target an ordering by element frequency explains. The cosine pair score of the framework we build on (Jiao et al., 2026), in a reduced form, and the binary item-based cosine (Sarwar et al., 2001) are the two scores that Section 1 argues follow popularity, so they are the natural scores to measure against.

**Table 3.** The three baselines. All are computed from the training window only and from the same 27-element indicator matrix, and none has a prior or a shape cap.

| Baseline | Pair score S_ij | Uses co-occurrence | Definition |
| --- | --- | --- | --- |
| BL_Popularity | log n_i + log n_j | no | the quantity H of Section 4.2; the run stops if the two differ by more than 1e-12 |
| BL_PaperCosine | 1/2 (u_i^M · u_j^M + u_i^X · u_j^X) | yes | u_i^M is the mean, over records containing i, of the unit-normalised metal part of the record vector, and u_i^X is the same for the non-metal part |
| BL_BinaryCosine | C_ij / √(n_i n_j) | yes | cosine between the binary record-indicator columns of i and j |

**Reduced paper cosine.** The dot product of two channel means equals the average cosine, within that channel, between a record that contains i and a record that contains j. Every pair, including metal–non-metal pairs, uses both channels. We omit the carbon-structure channel, which has no counterpart in our table, and we add no further normalisation step. The vocabulary is the 27 elements of Section 3.1, fewer than in the original framework (86 according to the project record, to be checked against the source). The baseline therefore tests the mechanism of a record-context cosine and does not reproduce the original numbers. The code raises an error if an element is absent from the training window, instead of replacing its count by one. All 27 elements occur.

**Candidate scores and evaluation.** The score of a candidate is the arithmetic mean of its ten raw edge scores, as in the original framework, with the same ten-edge index as the main rankings; the run compares the SHA-256 of the index with the stored one and stops if they differ. The baselines are evaluated once, with the four targets of Section 4.1, the common pair set and the candidate identifiers of the main methods, and they are compared with every main configuration. This gives 24 comparison cells: four targets times four T2 categories (MM, MN, 5M, 4M1X), and four targets times two affinity categories (MM, MN). For affinity, the common seed list is determined jointly over the main methods and the baselines. All 20 seed metals are valid for every score in both categories, so adding the baselines changes no list. Each baseline also produces a complete ranking for each task, six files in all, which Section 5.5 uses to compare the top of the rankings.

**Status.** The baselines were added after the main run, once the main results had been inspected. They are not used to select a method, a cap or a score type. Adding them left the SHA-256 of all 77 main output files unchanged. Cosines and popularity have no parameters, so there is nothing to tune on the future window.

**Technical advantage.** Baselines and main methods share the table, the windows, the targets, the identifiers and the ten-edge index, so they differ only in the pair score. Pure popularity gives a floor for T2 Spearman and a popularity correlation of 1 by construction, which anchors the diagnostic of Section 4.2.

**What the baselines do not provide.** First, the targets are excess co-occurrence over a background, the same family as the main scores and not the quantity a cosine is built to estimate, so a lead over the baselines partly reflects how the task is posed (Sections 5.1 and 6). Second, the reduced paper cosine is not a replication of the original framework, as stated above. Third, we do not compare with embedding methods, matrix factorisation, HeatS/ProbS or other popularity-corrected scores, and we do not use the unshrunk ratio C_ij / E_ij or a pointwise mutual information as a predictor. Without such a predictor this study cannot separate what the background contributes from what the shrinkage contributes, and Section 5.2 compares backgrounds and priors only among scores that are all shrunk. Fourth, a comparison with three baselines does not show that the main scores are the best available.

## 5 Results

### 5.1 Comparison with baselines

**Claim.** On both agreement metrics every main configuration exceeds the best of the three baselines in every comparison cell. A cell is one of the four targets crossed with one of the four T2 categories (16 cells) or with one of the two affinity categories (8 cells), and a main configuration is one of the 24 combinations of method, shape cap and score type. The margin of the weakest main configuration over the best baseline ranges from 0.019 to 0.180 across the 24 cells (Table 6).

**T2 Spearman.** Table 4 gives the primary target and the required cross-check at the reference cap of 150. Pure popularity is close to zero or negative on MM and 5M (−0.058 and 0.071 on T2_BiCM_EB; −0.123 and −0.107 on T2_Simple_EB) and weakly positive on MN (0.173 and 0.222) and 4M1X (0.153 and 0.109), as expected for a score that carries no co-occurrence information. The binary cosine is the strongest baseline on MM, 5M and 4M1X under both targets, with 0.285, 0.376 and 0.344 on T2_BiCM_EB. The reduced paper cosine is the strongest baseline on MN, with 0.433 and 0.472. With log EBGM, methods A to D reach 0.442 to 0.472 on MM, 0.516 to 0.535 on MN, 0.423 to 0.523 on 5M and 0.399 to 0.470 on 4M1X on T2_BiCM_EB. Taking the weakest main configuration in each category, including log EB05, the margin over the strongest baseline is 0.036 to 0.108 on T2_BiCM_EB and 0.042 to 0.149 on T2_Simple_EB.

**Table 4.** T2 Spearman on the primary target (BiCM = T2_BiCM_EB) and the required cross-check (Simple = T2_Simple_EB), shape cap 150, higher is better. BL marks a baseline. Source: results/baselines/comparison_with_main.csv.

| Score | BiCM: MM | BiCM: MN | BiCM: 5M | BiCM: 4M1X | Simple: MM | Simple: MN | Simple: 5M | Simple: 4M1X |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity (BL) | −0.058 | 0.173 | 0.071 | 0.153 | −0.123 | 0.222 | −0.107 | 0.109 |
| Paper cosine, reduced (BL) | 0.121 | 0.433 | 0.214 | 0.315 | 0.069 | 0.472 | 0.065 | 0.286 |
| Binary cosine (BL) | 0.285 | 0.399 | 0.376 | 0.344 | 0.231 | 0.442 | 0.210 | 0.304 |
| A, log EBGM | 0.470 | 0.516 | 0.523 | 0.470 | 0.479 | 0.514 | 0.545 | 0.472 |
| B, log EBGM | 0.472 | 0.523 | 0.520 | 0.469 | 0.481 | 0.522 | 0.548 | 0.473 |
| C, log EBGM | 0.442 | 0.535 | 0.425 | 0.401 | 0.472 | 0.539 | 0.508 | 0.426 |
| D, log EBGM | 0.447 | 0.535 | 0.423 | 0.399 | 0.477 | 0.540 | 0.508 | 0.426 |
| A, log EB05 | 0.396 | 0.530 | 0.441 | 0.420 | 0.374 | 0.553 | 0.360 | 0.395 |
| B, log EB05 | 0.400 | 0.534 | 0.470 | 0.445 | 0.378 | 0.558 | 0.394 | 0.421 |
| C, log EB05 | 0.393 | 0.526 | 0.412 | 0.389 | 0.385 | 0.553 | 0.369 | 0.377 |
| D, log EB05 | 0.398 | 0.531 | 0.439 | 0.413 | 0.390 | 0.558 | 0.405 | 0.404 |

**Partner affinity.** The ordering is the same for affinity (Table 5). Pure popularity is near zero (−0.053 to −0.007), the reduced paper cosine reaches 0.114 to 0.221, and the binary cosine reaches 0.270 and 0.308 on MM and 0.244 and 0.256 on MN. The main configurations reach 0.385 to 0.460 on MM and 0.420 to 0.459 on MN, and the margin of the weakest one over the best baseline is 0.088 to 0.180 on the two empirical-Bayes targets.

**Table 5.** Partner affinity (macro average over 20 seed metals) on the primary target and the required cross-check, shape cap 150, higher is better. Source: results/baselines/comparison_with_main.csv.

| Score | BiCM: MM | BiCM: MN | Simple: MM | Simple: MN |
| --- | --- | --- | --- | --- |
| Popularity (BL) | −0.011 | −0.023 | −0.053 | −0.007 |
| Paper cosine, reduced (BL) | 0.149 | 0.209 | 0.114 | 0.221 |
| Binary cosine (BL) | 0.308 | 0.244 | 0.270 | 0.256 |
| A, log EBGM | 0.453 | 0.425 | 0.458 | 0.420 |
| B, log EBGM | 0.454 | 0.429 | 0.460 | 0.423 |
| C, log EBGM | 0.441 | 0.432 | 0.457 | 0.427 |
| D, log EBGM | 0.442 | 0.436 | 0.459 | 0.430 |
| A, log EB05 | 0.396 | 0.436 | 0.385 | 0.443 |
| B, log EB05 | 0.399 | 0.452 | 0.387 | 0.459 |
| C, log EB05 | 0.397 | 0.423 | 0.393 | 0.432 |
| D, log EB05 | 0.396 | 0.429 | 0.391 | 0.438 |

**All cells and all caps.** Table 6 reports, for each cell, the smallest margin of any of the 24 main configurations over the best baseline, so it also covers the shape caps 50 and 500 and the two smoothed targets. All 24 margins are positive. The narrowest is 0.019, for MM on T2_BiCM_c05, where the binary cosine reaches 0.362 and method C with log EBGM reaches 0.380 at cap 150 (rounded values). The narrowest affinity margin is 0.034, in the same cell. On the two smoothed targets the T2 margins are 0.019 to 0.174 and the affinity margins 0.034 to 0.120.

**Table 6.** Smallest margin of any main configuration over the best baseline in each cell (all 24 configurations; positive means every main configuration is ahead). Margins use unrounded values and can differ by 0.001 from differences of the rounded entries in Tables 4 and 5. Source: results/metrics_t2_spearman.csv, results/affinity_summary.csv and their baseline counterparts in results/baselines/.

| Target | T2 MM | T2 MN | T2 5M | T2 4M1X | Affinity MM | Affinity MN |
| --- | --- | --- | --- | --- | --- | --- |
| T2_BiCM_EB | 0.108 | 0.083 | 0.036 | 0.045 | 0.088 | 0.180 |
| T2_Simple_EB | 0.142 | 0.042 | 0.149 | 0.073 | 0.115 | 0.164 |
| T2_BiCM_c05 | 0.019 | 0.044 | 0.067 | 0.115 | 0.034 | 0.096 |
| T2_Simple_c05 | 0.093 | 0.071 | 0.172 | 0.174 | 0.077 | 0.120 |

**Popularity.** The two cosine baselines still follow training popularity: the binary cosine correlates at 0.699, 0.816, 0.856 and 0.927 with H on MM, MN, 5M and 4M1X, and the reduced paper cosine at 0.649, 0.733, 0.733 and 0.791. At cap 150 the main log EBGM scores lie between −0.257 and 0.143 and the main log EB05 scores between 0.322 and 0.634, below both cosines in every category. This agrees with the aim of the score, but a lower popularity correlation is not evidence of a better ranking by itself, and Section 5.2 shows methods with more negative correlations that agree less with the target. Section 5.3 examines why log EB05 sits so much higher than log EBGM.

**What the comparison does not show.** First, the targets measure excess co-occurrence over a background, the same family of statistic as the main scores, whereas the baselines were not designed to estimate it, so the lead partly reflects how the task is posed. We did not run a target based on whether a pair is reported again, which is expected to favour popular pairs, and the order of the scores could differ under such a target. Second, the three baselines were added after the main results had been seen (Section 4.3), and the paper cosine is a reduced reproduction. Third, there are no intervals or significance tests, so the narrowest cells (0.019 and 0.034) should not be read as established differences, and margins of 0.1 or more are also point estimates on one split. Fourth, MN is where the baselines come closest: the reduced paper cosine reaches 0.433 and 0.472 against 0.516 and 0.514 for the weakest main log EBGM scores, and pure popularity is positive there (0.173 and 0.222). We did not analyse why. Fifth, none of this bears on synthesis, stability or HER activity.

### 5.2 Background and prior choices

**Claim.** The BiCM background gives higher T2 agreement on MM, 5M and 4M1X and slightly lower agreement on MN, but the size of that advantage depends on how the future target is built. The two-Gamma mixture changes log EBGM very little and raises the pair-EB05 summary of candidates. Both statements concern shrunk scores only, because the study contains no unshrunk predictor (Section 4.3), so they say nothing about how much of a gain comes from the background and how much from the shrinkage.

**Background effect.** Table 7 gives the T2 Spearman of the BiCM-background method minus that of the independence-background method with the same prior (A − C for the single Gamma, B − D for the two-Gamma mixture), using log EBGM at cap 150. The fitted single-Gamma prior means differ in the way Section 3.2 predicts: 0.942 under BiCM and 0.770 under independence, so under independence the typical pair is scored below the background level.

**Table 7.** Background effect on T2 Spearman, log EBGM, cap 150. Entries are the BiCM-background method minus the independence-background method; positive means the BiCM background is ahead. Differences use unrounded values. Source: results/metrics_t2_spearman.csv.

| Target | Pair | MM | MN | 5M | 4M1X |
| --- | --- | --- | --- | --- | --- |
| T2_BiCM_EB | A − C | 0.027 | −0.019 | 0.098 | 0.069 |
| T2_BiCM_EB | B − D | 0.024 | −0.012 | 0.098 | 0.070 |
| T2_Simple_EB | A − C | 0.008 | −0.024 | 0.037 | 0.045 |
| T2_Simple_EB | B − D | 0.004 | −0.018 | 0.039 | 0.047 |
| T2_BiCM_c05 | A − C | 0.033 | −0.015 | 0.064 | 0.038 |
| T2_BiCM_c05 | B − D | 0.030 | −0.009 | 0.064 | 0.039 |
| T2_Simple_c05 | A − C | 0.013 | −0.014 | 0.003 | 0.011 |
| T2_Simple_c05 | B − D | 0.009 | −0.009 | 0.005 | 0.013 |

The sign pattern is the same in all 16 comparisons of the two priors: the BiCM background is ahead on MM, 5M and 4M1X and behind on MN, and the two prior families differ by at most 0.007 in any cell (difference of rounded entries), so the pattern does not depend on the prior. The size does depend on the target. On 5M the advantage is 0.098, 0.037, 0.064 and 0.003 under the four targets. For MM, 5M and 4M1X it is larger under each BiCM-based target than under the corresponding independence-based target in all six comparisons. Under T2_Simple_c05, which shares neither the background nor the shrinkage with the BiCM predictions, the advantage is 0.003 on 5M and 0.011 on 4M1X, which we read as no clear advantage. This is what we would expect if part of the advantage came from predictor and target sharing a background, and it is also compatible with a real advantage that shrinks when the target is noisier. Our design cannot tell these apart, because there is no target built on a third background and no unshrunk predictor. On MN the BiCM-based methods are lower by 0.009 to 0.024 under every target. We did not analyse why.

**Affinity and EB05.** For partner affinity with log EBGM the background differences are small: A − C is 0.012, 0.001, 0.018 and 0.007 on MM and −0.007, −0.007, −0.002 and 0.000 on MN under the four targets (order as in Table 7), and B − D differs from these by at most 0.007. With log EB05 there is no consistent background effect. On 5M, A − C is 0.029, −0.009, 0.005 and −0.027, and on 4M1X it is 0.031, 0.018, 0.011 and −0.001, so the BiCM-based summary is clearly ahead only under T2_BiCM_EB and falls behind on 5M under both independence-based targets.

**Mixture prior.** Table 8 gives the effect of the two-Gamma mixture, B − A under the BiCM background and D − C under independence, for the candidate categories. For log EBGM the differences are small: −0.003 to +0.008 under the two empirical-Bayes targets, and −0.005 to +0.013 over all four targets, where the only values above 0.008 are 0.013 and 0.011 for 5M under T2_Simple_c05. On MM and MN the differences lie between −0.004 and +0.008 for both score types and all four targets. Partner affinity with log EBGM changes by at most 0.004 in either direction. For log EB05 the pair-EB05 summary of candidates is higher with the mixture in all 16 comparisons: by 0.021 to 0.036 on 5M and 0.019 to 0.027 on 4M1X. The affinity of log EB05 is mixed: on MM the differences are between −0.005 and +0.003, and on MN B − A is +0.014 to +0.016 while D − C is between −0.011 and +0.005.

**Table 8.** Mixture-prior effect on candidate T2 Spearman, cap 150. Entries are the two-Gamma method minus the single-Gamma method (B − A under BiCM, D − C under independence); positive means the mixture is ahead. Source: results/metrics_t2_spearman.csv.

| Target | Pair | log EBGM 5M | log EBGM 4M1X | log EB05 5M | log EB05 4M1X |
| --- | --- | --- | --- | --- | --- |
| T2_BiCM_EB | B − A | −0.003 | −0.001 | 0.029 | 0.025 |
| T2_BiCM_EB | D − C | −0.002 | −0.001 | 0.027 | 0.024 |
| T2_Simple_EB | B − A | 0.003 | 0.001 | 0.034 | 0.026 |
| T2_Simple_EB | D − C | 0.000 | −0.001 | 0.036 | 0.027 |
| T2_BiCM_c05 | B − A | 0.001 | −0.004 | 0.023 | 0.019 |
| T2_BiCM_c05 | D − C | 0.001 | −0.005 | 0.021 | 0.019 |
| T2_Simple_c05 | B − A | 0.013 | 0.004 | 0.031 | 0.025 |
| T2_Simple_c05 | D − C | 0.011 | 0.003 | 0.033 | 0.025 |

At cap 150 the mixture lowers the negative log-likelihood by 7.26 under BiCM (1177.3083 to 1170.0532) and by 8.89 under independence (1183.2393 to 1174.3481), at the cost of three extra parameters. We run no test on this, and we do not read the likelihood gain as evidence that the mixture ranks better, since log EBGM shows no matching gain. A possible reason for the effect on EB05, which we did not test, is that the high component carries about 2.2% to 2.6% of the weight, roughly 8 or 9 of the 351 pairs, so it can change the conservative score of a few pairs without moving the ordering of the posterior geometric mean. Its shape is set by the cap (Section 3.5), and we give it no chemical meaning. With log EB05 the mixture also lowers the popularity correlation in every category for both pairs of methods, by 0.005 to 0.061 (for example, 5M: 0.553 for A against 0.508 for B, and 0.448 for C against 0.387 for D).

**Popularity and agreement.** With log EBGM, the BiCM-based methods A and B correlate with training popularity between −0.058 and 0.067 over all four categories, and the independence-based methods C and D between −0.257 and 0.143. On MM, 5M and 4M1X, C and D are more negative (−0.257 to −0.086) than A and B (−0.058 to 0.008), that is, they rank less-studied pairs and candidates higher, and they agree less with every target (Table 7). On MN the order is reversed in both quantities: C and D correlate at 0.128 and 0.143 against 0.052 and 0.067 for A and B, and C and D reach 0.535 on T2_BiCM_EB against 0.516 for A. A correlation closer to zero therefore goes with higher agreement in three categories but not in MN, which supports the reading rule of Section 4.2 that the diagnostic is never evidence by itself.

**What this comparison does not show.** First, all entries are point estimates on one split with no intervals, so differences below 0.01 are not interpretable, and this covers most of Table 8 for log EBGM and the affinity differences. Second, because the target is in the same statistical family as the scores, the size of the background effect is partly a property of the evaluation, as the dependence on the target in Table 7 shows. Third, with only shrunk scores in the comparison, a claim that the background alone, or the shrinkage alone, improves agreement is not supported. Fourth, we did not examine why the BiCM-based methods are lower on MN, why the mixture raises the EB05 summary, or whether a background fitted on other pair categories behaves differently. Fifth, none of the differences speaks to synthesis, stability or HER activity.

### 5.3 EBGM versus the conservative EB05 summary

**Claim.** log EBGM and log EB05 order pairs and candidates differently, and neither agrees better with the future targets in every category. log EBGM agrees better on MM, 5M and 4M1X in most comparisons and log EB05 on MN, but the size, and for some methods the sign, of the difference depends on the target. log EB05 depends on training popularity far more than log EBGM, and at the level of pairs this follows from the way the gap between the two scores shrinks as the co-occurrence count grows.

**Agreement with the targets.** Table 9 compares the two scores over the 16 combinations of method and target in each category, at cap 150. For MM, 5M and 4M1X, log EBGM is ahead by at least 0.01 in 12, 13 and 12 of the 16 comparisons, by up to 0.105, 0.185 and 0.115. On MN it is never ahead by 0.01 or more, whereas log EB05 is ahead by at least 0.01 in 8 comparisons (by up to 0.039) and the other 8 differences lie within 0.01. All leads of log EB05 outside MN (2 on MM, 3 on 5M, 2 on 4M1X) belong to the independence-background methods C and D under a BiCM-based target, and on 5M they reach 0.045. On the primary target T2_BiCM_EB, log EBGM is ahead on MM for all four methods (0.049 to 0.074), on 5M for methods A to C (0.013 to 0.082) and on 4M1X for methods A to C (0.012 to 0.049), while method D reverses on 5M (−0.017) and on 4M1X (−0.014). On MN under the same target, log EB05 is ahead for methods A and B (by 0.014 and 0.011) and log EBGM for C and D (by 0.009 and 0.004). On T2_Simple_EB the lead of log EBGM is 0.103 to 0.185 on 5M and 0.022 to 0.077 on 4M1X, and log EB05 is ahead on MN for all four methods (0.014 to 0.039).

**Table 9.** Agreement of log EBGM relative to log EB05 in T2 Spearman, cap 150. Each category has 16 comparisons (4 methods × 4 targets); a difference is log EBGM minus log EB05 for the same method and target. Counts use the printed three-decimal differences, and no entry is close enough to 0.01 for rounding to change a count. Source: results/metrics_t2_spearman.csv.

| Category | EBGM ahead by ≥ 0.01 | Within 0.01 | EB05 ahead by ≥ 0.01 | Largest EBGM lead | Largest EB05 lead |
| --- | --- | --- | --- | --- | --- |
| MM | 12 | 2 | 2 | 0.105 | 0.030 |
| MN | 0 | 8 | 8 | 0.009 | 0.039 |
| 5M | 13 | 0 | 3 | 0.185 | 0.045 |
| 4M1X | 12 | 2 | 2 | 0.115 | 0.031 |

**Dependence on the target.** On 5M the lead of log EBGM is at most 0.082 under the two BiCM-based targets and at least 0.103 under the two independence-based targets. The pure-popularity baseline of Section 5.1 moves the other way across the same targets: its T2 Spearman on 5M is 0.071 and 0.095 under T2_BiCM_EB and T2_BiCM_c05, and −0.107 and −0.127 under T2_Simple_EB and T2_Simple_c05. On MN, popularity has a positive T2 Spearman under all four targets (0.173, 0.152, 0.222 and 0.132, for T2_BiCM_EB, T2_BiCM_c05, T2_Simple_EB and T2_Simple_c05 in that order), so the MN target itself contains some popularity component. These patterns are what we would expect if part of the advantage of log EB05 came from the popularity it carries and part of the advantage of log EBGM from the lack of it, but four targets are too few to test this, and we did not.

**Why log EB05 follows popularity.** Section 3.3 gave an approximation for the distance between the two scores and said that we did not test it separately. Here we check it on the pairs. For a single-Gamma prior, log EBGM − log EB05 = ψ(a + C) − log q(a + C), where q(α) is the 5% quantile of a Gamma distribution with shape α and rate 1. The rate cancels, so for methods A and C this gap is a function of the co-occurrence count C alone and, in this range, decreases as C grows. The observed rank correlation between the gap and C is −0.999 for both (Table 10); we expect the departure from −1 to be numerical noise among pairs with equal C, but we did not check this. For the two-Gamma methods the gap also depends on the mixture weights, and the correlation is −0.981 and −0.978. Over the 351 pairs the gap runs from 0.052 to 0.939 in log units, with medians between 0.463 and 0.485. Pairs with more co-occurrences are on average the more popular ones, and the rank correlation between the gap and H is between −0.931 and −0.917, so subtracting the gap raises popular pairs relative to the rest. log EBGM is nearly uncorrelated with H over the 351 pairs (−0.034 to 0.027), and log EB05 correlates at 0.376 to 0.426. For candidates, which average ten pair scores, the correlations with H are 0.387 to 0.634 for log EB05 and −0.257 to −0.007 for log EBGM on 5M and 4M1X (Section 5.1).

**Table 10.** Pair-level properties of the two scores, cap 150. The 351 eligible training pairs are pooled over MM, MN and NN, so the correlations with H differ from the category-level values elsewhere. H = log n_i + log n_j; gap = log EBGM − log EB05; ρ is the Spearman correlation. Source: computed from results/pair_scores_train_long.csv.

| Method | Pairs with EBGM > 1 | Pairs with EB05 > 1 | ρ(log EBGM, H) | ρ(log EB05, H) | ρ(gap, C) | ρ(gap, H) |
| --- | --- | --- | --- | --- | --- | --- |
| A, BiCM, single Gamma | 109 | 39 | 0.023 | 0.426 | −0.999 | −0.918 |
| B, BiCM, two Gamma | 106 | 38 | 0.027 | 0.415 | −0.981 | −0.931 |
| C, independence, single Gamma | 56 | 19 | −0.034 | 0.390 | −0.999 | −0.917 |
| D, independence, two Gamma | 53 | 18 | −0.028 | 0.376 | −0.978 | −0.929 |

**Thresholds.** Under the BiCM background 109 (method A) and 106 (method B) of the 351 pairs have log EBGM above 0, that is, a posterior geometric mean above the background level, and 39 and 38 have log EB05 above 0. Under independence the counts are 56 and 53 for log EBGM and 19 and 18 for log EB05. Fewer pairs exceed the background level under independence, which is consistent with the higher expected counts of Section 3.2. A pair with log EB05 above 0 has its model-based 5% quantile above the background level. This is a statement conditional on the fitted prior and on E_ij, not a coverage guarantee (Section 3.3).

**Top of the rankings.** At cap 150, log EBGM puts the same candidates first for all four methods: Pt-Pd-Rh-Au-Ag for 5M and Pt-Pd-Au-Ag plus Te for 4M1X. With log EB05 the first 5M candidate is Ni-Co-Fe-Mn-Cr for method A and Pt-Cu-Pd-Au-Ag for methods B, C and D, and the first 4M1X candidate is Ni-Co-Fe-Cr plus P for all four methods. The EB05 leaders are not simply the most frequently studied metals, so the popularity dependence above is an average tendency over pairs and candidates and not a property of each leader. By training counts, Ni-Co-Fe-Mn-Cr combines the first, second and fourth most frequent of the 20 metals (Ni 2,408, Co 2,071, Fe 744 records) with Mn (165 records, twelfth) and Cr (71 records, the least frequent). Pt-Cu-Pd-Au-Ag consists of the fifth, sixth, tenth, fifteenth and sixteenth most frequent metals (536, 530, 210, 106 and 92 records). The difference between the two scores shows up in the composition of the leading 20 candidates, where Ni and Co occur 14 and 12 times for method A with log EB05 but at most twice with log EBGM (Table 14 in Section 5.5, which also gives the scores and weakest edges of the leaders). Element counts are from results/element_frequency.csv.

**What this comparison does not show.** First, all entries are point estimates on one split with no intervals, so differences below 0.01 are not interpretable, and Table 9 separates them for that reason. Second, the pair-level statistics of Table 10 and the gap statistics come from a one-off computation on the pair-score file and are not among the stored metric files; Appendix A lists the file and the columns they use. Third, we have no performance label, so the data cannot say which of the two summaries is the better one, only how each agrees with targets of the same statistical family. Fourth, we did not test whether the advantage of log EB05 on MN comes from the popularity component of the MN target or from something else. Fifth, the candidate score of log EB05 is the mean of ten pair-level quantiles and is not a lower bound for the combination (Section 3.4), so it should not be read as one even though each pair quantile is a model-based lower bound. Sixth, none of this bears on synthesis, stability or HER activity.

### 5.4 Sensitivity to the Gamma shape cap

**Claim.** Changing the Gamma shape cap from 50 to 500 leaves candidate rankings and agreement metrics essentially unchanged, so the comparisons in Sections 5.1 to 5.3 do not depend on the reference cap of 150. The check is informative mainly for the two-Gamma methods, because the single-Gamma fits touch no bound, and it does not show that the high component of the mixture describes anything real.

**Design.** Each of methods A to D is fitted at caps 50, 150 and 500, and ranks, leading candidates, T2 Spearman and affinity are compared for the three cap pairs. The check is deterministic. It is not a resampling analysis of ranking stability, which we did not run. The future targets use cap 150 under all three prediction caps (Section 4.1), so changes in T2 and affinity come from the predictions alone. The cap of 150 was fixed before the future window was evaluated, and nothing below was used to choose it.

**Fits.** The single-Gamma priors reach no bound, so the cap has no role in them. For method A, a and b agree to 5e-15 between caps 50 and 150 and differ by 1.3e-7 and 3.3e-7 between 150 and 500, with a change in the objective of about 2e-12; we attribute this to optimiser tolerance. The scores of method C are identical across caps. The two-Gamma fits behave differently (Table 11). In all six the shape of the high component lies on the cap, so its coefficient of variation is 1/√cap (0.141, 0.082 and 0.045). Its mean, its weight and the low component hardly move, so the mean of the high component is stable across caps while its spread is set by the cap. The objective falls monotonically as the cap rises, by 0.31 under BiCM and 0.27 under independence from 50 to 500, so the cap is still binding at 500 and we did not reach an unconstrained optimum.

**Table 11.** Two-Gamma fits by shape cap. High weight is 1 − w, the weight of the high component; cv is its coefficient of variation. The high-component shape equals the cap in every row. Source: results/shape_cap_sensitivity.csv.

| Method | Cap | Negative log-likelihood | Low mean | High mean | High weight | High cv |
| --- | --- | --- | --- | --- | --- | --- |
| B, BiCM | 50 | 1170.2764 | 0.899 | 3.891 | 0.0225 | 0.141 |
| B, BiCM | 150 | 1170.0532 | 0.900 | 3.909 | 0.0221 | 0.082 |
| B, BiCM | 500 | 1169.9655 | 0.900 | 3.908 | 0.0220 | 0.045 |
| D, independence | 50 | 1174.5471 | 0.728 | 3.274 | 0.0258 | 0.141 |
| D, independence | 150 | 1174.3481 | 0.728 | 3.286 | 0.0253 | 0.082 |
| D, independence | 500 | 1174.2737 | 0.728 | 3.286 | 0.0251 | 0.045 |

**Rankings.** Over the 16 configurations of task, method and score type, the Spearman correlation between the complete candidate rankings at two caps is at least 0.9999 for 50 versus 150, 0.9997 for 50 versus 500 and 0.9999 for 150 versus 500, so it is 1.000 to three decimals in every case. The overlap of the 20 leading candidates is 1.00 between 150 and 500 in all configurations, and at least 0.95 between 50 and either other cap, so at most one of the 20 leading candidates changes.

**Metrics.** Table 12 gives the change in T2 Spearman and affinity from cap 50 to cap 500. Methods A and C do not change. For the mixture methods B and D the largest absolute change in T2 Spearman is 0.0023 (log EB05, method B), and the largest change in affinity is 0.0037 (log EBGM, method D). All are far below the 0.01 level that we treat as interpretable (Section 4.2), and they are smaller than the differences between methods in Sections 5.1 to 5.3.

**Table 12.** Change from cap 50 to cap 500 in T2 Spearman (range over 16 cells: 4 targets × 4 categories) and in affinity (range over 8 cells: 4 targets × 2 categories); a single value means no change beyond the fourth decimal. Source: results/shape_cap_sensitivity.csv.

| Method | T2, log EBGM | T2, log EB05 | Affinity, log EBGM | Affinity, log EB05 |
| --- | --- | --- | --- | --- |
| A | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| B | −0.0007 to 0.0002 | 0.0000 to 0.0023 | 0.0000 | 0.0000 |
| C | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| D | −0.0004 to 0.0011 | −0.0006 to 0.0016 | 0.0000 to 0.0037 | 0.0000 |

**What this check does not show.** First, the range of caps is narrow and the objective still falls at 500, so the result does not cover a much wider cap or no cap at all, where the high component could approach a point mass. Second, the check varies the cap only. It does not vary the structure of the prior, for example a mixture with a different number of components, which we did not fit. Third, the rank correlation over 15,504 or 33,915 candidates is dominated by the bulk of the ranking, and the overlap looks only at the 20 leading candidates, so the check says little about the order of candidates in between. Fourth, the single-Gamma insensitivity is expected, because no bound is active, and carries no information about the cap. Fifth, that rankings do not change with the cap does not give the high component a chemical meaning, since its mean and weight are stable but its width is set by the cap. Sixth, all entries are point estimates on one split.

### 5.5 Candidate rankings

**Claim.** log EBGM puts the same candidate first under all four methods, whereas the first candidate of log EB05 depends on the method. In every leading candidate of the main rankings the weakest edge scores below 0. In 4M1X the weakest edge of a high-ranked candidate is more often metal–non-metal than metal–metal. These are descriptions of the rankings at cap 150. They do not evaluate the candidates: Sections 5.1 to 5.3 compare whole rankings with the future targets, and we computed no hit rate for leading candidates.

**Leading candidates.** Table 13 lists the first candidate of each of the 16 main rankings. With log EBGM it is Pt-Pd-Rh-Au-Ag for 5M and Pt-Pd-Au-Ag plus Te for 4M1X under all four methods. With log EB05 it is Ni-Co-Fe-Mn-Cr for 5M under method A and Pt-Cu-Pd-Au-Ag under methods B to D, and Ni-Co-Fe-Cr plus P for 4M1X under all four methods. The mean score of the leader is above 0 except for method C with log EB05 (−0.069 for 5M, −0.032 for 4M1X), so under the independence background the ten-edge summary of the best candidate lies below the background level, which agrees with the lower scores of Section 5.3. The weakest edge of every leader has a negative score, from −0.039 (Rh-Ag, method A, log EBGM) to −0.833 (Cu-Au, method C, log EB05). A high mean therefore does not mean that all ten edges exceed the background level, which is why we report the weakest edge (Section 3.4).

**Table 13.** First candidate of each main ranking, cap 150. Mean score is the ten-edge mean of the log pair score named in the second column; the weakest edge is the edge with the lowest pair score, given on the same log scale. Source: results/rankings/ranking_manifest.csv and the 16 ranking files.

| Task | Score | Method | First candidate | Mean score | Weakest edge | Weakest-edge score |
| --- | --- | --- | --- | --- | --- | --- |
| 5M | log EBGM | A | Pt-Pd-Rh-Au-Ag | 0.547 | Rh-Ag | −0.039 |
| 5M | log EBGM | B | Pt-Pd-Rh-Au-Ag | 0.710 | Rh-Ag | −0.070 |
| 5M | log EBGM | C | Pt-Pd-Rh-Au-Ag | 0.379 | Rh-Ag | −0.220 |
| 5M | log EBGM | D | Pt-Pd-Rh-Au-Ag | 0.558 | Rh-Ag | −0.260 |
| 5M | log EB05 | A | Ni-Co-Fe-Mn-Cr | 0.181 | Mn-Cr | −0.235 |
| 5M | log EB05 | B | Pt-Cu-Pd-Au-Ag | 0.212 | Cu-Au | −0.636 |
| 5M | log EB05 | C | Pt-Cu-Pd-Au-Ag | −0.069 | Cu-Au | −0.833 |
| 5M | log EB05 | D | Pt-Cu-Pd-Au-Ag | 0.054 | Cu-Au | −0.829 |
| 4M1X | log EBGM | A | Pt-Pd-Au-Ag + Te | 0.422 | Au-Te | −0.172 |
| 4M1X | log EBGM | B | Pt-Pd-Au-Ag + Te | 0.581 | Au-Te | −0.188 |
| 4M1X | log EBGM | C | Pt-Pd-Au-Ag + Te | 0.245 | Au-Te | −0.376 |
| 4M1X | log EBGM | D | Pt-Pd-Au-Ag + Te | 0.412 | Au-Te | −0.397 |
| 4M1X | log EB05 | A | Ni-Co-Fe-Cr + P | 0.215 | Cr-P | −0.586 |
| 4M1X | log EB05 | B | Ni-Co-Fe-Cr + P | 0.250 | Cr-P | −0.581 |
| 4M1X | log EB05 | C | Ni-Co-Fe-Cr + P | −0.032 | Cr-P | −0.756 |
| 4M1X | log EB05 | D | Ni-Co-Fe-Cr + P | 0.013 | Cr-P | −0.754 |

**Composition of the leading 20.** Table 14 counts how often six metals occur among the 20 best 5M candidates. With log EBGM, Pt, Pd, Au and Ag occur 11 to 20 times and Ni and Co at most twice. With log EB05 the counts of Ni and Co fall from 14 and 12 (method A) to 4 and 2 (method D) while those of Pt and Pd rise from 7 and 6 to 17 and 17. All three baselines contain Ni and Co in all 20 candidates and Au and Ag in none. The same holds for 4M1X: Ni and Co occur in 20 of 20 candidates for each baseline, in 17 and 16 (method A) down to 9 and 8 (method D) for log EB05, and in at most 5 and 4 for log EBGM. The non-metal differs too. Te occurs 6 or 7 times among the 20 best candidates of log EBGM and P 7 to 13 times for log EB05, whereas the baselines use P and S almost exclusively (binary cosine: P 11, S 8, N 1; reduced paper cosine: P 13, S 7; popularity: S 7, P 6, N 6, Se 1).

**Table 14.** Occurrences of six metals among the 20 best 5M candidates (maximum 20). Cap 150 for the main methods. Source: computed from the ranking files.

| Ranking | Ni | Co | Pt | Pd | Au | Ag |
| --- | --- | --- | --- | --- | --- | --- |
| A, log EBGM | 2 | 1 | 17 | 18 | 15 | 12 |
| B, log EBGM | 2 | 1 | 17 | 19 | 18 | 16 |
| C, log EBGM | 0 | 0 | 19 | 20 | 17 | 11 |
| D, log EBGM | 0 | 0 | 16 | 20 | 19 | 17 |
| A, log EB05 | 14 | 12 | 7 | 6 | 6 | 4 |
| B, log EB05 | 9 | 7 | 12 | 12 | 12 | 7 |
| C, log EB05 | 6 | 4 | 14 | 14 | 11 | 8 |
| D, log EB05 | 4 | 2 | 17 | 17 | 17 | 10 |
| Binary cosine (BL) | 20 | 20 | 4 | 1 | 0 | 0 |
| Paper cosine, reduced (BL) | 20 | 20 | 0 | 0 | 0 | 0 |
| Popularity (BL) | 20 | 20 | 6 | 3 | 0 | 0 |

**Weakest edge in 4M1X.** Each 4M1X candidate has four metal–non-metal edges among its ten, so a weakest edge drawn at random would be metal–non-metal in 40% of candidates; this is a counting reference and not a null model, because the edges are not exchangeable. Over all 33,915 candidates the share is 44.6% to 49.4% for the main rankings, only slightly above that reference (Table 15). It rises at the top. Among the 100 best candidates the share is 83% to 87% for log EBGM, 48% to 60% for log EB05 and 6% to 34% for the baselines, and among the 1,000 best it is 54% to 59%, 34% to 45% and 12% to 24%. The leaders of log EBGM therefore pair strong metal–metal edges with a lower-scored edge to the non-metal (Au-Te in Pt-Pd-Au-Ag plus Te), and the leaders of log EB05 do the same with Cr-P. We did not analyse why.

**Table 15.** Share of 4M1X candidates whose weakest edge is metal–non-metal, in percent. Cap 150 for the main methods. Source: computed from the ranking files, using the order of the average rank.

| Ranking | All 33,915 | Best 100 | Best 1,000 |
| --- | --- | --- | --- |
| A, log EBGM | 49.4 | 84 | 59.0 |
| B, log EBGM | 49.1 | 87 | 55.4 |
| C, log EBGM | 46.3 | 83 | 54.3 |
| D, log EBGM | 45.7 | 86 | 53.8 |
| A, log EB05 | 47.0 | 48 | 42.6 |
| B, log EB05 | 47.8 | 55 | 44.6 |
| C, log EB05 | 44.6 | 48 | 34.3 |
| D, log EB05 | 45.5 | 60 | 37.9 |
| Binary cosine (BL) | 27.0 | 28 | 23.7 |
| Paper cosine, reduced (BL) | 30.4 | 6 | 11.9 |
| Popularity (BL) | 34.6 | 34 | 12.6 |

**What this does not show.** First, nothing in this section tests whether a leading candidate is a good combination. The metrics of Sections 5.1 to 5.3 are correlations over whole rankings, and we computed no hit rate or other top-k measure. Second, Pt-Pd-Rh-Au-Ag is a set of noble metals, and cost, stability, synthesis route and HER activity were not evaluated, so no leader is a recommendation. Third, the weakest edge is reported and not used as a filter, and we did not evaluate how a filter would change the rankings. Fourth, the non-metal of a 4M1X candidate is not necessarily a dopant in the underlying records. Fifth, the counts in Tables 14 and 15 come from one ad hoc computation on the ranking files, not from a stored metric file, and the scores of the baselines are on their own raw scale, so their weakest-edge scores are not comparable with the log scores of Table 13; Appendix A lists the files used. Sixth, all entries are single descriptive values with no intervals.

## 6 Limitations

<!--TODO:6-->

## 7 Conclusion

<!--TODO:7-->

## Appendix A Reproducibility

<!--TODO:A-->

## Appendix B Self-review and claim-evidence map

<!--TODO:B-->

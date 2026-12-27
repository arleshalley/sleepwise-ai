# SLEEPWISE AI — Day 9 learning and methodology notes

## 1. Why nested cross-validation?
Hyperparameters are settings selected before fitting a model (e.g., regularization, tree depth and learning rate). Coefficients and splits learned during training are model parameters. Trying several hyperparameter combinations and reporting the best score on the SAME cross-validation used to choose them is optimistic because random favorable outcomes contribute to the selection. A second, untouched outer validation loop evaluates the procedure of choosing parameters, not just a fixed specification.

### Clinical analogy
Imagine comparing two screening-score designs with multiple thresholds. If you adjust the score after seeing the outcomes of all patients in your evaluation cohort, you cannot claim an unbiased evaluation on those same patients. Use a development subset to compare designs and an untouched validation subset to estimate how that development process performs. Similar patient profiles must stay together. Our groups are reconstructed profile proxies, not verified patient identifiers; they help constrain leakage, not prove clinical independence.

### Data flow
Historical project cohort: 109 unique predictor/target profiles, 51 full-reference components; strict 9-feature Protocol F has identical grouping and fold assignment to prior reported Day 8.
For each fixed outer fold k:

    OUTER VALIDATION groups (never provided to tuning functions)
    OUTER TRAIN groups
       -> 3 group-disjoint inner folds
       -> each candidate: fit train-only pipeline, predict inner held-out profiles
       -> pool exactly-once inner OOF p_i, compute Brier and AUC
       -> choose best LR and best GB; choose a family on inner scores
       -> fit selected candidates and fixed baselines on entire outer train
       -> obtain predictions on outer validation groups once
    combine 5 outer held-out folds -> exploratory comparison

The code uses the verified manifest from Day 8 rather than generating a new outer split. Inner fold creation only sees the current outer training subset. If class support or group constraints fail, do not lower tolerances or switch to row-level CV.

Day 8 already compared model families and feature subsets using these same outer folds. Therefore Day 9 nested CV corrects the additional within-Day-9 tuning bias conditional on that selected configuration; it does not provide independent validation of the whole project or eliminate prior researcher selection. An external/untouched dataset is necessary.

## 2. LR regularization
For encoded x, logit z=b+w^T x and p=1/(1+exp(-z)).
Binary negative log likelihood per profile:
L = -(1/n) Σ [y_i log(p_i)+(1-y_i) log(1-p_i)].
Regularized objective (schematic; solver-dependent scaling):
- L2: L + λ Σ w_j²
- L1: L + λ Σ |w_j|

L2 shrinks coefficients smoothly; L1 can shrink some to zero. Logistic intercept is not typically penalized by these solvers. Standardize numeric inputs using training mean/SD; one-hot encode train categories and ignore unknown levels. C is inverse regularization strength in the sklearn API; this experiment expresses C_equivalent ∈ {.1, 1, 10}, where smaller C means stronger regularization. On a version exposing alpha instead, use alpha=1/C_equivalent, following the previously reported sklearn transition. The code inspects API support and uses SAGA for both L1/L2 tuned candidates (with modern l1_ratio=1 or 0; older versions explicit penalty). The exact original fixed LR pipeline stays separate (default solver/regularization, max_iter 2000), so a tuned candidate can differ in solver as well as penalty. Nonconvergence is logged as an infeasible candidate instead of silently accepting it. The baseline is included in every family search.

Clinical analogy: a score with too many flexible weights fitted to a few patients may overfit. Regularization pulls extreme estimated weights toward simpler rules. Coefficients describe conditional associations, not causes.

## 3. Gradient Boosting hyperparameters
Initialize log odds F_0=log(π/(1-π)) for train prevalence π.
At step m, residual direction r_i=y_i−sigmoid(F_{m−1}(x_i)).
Fit a shallow regression tree h_m to improve the loss (including leaf updates). F_m(x)=F_{m−1}(x)+η h_m(x).
p(x)=sigmoid(F_M(x)).

- M=n_estimators: number of boosting stages (40 or 80).
- η=learning_rate: update magnitude (.03 or .05).
- max_depth: interaction/complexity cap (1 or 2).
- min_samples_leaf: controls local estimates (3 or 5).
The 16 combinations include the exact Day 8 GB (80, .05, depth 2, leaf 3); the implementation lists it once as the fixed candidate. Smaller depth, larger leaves or less total boosting can regularize; the best trade-off is empirical.

Grid: 7 LR candidates and 16 GB candidates including fixed baselines. Random: sample a prespecified number of additional discrete candidates per family without replacement, fixed seed; baseline always included. No outer results decide sampling. Compute cost scales roughly as number of candidates × inner folds × outer folds, plus refits. Since all groups come from one small source, wide searches can still be unstable.

## 4. Inner selection rule
For an outer train partition T, collect exactly one probability per T profile from a group-disjoint inner validation fit. Let p_i,c be the prediction for candidate c. Select
c* = argmin_c [(1/|T|) Σ_{i∈T}(p_i,c-y_i)²].
Ties: maximize pooled inner ROC AUC, then prefer exact fixed baseline, then candidate ID. Choice of primary Brier is intentional because Day 8 showed good ranking but differing probability quality and classification. Brier measures squared probability error (discrimination and calibration combined); it is not an isolated calibration metric. Do not use outer Brier, F1, AUC, prevalence or outcomes to modify chosen parameters or threshold.

Per-family c_LR* and c_GB* give LR-tuned and GB-tuned procedures. Choose best of those same winners by the primary/tie criteria for family-selected. Each outer fold may select different parameters/families; this evaluates the selection rule, not performance of a single deployed parameter vector. Do not fit a final model or pick parameters from most frequent winner without a new explicit development procedure and independent evaluation.

## 5. Code walkthrough and integrity
- data_digest(): exact same normalized prepared CSV hash as Day 8. Compare metadata source rows, profiles, positives and historical counts.
- select_manifest(): select F/reduced rows, integer-check IDs and labels, require valid false exposure flags; require known audited assignment digest for original data.
- load_verified(): compare all identities, labels and recomputed group partitions (canonical group numbering), exact fold set, group disjointness and exact-input exposure from predictor tuples. A hash verifies bytes/manifest ordering conditional on the earlier metadata; it is not a patient-level provenance proof.
- make_inner(): generate split only within outer train with the same Day 8 grouped splitter. Check both classes, groups, coverage and exact-input exposure. Persist GLOBAL deduplicated profile IDs for audits.
- run(): map those global inner train/valid positions into a private outer-training dataframe before tuning functions receive data. Thus selection never sees outer test outcomes. Preflight all inner splits first.
- candidates(): enumerate finite, prespecified grid or deterministic random subset; include baseline.
- evaluate_candidate(): fresh estimator and pipeline each fold; hold exactly one probability for each inner profile, compute pooled score and fold metrics. Mark convergence failure, retain successful candidates; stop on structural errors.
- choose(): deterministic Brier criterion. It sees only inner scores. No score-dependent outer indexing.
- fit_outer(): fresh fit of selected/fixed candidate on entire outer training set; measure single-row prediction and pickle proxy. Reuse fit and predictions if same candidate chosen by multiple procedures, ensuring comparisons exact for identical fits. Median cost reflects outer refit/inference; search effort is separately reported as sum of completed inner fits (excluding partial failed fits and overhead).
- paired_bootstrap(): verify one-to-one paired IDs, labels, groups, folds across methods, resample whole groups with replacement, same resamples for all methods.
- visualize.py: uses existing saved reports; no fitting or data on chart generation.

## 6. Interpretation and uncertainty
AUC is probability positive ranks above negative plus half ties. F1 is 2PR/(P+R), threshold fixed at .5. Brier = mean (p−y)^2. AP is weighted precision across recall increases (not trapezoidal PR-AUC). Lower log loss penalizes confident errors. In Day 8 F/reduced LR had Brier .0592, GB .0610, so a higher AUC alone is not enough to justify complexity.

Outer pooled scores: compare all five procedures on 109 aligned profiles. Delta = candidate minus reference. Positive ΔAUC/F1 favors candidate; negative ΔBrier favors candidate. Report original labels, confusion counts, fold variability and costs. Pooled cross-fold AUC compares scores from different fits and may differ from fold-mean AUC. Fold standard deviation is descriptive, not a confidence interval. Parameters might vary across folds because the training partitions are small and overlapping.

Conditional group bootstrap: for B replicates, sample G whole groups with replacement from the G verified group IDs. Include all profiles for each drawn group, repeated if group drawn repeatedly. For each replicate, compute both procedures on the exact same profile indices and take their difference. Report point difference on original sample and 2.5/97.5 percentiles of valid replicate differences; skip replicates with only one class. Default B=1000, reproducible seed 2026. Important: predictions, the chosen hyperparameters and outer fits are fixed; this quantifies resampling fluctuation conditional on available OOF scores. It does NOT propagate training or selection uncertainty, overlapping-fold dependence or source bias, and is not an independently validated confidence interval or hypothesis test. No p-values, no claim of significance from intervals excluding zero. Multiple exploratory comparisons also inflate apparent performance. Later use independent cohorts or appropriately resampled nested fitting.

## 7. Decision rule after actual run (qualitative)
First audit original-data parity, fixed assignments and inner separation. If there is a mismatch, stop interpreting changes. Then evaluate:
- If tuned LR improves inner score but not outer score, tuning may have overfit selection variability; preserve simpler fixed baseline as a research candidate.
- If tuned GB has better held-out Brier/recall with similar discrimination, stable folds and acceptable cost, keep it as a challenger. Do not assert statistical or clinical superiority on small data.
- If nested family selection performs similarly or worse than fixed LR, simplicity remains valuable.
- Examine selected candidate frequency but do not choose a deployment model from outer scores; outer review is exploratory, and external validation is required.
- Keep threshold .5 fixed and do not claim it is clinically justified. Probability calibration is deferred (small sample); Brier alone is not proof of calibration. Later calibration/threshold selection must use group-disjoint inner evaluation or separate development cohort and untouched external validation, not outer test scores.
- Measure actual Apple Core ML conversion and device inference separately; Python pickle and Mac warm latencies are proxies only.

## 8. Coding challenge
1. Modify candidate search to add C_equivalent=.01. Run a new report directory, never change outer manifest. What changes? (Additional exploratory tuning candidate; not independent evidence.)
2. Change random_n to 3. Why must subset be fixed before looking at outer scores? (Avoid adaptive search bias.)
3. Compare selected families across folds. Does instability imply deployment readiness? (No; small-group uncertainty.)
4. Inspect inner_assignments.csv: verify every outer-training profile appears exactly once. Try tampering one outer fold in a copy: the verified hash check rejects it.
5. Calculate Brier manually on three made-up labels y=[0,1,1] with p=[.2,.7,.9]: (.04+.09+.01)/3=.046667. Which criterion are we optimizing? (Overall probability accuracy.)
6. AUC .98 vs .97 while Brier .08 vs .06: which is necessarily best? Neither. The prespecified criterion favors lower Brier but consider other outcomes and costs.
7. Why can a paired bootstrap sample contain repeated profiles? Because whole clusters are sampled with replacement. No model is trained in this bootstrap.
8. Why is family-selected OOF not a frozen single model? It estimates a selection procedure across different outer training sets.
9. Can the same outer CV certify the full application? No; prior ablation/shortlisting saw these data, original source provenance may be limited, not external or prospective validation.

Suggested 5+ hours: 45 min validation and review; 60 min LR regularization/GB math; 60 min nested code tracing; 45 min test and benchmark; 60 min interpretation and uncertainty; 30 min docs/Git review.

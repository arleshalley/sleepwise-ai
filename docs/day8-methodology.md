# Day 8 — Methodology, learning guide and assessment

## Clinical analogy and scientific scope

Repeated measurements from the same patient must not cross train/validation partitions and be called independent validation. Here groups are proxies based on similar measured profiles, not verified patient identities. The model predicts a contemporaneous self-reported label (1 = quality <=6, 0 = >=7); it neither diagnoses a sleep disorder nor forecasts future health.

## A. Duplicate-aware protocol

Full: Gender, Age, Occupation, Sleep Duration, Physical Activity Level, Stress Level, BMI Category, Systolic_BP, Diastolic_BP, Heart Rate, Daily Steps. Reduced removes Diastolic_BP and Daily Steps. Minimal uses Sleep Duration and Stress Level. Extended: no_occupation is reduced without Occupation; no_sleep_stress is full without Sleep Duration and Stress Level; two single feature variants.

Deduplicate full predictors + target; preserve conflicting labels on identical predictors and group them together. Each distinct predictor/target profile gets equal weight, not original-row frequency. Group connections ignore target and exclude IDs and label proxies outside the allowlist.

Distance: d(x,z) = max_j |x_j-z_j| / tolerance_j. Link only if categories present are equal and d <= 1 + 1e-9. Tolerances:
- Age: 1; Sleep Duration: 0.2 hours; Physical Activity Level: 5; Stress Level: 1.
- Systolic_BP/Diastolic_BP: 3 each; Heart Rate: 2; Daily Steps: 500.

Union-find builds connected components: 6.0, 6.2 and 6.4 can chain when all other fields agree even though the endpoints are farther than .2. Grouping uses full-cohort predictors for predefined partition construction, never target for links or validation scores for adjusting tolerance. Class labels are used for stratification only. Fit transformations strictly within each split.

    Original 374 rows
      -> 109 deduplicated profiles (historical)
      -> full-feature graph -> 51 reference groups (historical)
         D: shared full-reference partition
         E: merge reference groups + exact selected-input matches
         F: merge reference groups + near selected-input matches
         -> audit feasibility -> common outer folds or INFEASIBLE

D can have repeated selected inputs even if reference groups are disjoint. E forbids exact input overlap. F also forbids direct near input links between folds. With only one giant component in F-minimal, there is no valid five-fold group split. It is not a software failure. Exact-input exposure = validation profiles with an identical selected-feature tuple in training / number of held-out profiles.

All completed configurations verify both classes, disjoint train/valid groups and complete OOF coverage. Identical canonical partitions reuse identical folds; different partitions describe different generalization conditions. No random-row fallback or seed shopping.

## B. Model mathematics

Let x be encoded predictors, y ∈ {0,1}, and p(x) the estimated score for class 1.

| Model | Fixed Day 8 design |
|---|---|
| Dummy | prior |
| Logistic | default regularization, max_iter 2000 |
| Tree | depth 3, min leaf 3 |
| KNN | k=5, inverse-distance weighting |
| Random Forest | 100 trees, depth 5, min leaf 2 |
| Extra Trees | 100 trees, depth 5, min leaf 2 |
| Gradient Boosting | 80 trees, rate .05, depth 2, min leaf 3 |
| Soft voting | equal average of LR, RF, GB |
| Group stacking | 3 inner grouped folds, logistic meta-model on LR/RF/GB OOF scores |

Settings are fixed comparison choices, not tuned winners; previous exact LR/tree hyperparameters are unavailable. No ordinary SVC(probability=True), default stacking or ungrouped tuning because hidden CV might mix groups.

**Logistic regression:** z=b+wᵀx; p=1/(1+exp(-z)). Objective = average binary cross-entropy + λ||w||² (regularization scaling is convention-dependent). exp(w_j) is odds ratio per one encoded unit holding other predictors fixed; standardized numeric coefficients are per training-fold SD. NOT causal. Analogous to a continuous weighted clinical score.

**Decision tree:** Gini G=1-p²-(1-p)². Split to maximize G_parent−n_L/n·G_L−n_R/n·G_R. Leaf scores are observed class fractions; limited depth and leaf sizes regularize. Flexible rule interactions.

**KNN:** d_i=||x-x_i||₂; score p=Σ w_i y_i / Σ w_i for closest k training vectors, w_i proportional to 1/d_i (the implementation handles zeros). One-hot and standardization matter. Particularly susceptible to repeated inputs.

**Random forest / Extra Trees:** p=(1/B)Σ p_b. RF averages bootstrap/random-feature trees; Extra Trees randomizes candidate split thresholds and normally uses full training set for each tree. With equal individual variance σ² and mean correlation ρ, Var(mean)=σ²[ρ+(1−ρ)/B]. Correlation limits variance reduction; all trees operate on current training fold.

**Gradient boosting:** initialize log-odds F₀=log(π/(1−π)) from training prevalence. Stage residual r_i=y_i−sigmoid(F_{m−1}(x_i)). Fit tree to negative gradient with leaf updates, then F_m=F_{m−1}+ηh_m. Final p=sigmoid(F_M). Unlike bagging, stages are sequential.

**Soft voting:** p=(p_LR+p_RF+p_GB)/3. Example .70,.85,.55 → .70. Scores may be imperfectly calibrated, averaging does not guarantee improvement.

**Group-aware stacking:** each outer train fold is subdivided into 3 inner group-disjoint folds. Fit each base learner on inner train and score ONLY inner validation. Assemble exactly one inner OOF vector z_i=(p_LR,i,p_RF,i,p_GB,i) for every outer train row. Learn p_stack=sigmoid(a+bᵀz) using that matrix and outer train labels. Refit base models on all outer train, then form outer validation vectors and score with fitted meta learner. No outer test rows are used in either stage. Infeasible inner grouping skips the complete stack configuration. No hidden CV.

    Outer train groups -> inner grouped splits -> base inner OOF -> fit meta LR
                       -> refit base models on all outer train
    Outer test groups -> base probability vector -> trained meta LR -> outer OOF

## C. Follow the implementation
1. prepare(): validate schema and finite values, select known predictors, stable dedup and forbid target in model/group features.
2. near_groups(): pairwise normalized distances; union-find. Worst-case O(n²p) time and O(n) union storage, acceptable for these small cohorts.
3. make_splits(): class-containing group counts and shuffled stratified group splitting. Audit folds before training.
4. build_preprocessor(): one-hot handles unseen categories; numeric standardization for LR/KNN only. Entire transform fits within train, including inner folds. No global preprocessing.
5. fit_fold(): fresh candidate, train clock includes pipeline and stacking inner training. Warm-up and 5 prediction timing repetitions.
6. run(): reuse partitions, pool each validation prediction once, track exposure. Classify at fixed .5. Paired contrasts verify fold/profile/label/group identity before subtraction.
7. plot_all(): consumes only held-out results, never fits.

## D. Metrics, complexity, interpretation
- Recall/sensitivity = TP/(TP+FN), specificity = TN/(TN+FP), precision = TP/(TP+FP), F1 = 2PR/(P+R). Balanced accuracy = (sensitivity+specificity)/2.
- ROC AUC: probability a random positive ranks higher than a negative (+half credit ties). AP is the weighted sum of precision as recall increases, not trapezoid PR-AUC. Prevalence is PR baseline.
- Brier = (1/n)Σ(p_i−y_i)²; log loss = −(1/n)Σ[y log(p)+(1−y)log(1−p)] with numerical clipping. Both lower is better. Calibration curve compares mean prediction with observed positive fraction in each bin.
- Profile-weighted pooled OOF metrics do not represent original-row-weighted performance. Fold means/SD show variability, not independent confidence intervals: training sets overlap, groups unequal. Pooled AUC compares scores from multiple fits; inspect fold AUC as well. Sparse calibration bins are especially unreliable at n=109.
- Apparent training AUC minus validation AUC is an overfit diagnostic; training scores for stacking use refitted base learners, so interpretation requires caution.

Structural complexity: LR O(p) prediction; tree O(d); RF/ET O(Bd); boosting O(Md); brute-force KNN O(np), implementation may differ. Voting and stacking sum base inference costs; stack has meta cost and 9 inner base fits + 3 full outer base refits + 1 meta fit per outer fold. No universal parameter count: tree nodes, linear coefficients and stored KNN rows are reported separately.

Median fold pipeline fit seconds, warmed single-row milliseconds, warmed batch milliseconds and per-profile batch cost, and pickle bytes are measured on one thread. Pickle bytes approximate serialized Python estimator size, NOT Core ML size, runtime memory or device latency. Stack pickle also contains tiny audit information. No pickle is delivered or loaded. Timings depend on hardware/version/load, so measure on Intel Mac. Pareto minimizes Brier and bytes and maximizes AUC; a nondominated point does not imply clinical utility or low latency.

## E. Scientific conclusions to write after running
Start with feasibility and historical parity. Compare candidate vs logistic in SAME protocol and feature set: positive ΔAUC/F1/AP or negative ΔBrier favors candidate; size and latency ratio >1 costs more. Never compare the exposed D-minimal to a strict F-full as a paired model effect. Focus on strict full/reduced feasibility; minimal can be investigated in E but F-minimal is infeasible historically. Inspect FN/FP, calibration and fold variability. If complexity gives little gain, prefer simpler research candidate for interpretability; if it appears useful, shortlist and independently evaluate. No prespecified clinically meaningful margin is established here. Selecting the highest OOF score yields optimistic selected-model performance; nested selection or independent validation is required. No clinical deployment until provenance, temporal alignment, external validation, prospective utility and patient-level privacy are resolved.

## F. Coding challenge and assessment
1. Add a fixed shallow RF (depth 2), leaving folds unchanged. How? Register model + name, run new output directory, compare on identical profile/fold IDs. This is another exploratory experiment.
2. Why isn't a row-wise split the primary evaluation? Related/repeated profiles could cross the split.
3. Why is D-minimal exposed? Reduced input space makes different full profiles indistinguishable.
4. Why is F-minimal infeasible? Connected-component chaining collapses groups.
5. Why must the stacking meta learner see inner OOF scores? In-sample base outputs are optimistically biased; unseen groups need independent predictions.
6. AUC .98 vs .97 and Brier .10 vs .06: is .98 necessarily better? No; probability quality, variation and cost differ.
7. What if LR uses 5 KB and RF 500 KB with similar metrics? Document the measured tradeoff and verify on target hardware.
8. Can we infer clinical causal effects? No.
9. What goes to Day 9? A verified research shortlist and aggregate benchmark, not a clinically validated winner.

Suggested 4–6 hours: 45 min validation and tests; 70 min model equations; 60 min stack trace; 45 min benchmark; 60 min interpretation; 20 min Git review.

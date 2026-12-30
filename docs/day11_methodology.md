# Day 11 — Advanced Model Explainability, Feature Attribution & Robust Error Analysis

## 1. Research charter (freeze before viewing results)

**Primary:** raw tuned L1 logistic regression selected on the historical Day 9 inner folds; predict class 1 iff p ≥ 0.50.
**Challenger:** raw tuned gradient boosting selected on the same historical inner folds; same threshold. No model search, feature selection, calibration, threshold optimization, test-driven exclusions, or deployment selection occurs in Day 11.

The target is the historical dataset label `Low_Sleep_Quality` (binary low self-reported sleep quality), not a diagnosis of insomnia, obstructive sleep apnea, or other disorder. The unit is a deduplicated profile, not a verified unique patient. F/reduced is a prespecified conservative validation protocol (target-blind near-input connected-component groups merged with historical reference groups); no group appears in both training and validation. Same exact selected inputs must not cross a split. F/minimal was historically infeasible, and it is not resurrected. The reduced features are Gender, Age, Occupation, Sleep Duration, Physical Activity Level, Stress Level, BMI Category, Systolic_BP and Heart Rate. Do not add the target-generating quality score, disorder label, or identifiers. Age, sex/gender and job categories are dataset variables, not protected-group fairness conclusions.

This is a **retrospective descriptive interpretation of already studied OOF predictions**. The primary/challenger decision was informed by Days 9–10 outcomes on this dataset. This is not a new independent evaluation, and the previously observed performance must not be advertised as unbiased external confirmation or clinical validity. The aim is to understand behavior of fixed models under verified folds. No conclusions from Day 11 are allowed to trigger further tuning on these same held-out folds. Future changes require a new independent evaluation cohort and prospectively specified plan.

## 2. Verified historical identity

Actual normalized data digest:
`873c591eb4b133181236957c4a338cb6c01eac9b98ae266420380594cafd00c1`

Actual outer manifest digest:
`1a201476d5f1adeada9b07dc6843e2192be1626d34dc22482a3e03bbb233324a`

Actual Day 9 inner manifest digest:
`28e52070e20c64678ec6265a96d527c8c72e5b74bf26be0e75879b9fc9a00572`

The original 374 records reduce to 109 exact deduplicated profiles and 51 conservative F/reduced groups (36 positives, 73 negatives). These are not 374 independent observations. The historical outer manifest retains five folds (22,22,22,22,21 profiles), validates both classes and all original identities, and is never regenerated. Its SHA-256 represents ordered identity tuples, not raw CSV bytes. The inner membership digest is likewise canonical. Read Day 8 manifest + metadata, Day 9 selections + predictions and Day 10 raw OOF predictions + copies of historical assignments. Mismatches stop execution; there is no automatic fallback.

| Historical fold | Tuned L1 LR ID | Tuned GB ID |
|---:|---|---|
| 1 | lr_06 | gb_13 |
| 2 | lr_04 | gb_13 |
| 3 | lr_04 | gb_09 |
| 4 | lr_04 | gb_12 |
| 5 | lr_04 | gb_15 |

The LR IDs correspond to fixed original L1 grid settings C equivalent 10 (lr_06) and 1 (lr_04); the exact API mapping is inherited from Day 9. Each fold refits exactly one candidate per family on its outer training partition only. Preprocessing fits there only. Day 11 compares each raw OOF probability with both historical exports (maximum absolute difference ≤ 1e-6) and requires identical fixed-threshold classifications. Explain the outer held-out profiles with the corresponding trained model; never fit a model on a held-out profile. Same background and permutation plan for both families. No full-data deployment model is produced.

Historical Day 9/10 reference (rounded; **not new Day 11 computed values**):

| Model | ROC AUC | Brier | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw tuned LR | .983828 | .036597 | .945946 | 70 | 3 | 1 | 35 |
| Raw tuned GB | .990487 | .041584 | .916667 | 70 | 3 | 3 | 33 |

Day 10 did not justify deploying a calibrated/adaptive procedure; raw 0.5 is a **research convention**, not a risk/intervention threshold for patient care.

## 3. Logistic coefficients, odds and stability

For transformed input z, with a binary positive-class model:

- η(x) = β₀ + Σ βⱼ zⱼ; p(x) = sigmoid(η) = 1 / (1 + exp(−η)).
- Odds = p/(1−p) = exp(η); a contrast Δη has model odds multiplier exp(Δη).
- L1 objective is a logistic loss plus a penalty proportional to Σ|βⱼ|; exact parameterization/solver comes from Day 9. L1 can zero coefficients and select among correlated predictors. A zero is not evidence of no clinical association.
- For a numerical training-only scaler zⱼ=(xⱼ−μⱼ)/σⱼ, raw slope is βⱼ/σⱼ. For a raw increment δ, Δη=δβⱼ/σⱼ and OR=exp(Δη). Fold-specific σ matters; averaging standardized coefficients alone can obscure raw contrasts.
- Reporting increments: Age +10 years; Sleep Duration +1 dataset hour; Physical Activity Level +10 original dataset units; Stress Level +1 scale point; systolic BP +10 original units (typically mmHg); Heart Rate +10 original units (typically bpm). Units describe dataset variables; not a dose recommendation.
- For full one-hot encoding, the identifiable contrast between observed levels B and A is β_B−β_A; OR=exp(β_B−β_A). We report explicit lexically ordered level pairs, not exp(β_B) as if an omitted reference existed. An absent level is not given a zero coefficient or inferred effect.
- Fold stability: count positive/negative/zero contrasts (tolerance 1e-8), fraction of nonzero folds agreeing with majority sign, median and observed range of log-odds contrast/OR, number of folds with that contrast; sparsity reports zero/nonzero encoded coefficient counts per source input. Fold ranges are **not confidence intervals**; training sets overlap and regularization shrinks estimates.

Hypothetical example: β_sleep=−0.8, training σ=0.5 hours yields Δη=−1.6 for +1 hour and OR≈0.20. That means the model's conditional odds are multiplied by 0.20, not that sleep therapy reduces disease risk by 80%. A predictor OR is not a causal or inferential clinical odds ratio.

## 4. Exact finite-background interventional SHAP

We implement the Shapley attribution directly, not the third-party SHAP/TreeSHAP package. This avoids binary-wheel issues and makes each coalition auditable. The actual model score f is positive-class log odds, not hard class or probability; both models' scores are checked against their probabilities.

For one held-out profile x and raw source-feature subset S, define v_x(S) = (1/B) Σ_b f(x_S, b_{−S}), where b is an observed training background profile. B=min(12, number of training groups), selected without replacement using seed 42+outer_fold: one random profile per chosen group. The background is group-balanced, train-only, same for both models, and recorded. Every included original source feature keeps its one-hot levels together as one coalition member.

For feature j among m=9:
φⱼ(x)=Σ_{S⊆M\{j}} [|S|!(m−|S|−1)!/m!] [v_x(S∪{j})−v_x(S)].

All 2^9=512 coalitions are evaluated (not sampled). Weight also equals 1/[m × choose(m−1,|S|)]. The exactness refers to the defined finite background and coalition game, not a population SHAP estimate. Let base=v_x(∅); verify f(x)=base+Σφⱼ to numerical tolerance, then p=sigmoid(f(x)). Positive SHAP increases positive-class log odds relative to the fold's background; negative decreases them.

Hypothetical clinical analogy: a second-opinion panel begins at baseline log odds −1. Suppose sleep duration adds +1.2, stress adds +0.8 and other inputs sum to −0.3. Total = 0.7, probability≈0.668; threshold 0.5 yields a positive *research label*. No measured causal intervention follows.

Global magnitude Gⱼ=(1/N)Σ_i |φᵢⱼ|, plus equal-group aggregation = (1/G)Σ_g (1/n_g)Σ_{i∈g}|φᵢⱼ|. Report signed mean and within-fold mean absolute rank, median/range rank and fold SD. These compare attribution behavior; pooled fold-specific bases/models differ. Correlated inputs can share or shift attribution. Interventional hybrids can be clinically implausible, especially correlated physiologic measures; the method is not conditional SHAP and is not an intervention experiment. Background choice can affect magnitudes/ranks; this study uses a deliberately fixed finite background, no OOF selection of settings. Any later background sensitivity analysis is descriptive, not selection.

## 5. Duplicate-aware permutation importance

For each held-out fold, evaluate the fixed model at original profile inputs and calculate baseline Brier loss (p−y)². For each feature j and 30 fixed repeats, partition validation groups by their size. In each size stratum containing >=2 groups, generate a seeded random cyclic derangement of whole group blocks. Map sorted row positions from one donor group to another group of identical size, swap only source feature j, preserve observed feature marginal within the fold; never mix outer folds or fit anything. Unmatched groups remain unchanged. Seed = 2026+1000×outer_fold+repeat_index (0-based), common to both models/features. A group is eligible if an alternative group of identical size exists. Equal observed values can still result in unchanged features.

ΔBrierⱼ = average [(p_permuted−y)² − (p_original−y)²]. Positive means disrupting that feature worsened predictions in this experiment; negative is possible. Average over repeats, report repeat SD (not CI) and:
1. all-profile denominator, including unmatched unchanged profiles;
2. eligible-only denominator (undefined if no eligible profiles);
3. equal-group ΔBrier (each group contributes one mean);
4. eligible profile coverage and actually changed profile fraction.

Actual verified manifest preflight (does not require dataset feature values):

| Fold | Profiles | Groups | Eligible profiles | Eligible coverage |
|---|---:|---:|---:|---:|
| 1 | 22 | 8 | 5 | 22.7% |
| 2 | 22 | 8 | 4 | 18.2% |
| 3 | 22 | 12 | 10 | 45.5% |
| 4 | 22 | 11 | 11 | 50.0% |
| 5 | 21 | 12 | 13 | 61.9% |
| All | 109 | 51 | 43 | 39.45% |

Only 43/109 profiles can be moved by this matched-size design; 66 are fixed. All-profile magnitudes can be severely diluted, eligible-only estimates are conditional on the subset and cannot be called population-wide. Features such as gender may not actually change even when eligible. Perturbations can break dependencies; this is not causal importance, conditional permutation, or a randomization significance test. We do not change group definitions to inflate coverage or rank features as a selection procedure. The design is fixed; no need to force swaps when none are feasible.

## 6. Robust descriptive error analysis

At fixed p≥.5:
- TP, TN, FP, FN; sensitivity=TP/(TP+FN), specificity=TN/(TN+FP), balanced accuracy=(sens+spec)/2, F1=2TP/(2TP+FP+FN). Denominators without a class yield undefined metrics where appropriate. Brier=N⁻¹Σ(p−y)², log loss, ROC AUC and average precision describe complementary aspects.
- Inspect full OOF and per-fold metrics, per-group errors and count groups with ≥1 error; paired profile errors (both correct, LR only error, GB only error, both error); groups may appear in more than one paired category.
- Equal-group Brier = mean over group-specific Brier; compare with profile-weighted Brier. Local explanation for the largest squared-loss misclassified row and nearest-threshold correctly classified row per model (deterministic ties by profile ID). If no eligible example, omit it. Full local CSV includes all profiles; selected charts illustrate a case, not representative proof. Report error-sliced signed and absolute SHAP means by TP/TN/FP/FN and feature. Very few error profiles are expected, so comparison is descriptive only.
- Prespecified dimensions: Gender, BMI Category, Occupation, Age (<40 vs ≥40, illustrative nonclinical cut). Report profile/group and class support. Metrics only when ≥5 distinct groups, ≥5 positive AND ≥5 negative profiles, and ≥3 distinct groups represented in each class; otherwise suppress metrics. No subgroup significance testing or fairness certification. Group and cohort composition can confound differences. No intersectional sweep or retrospective bin changes.
- Conditional paired bootstrap: draw G group IDs with replacement from the 51 groups; retain every profile in the sampled group with multiplicity and same model predictions. Calculate each metric for both models on the same draw and difference GB−LR. Discard single-class replicates; report accepted/requested counts; 1000 draws with seed 2026, 2.5/97.5 percentile endpoints. Brier smaller is better; AUC, F1 and balanced accuracy larger is better. Intervals are uncertainty conditional on fixed historical OOF predictions, not uncertainty of the entire nested refitting procedure or proof of superiority. Groups are inferred, not verified identities; no external generalization guaranteed.

Clinical analogy: audit all records from one recurring clinical profile together rather than treating repeated entries as independent patients. False negatives and false positives merit reviewing the data and model contributions, but not automatically changing treatment or threshold. Threshold utility was a Day 10 research exercise. No clinical management action is implied here.

## 7. Outputs and privacy

All tables are CSV unless otherwise stated:

- Lineage: `metadata.json`, `outer_assignments`, `day9_inner_assignments`, `split_audit`, `parity`, `background_membership`.
- Performance: `summary`, `fold_metrics`, `oof_predictions`, `oof_errors`, `group_errors`, `paired_errors`, `error_outcomes`, `subgroup_metrics`, `paired_bootstrap`, `error_attribution`.
- LR: `coefficients`, `coefficient_stability`, `sparsity`.
- SHAP: `shap_values` (raw feature values plus individual attributions), `local_additivity`, `shap_fold_importance`, `shap_importance`, `local_examples`.
- Permutation: `permutation_fold`, `permutation_repeats`, `permutation_importance`.
- Seven figures (global SHAP, permutation, coefficient stability, local attribution, confusion, subgroup support, SHAP rank stability).

The actual run should produce 218 OOF prediction records, 1,962 SHAP feature rows, 218 additivity rows and 10 parity rows. All row-level outputs, identifiers, features, individual explanations and even small subgroup counts can expose sensitive data: keep the entire actual reports directory local unless formally reviewed/redacted. The ZIP contains only synthetic aggregate examples and actual manifest aggregate counts. Synthetic examples are not evidence about the real cohort.

## 8. Audit gates and interpretation

1. Data/outer/inner identity and group/no-exact-exposure checks pass.
2. Candidate IDs fixed, raw probabilities match Day 9 and Day 10 and exact threshold classifications agree.
3. Training-only background membership, additivity within numerical tolerance, OOF coverage one per model/profile, same fold assignments.
4. Report limited permutation coverage, unchanged fractions and unsupported subgroups; never label suppressed subgroup results as zero.
5. Evaluate flags for explanation (large |SHAP|, fold rank shifts, coefficient sign changes, correlated features, negative permutation Δ, high-loss errors), **not** a new selection criterion. If a discrepancy is found, audit data and code; do not tune against outer outcomes. If further model development is needed, freeze the new plan and gather fresh external/prospective data.

## 9. Reproducibility and limitations

The parent Days 8–10 source is required; Day 11 deliberately imports the exact historical validation and model implementations. Python 3.12.16/scikit-learn 1.8.0/pandas 2.2.3/NumPy 2.3.5 were tested here with generated synthetic profiles; the actual Mac Python 3.14 and Windows 3.15 environments must be tested locally. No direct SHAP wheel dependency is introduced. The actual original dataset was not available in this environment, so actual probability parity, performance and feature attributions remain to be verified on the user's machine. Actual historical outer/inner manifests were independently digested and aggregate permutation feasibility was computed. No real data plots are claimed. High historical discrimination could reflect narrow sampling, near-deterministic target proxies, self-reported variables, or dataset construction. A clinical model needs transportability, clinical utility, bias/privacy investigations and independent validation. 

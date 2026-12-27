# SLEEPWISE AI — Day 9 Scientific Validation Audit

**Date:** 28 December 2026  
**Experiment:** Hyperparameter optimization, nested cross-validation, robust model selection  
**Status:** PASS — output-level integrity and reproducibility; source-data provenance, local software tests and independent validation remain outstanding.

## Executive summary

On the original, previously examined SLEEPWISE dataset, the prespecified inner-Brier selection procedure chose an L1-regularized Logistic Regression in all five outer partitions. Its held-out pooled Brier score fell from 0.059208 (fixed LR) to 0.036597 (tuned LR), a 38.19% relative improvement; F1 rose from 0.901408 to 0.945946. Tuned Gradient Boosting achieved the highest discrimination (AUC 0.990487), but tuned LR had the best Brier, F1, accuracy and sensitivity at the fixed 0.5 threshold with a much smaller serialization footprint. The conditional paired group-bootstrap intervals all include or meet zero; these findings are promising rather than definitive evidence of superior generalization.

**Recommendation:** advance the nested L1-LR procedure as the primary exploratory research candidate, with tuned GB as challenger. Do not designate a final clinical model or select a full-data deployed C using held-out scores. Use an untouched, independent cohort for confirmation.

## 1. Dataset and validation integrity

Original source rows reported by metadata: 374; distinct profiles 109; target-positive 36; target-negative 73; groups 51 (35 singletons, maximum size 10, 0 mixed-target groups). Protocol F_near_inputs / reduced; 9 predictors. Metadata marks synthetic=false, grid search, 5 outer and 3 inner folds, seed 42, fixed classification threshold 0.5, bootstrap seed 2026, 1000 requested replicates.

Historical and current manifest rows match exactly, including labels, groups, fold IDs and reported exact-exposure flags. The canonical integer-tuple manifest SHA-256 was independently recomputed:

`1a201476d5f1adeada9b07dc6843e2192be1626d34dc22482a3e03bbb233324a`

| Outer fold | Held-out profiles | Positives | Negatives | Groups |
|---:|---:|---:|---:|---:|
| 1 | 22 | 8 | 14 | 8 |
| 2 | 22 | 7 | 15 | 8 |
| 3 | 22 | 7 | 15 | 12 |
| 4 | 22 | 7 | 15 | 11 |
| 5 | 21 | 7 | 14 | 12 |
| Total | 109 | 36 | 73 | 51 |

### Independent output-level audit

| Check | Result |
|---|---|
| Historical outer assignment parity, including group and label identity | 109/109 match |
| Outer group overlap | 0 |
| Reported selected-input exact exposure | 0/109 |
| Inner validation membership | 436 assignments; exactly one per outer-training profile per outer partition |
| Inner fold group separation | 15/15 pass |
| Outer-test intersection with inner memberships | 0 |
| Inner fold audit counts/positive counts | Reproduced all 15 rows from memberships |
| Candidate trials | 115/115 completed (35 LR; 80 GB) |
| Inner fit results | 345 (3 per trial); pooled Brier, accuracy, log loss and confusion totals reconcile |
| Family and joint selection | All 15 selected winners reproduced from prespecified inner Brier ranking and tie rules |
| Outer evaluations | 25 method/fold records; 20 unique refits reported, 5 reused |
| OOF records | 545, each method covers exactly 109 profiles, labels/groups/fold identities and threshold predictions match |
| All pooled and fold metrics | Independently recomputed from OOF probabilities |
| Historical baseline parity | All six checks passed; full-precision Day 8 summary matches within floating-point precision |
| Bootstrap estimates | All 18 deltas and interval endpoints independently reproduced using seed 2026 and whole-group resampling |
| Test evidence on user Mac | Not supplied in this upload; run pytest before declaring software acceptance |

The raw feature dataset is not available to this audit, so independent verification of the feature-level near-duplicate graph, normalized dataset hash, precise pipeline training behavior and provenance is not possible. Membership and reported exact exposure agree with the verified historical manifest. This audit establishes internal consistency of artifacts, not clinical validity.

## 2. Actual held-out pooled metrics

| Method | ROC AUC | AP | F1 | Brier ↓ | Log loss ↓ | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR fixed | .971461 | .935261 | .901408 | .059208 | .202697 | .935780 | .888889 | .958904 |
| GB fixed | .974886 | .943047 | .904110 | .060991 | .186802 | .935780 | .916667 | .945205 |
| LR tuned | .983828 | .962669 | .945946 | .036597 | .126458 | .963303 | .972222 | .958904 |
| GB tuned | .990487 | .979654 | .916667 | .041584 | .158652 | .944954 | .916667 | .958904 |
| Family selected | .983828 | .962669 | .945946 | .036597 | .126458 | .963303 | .972222 | .958904 |

Family-selected is **exactly identical** to LR-tuned OOF predictions because every inner family selection preferred Logistic Regression. It is not an independent fifth model or corroborating result.

| Method | TN | FP | FN | TP | Errors |
|---|---:|---:|---:|---:|---:|
| LR fixed | 70 | 3 | 4 | 32 | 7 |
| GB fixed | 69 | 4 | 3 | 33 | 7 |
| LR tuned | 70 | 3 | 1 | 35 | 4 |
| GB tuned | 70 | 3 | 3 | 33 | 6 |

The LR-tuned procedure corrected three previously wrong predictions, all false negatives, and made no new classification errors relative to LR fixed. False positives were unchanged. At the research threshold, accuracy increased by 2.75 percentage points, sensitivity by 8.33 percentage points; F1 increased 0.04454. Brier fell by 0.02261 (38.19% relative). GB-tuned Brier fell by 0.01941 (31.82% relative). GB-tuned scored higher AUC and AP than LR-tuned, but its Brier and log loss were higher and it missed two more positive profiles. These are profile-level retrospective results, not a patient-level diagnostic claim.

## 3. Hyperparameter selection stability

| Outer fold | LR winner | C-equivalent | Penalty | GB winner | Stages | Rate | Depth | Leaf | Inner Brier LR / GB |
|---:|---|---:|---|---|---:|---:|---:|---:|---|
| 1 | lr_06 | 10 | L1 | gb_13 | 80 | .05 | 1 | 3 | .03916 / .04942 |
| 2 | lr_04 | 1 | L1 | gb_13 | 80 | .05 | 1 | 3 | .06084 / .06234 |
| 3 | lr_04 | 1 | L1 | gb_09 | 80 | .03 | 1 | 3 | .04768 / .06416 |
| 4 | lr_04 | 1 | L1 | gb_12 | 80 | .03 | 2 | 5 | .05451 / .06921 |
| 5 | lr_04 | 1 | L1 | gb_15 | 80 | .05 | 2 | 5 | .02452 / .04913 |

LR family won 5/5, L1 won 5/5, C-equivalent=1 won 4/5. The modal choice is descriptive; not a separately validated final hyperparameter. Search stability is not proof coefficient sparsity or clinical feature importance. Actual coefficient nonzero counts and signs would need separate inspection. GB consistently chose 80 stages, with greater variation in depth, learning rate and leaf size.

## 4. Outer-fold variation

| Outer fold | LR fixed Brier | LR tuned Brier | GB fixed Brier | GB tuned Brier |
|---:|---:|---:|---:|---:|
| 1 | 0.12081 | 0.04258 | 0.14285 | 0.05592 |
| 2 | 0.04483 | 0.02405 | 0.02126 | 0.03366 |
| 3 | 0.03311 | 0.01631 | 0.03425 | 0.04005 |
| 4 | 0.04213 | 0.02815 | 0.01603 | 0.01642 |
| 5 | 0.05496 | 0.07357 | 0.09198 | 0.06283 |

LR improved Brier in four of five outer folds and worsened in fold 5. Fold 1 drove much of the improvement. GB improved Brier in two of five folds. Descriptive fold AUC SD: LR fixed .03093, LR tuned .02054, GB fixed .06190, GB tuned .01369. Brier SD: LR fixed .03533, LR tuned .02260, GB fixed .05472, GB tuned .01841. Overlapping training folds preclude treating SD as independent standard error.

## 5. Paired conditional group-bootstrap contrasts

All 1000 replicates accepted; 51 groups resampled with replacement, same sampled indices for both procedures. All 18 reported endpoints independently reproduced (maximum absolute difference approximately 1.1e-16). The following are the principal contrasts.

| Candidate − reference | Metric | Delta | Conditional 2.5th, 97.5th percentiles |
|---|---|---:|---|
| LR tuned − LR fixed | AUC | +.012367 | [-.012082, +.044123] |
| LR tuned − LR fixed | F1 | +.044537 | [.000000, +.103465] |
| LR tuned − LR fixed | Brier | -.022611 | [-.053879, +.003675] |
| GB tuned − GB fixed | AUC | +.015601 | [-.000362, +.052722] |
| GB tuned − GB fixed | F1 | +.012557 | [-.042417, +.083390] |
| GB tuned − GB fixed | Brier | -.019407 | [-.056234, +.006856] |
| GB tuned − LR tuned | AUC | +.006659 | [-.002525, +.030130] |
| GB tuned − LR tuned | F1 | -.029279 | [-.100005, +.025407] |
| GB tuned − LR tuned | Brier | +.004987 | [-.013027, +.020387] |

Positive AUC/F1 and negative Brier differences favor the candidate. All 18 intervals include or touch zero, so do not claim decisive superiority. Moreover, these intervals are conditional on already generated OOF probabilities and do not refit or propagate selection/training variation. They are not independent-test inferential confidence intervals. AUC combines different outer-fit predictions; pooled AUC differs from fold-average AUC. Brier is probability accuracy, not a direct calibration test.

## 6. Complexity

| Method | Median refit (ms) | Single-profile warm latency (ms) | Pickle bytes | KiB |
|---|---:|---:|---:|---:|
| LR fixed | 8.77 | 3.26 | 3,091 | 3.02 |
| GB fixed | 43.20 | 2.94 | 106,864 | 104.36 |
| LR tuned | 11.12 | 3.07 | 3,090 | 3.02 |
| GB tuned | 41.04 | 2.76 | 74,234 | 72.49 |

Tuned GB is about 24.02x larger than tuned LR; GB pickle size decreased by approximately 30.5% after tuning. Its reported median warm single-profile latency is slightly lower, so do not claim a latency advantage for LR based on serialization size. Timings are microbenchmarks specific to the execution environment; Core ML model size, memory, inference latency and conversion fidelity are not verified. Total completed inner fit time: LR 1.256 s, GB 8.178 s, combined 9.435 s; excludes evaluation, preprocessing outside fits, overhead and plotting.

## 7. Scientific interpretation and next steps

- Primary exploratory candidate: inner-Brier-tuned L1 Logistic Regression, based on the already declared optimization objective, stable family selection and compact representation.
- Challenger: inner-Brier-tuned Gradient Boosting, which achieved the highest AUC and AP on these reused outer folds.
- The historical Day 8 LR and GB remain fixed references. Neither model was independently prospectively validated.
- The 109 distinct profiles originate from only 51 reconstructed groups. They should not be described as 109 verified independent patients. Prior Days 5–8 feature and family exploration reused this dataset, so nested CV corrects additional tuning selection within Day 9 but not earlier exploratory bias, source bias or label-definition limitations.
- Day 10 proposed: probability calibration and threshold analysis. Fit calibrators/threshold selection only on training-side predictions, preserve exact outer assignments, compare uncalibrated and prespecified calibrated procedures, avoid selecting a threshold from outer outcomes and claiming unbiased expected clinical utility. Calibration and threshold evaluation are research-only and need independent validation.

## 8. GitHub instructions

After verifying local tests:

```bash
python -m pytest day9/tests -v
python -m pytest tests day8/tests day9/tests -v
git status
```

Save this document to docs/day9-scientific-validation.md, add only code and aggregate documentation, verify that reports/day9*/ and profile-level artifacts are ignored and untracked, and review the staged diff. Do not publish private profile-level assignments, probabilities, labels, or original data.

```bash
git add docs/day9-scientific-validation.md
git diff --cached --stat
git diff --cached
git commit -m "Document Day 9 nested validation and model selection audit"
git push -u origin day9-hyperparameter-optimization
```

If Day 9 code has not yet been committed, stage day9/ and docs/day9-methodology.md, plus reviewed .gitignore changes as appropriate. Repository changes and push were not executed by this audit.

## Source artifacts

Day 9 metadata.json; model_summary(1).csv; day8_parity.csv; outer_assignments.csv; inner_assignments.csv; inner_audit.csv; inner_trial_scores.csv; inner_fold_metrics.csv; selected_candidates.csv; outer_fold_metrics.csv; oof_predictions.csv; paired_bootstrap.csv; search_effort.csv. Historical Day 8 fold_assignments.csv and model_summary.csv were consulted for exact assignment and metric parity. All figures and interpretations refer to these actual non-synthetic uploaded results.

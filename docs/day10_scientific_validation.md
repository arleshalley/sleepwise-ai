# SLEEPWISE AI — Day 10 Scientific Validation Audit

**Date:** 28 December 2026  
**Experiment:** Probability calibration, decision threshold optimization and hypothetical decision utility  
**Status:** PASS — local tests and aggregate-report integrity; no demonstrated held-out improvement from the additional selection procedures. Row-level audit and clinical validation remain outstanding.

## Executive summary

The actual reported Day 10 benchmark reproduced the preceding tuned-model probabilities exactly in all ten family/outer-fold parity checks. All 155 reported split records were internally consistent and reported zero group/forbidden-set overlap. The user's Mac Python 3.14.0 / pytest 9.2.0 test log confirms 27/27 tests passed in 22.74 s.

Nested calibration selection increased held-out pooled Brier from 0.036597 to 0.038369 for Logistic Regression (+0.001772; +4.84%) and from 0.041584 to 0.056897 for Gradient Boosting (+0.015313; +36.83%). Adaptive thresholds reduced balanced accuracy relative to selected calibration with fixed 0.5 in both families. Every reported conditional paired bootstrap interval includes or touches zero. This is an informative negative exploratory result rather than implementation failure or proof that calibration cannot help.

**Research recommendation:** retain the uncalibrated, nested-tuned Logistic Regression at fixed 0.5 as the provisional reference procedure, with uncalibrated tuned Gradient Boosting as challenger. This is a descriptive decision informed by reused outer outcomes, not an independently evaluated selection, not a final frozen model, and not a clinically validated threshold.

## 1. Integrity and reproducibility

Historical Protocol F_near_inputs / reduced cohort: 374 original records, 109 distinct profiles, 36 positive, 73 negative, 51 reconstructed duplicate groups, 9 predictors. The historical outer manifest canonical SHA-256 was independently recalculated:

`1a201476d5f1adeada9b07dc6843e2192be1626d34dc22482a3e03bbb233324a`

Historical outer fold profile, group and class counts match all five Day 10 outer report rows. The split audit contains 155 unique audit IDs. Each reported nested partition's train + validation profile, group and positive counts reconcile with its parent. Summed validation counts reconcile to parent size, groups and positives at all sublevels. All train and validation partitions contain both classes; both reported overlap columns equal zero.

| Scope | Rows | Min train n | Min valid n | Min train positives | Min valid positives |
|---|---:|---:|---:|---:|---:|
| Outer | 5 | 87 | 21 | 28 | 7 |
| Middle | 15 | 58 | 29 | 18 | 9 |
| Calibration | 45 | 37 | 17 | 11 | 4 |
| Subtune | 90 | 17 | 17 | 4 | 4 |

All 155 split report rows use seed 42. Ten Day 9 parity rows (two families × five folds) report max absolute probability delta exactly 0 and close=true. Selected candidates agree with parity records and verified historical Day 9 candidates: LR lr_06, lr_04, lr_04, lr_04, lr_04; GB gb_13, gb_13, gb_09, gb_12, gb_15. Raw summary metrics agree with the audited Day 9 tuned results.

| Independent aggregate check | Result |
|---|---|
| Local automated tests (user log) | 27/27 in 22.74 s |
| Historical manifest digest, outer counts | Match |
| 155 split records and parent/child counts | Reconciled |
| Reported group overlap and forbidden overlap | 0 in every row |
| Reported Day 9 raw parity | 10/10 exact zero |
| Summary confusion matrix arithmetic | All 10 rows independently recomputed |
| Reliability bins | 8 × 5 = 40 bins; counts, prevalence, ECE, bin-mean decomposition reproduced |
| Decision curves | 136 rows; all reference curves verified; 40 model points at .2, .4, .5, .6, .8 independently reproduced |
| Threshold-only probability metrics | Identical between selected_05 and selected_adaptive |
| Bootstrap point deltas | All 12 reproduced from summary |
| Bootstrap requested/accepted | 1000/1000 in all 12 rows |

**Scope limitation:** the uploaded seven Day 10 reports are aggregate artifacts. Current exact profile membership, fold assignments, labels and OOF probabilities/decisions, raw feature CSV, selection trial details and metadata were not supplied. The audit cannot independently refit models, verify exact row-level overlap or original calibration-training membership, recalculate unbinned Brier/AUC/log loss/calibration slope from individual probabilities, confirm that selected settings win the inner candidate searches, or rerun bootstrap draws. The program's reported parity/overlap checks, historical outer manifest and cross-report arithmetic are consistent. Auditing row-level evidence would require private split_membership.csv, outer_assignments.csv, day9_inner_assignments.csv, oof_predictions.csv, calibration_trials.csv, threshold_trials.csv and metadata.json; do not publish those profile-level files.

## 2. Held-out pooled benchmark

All ten rows have n=109 and groups=51. Raw_05 = nested-tuned Day 9 model, fixed .5; sigmoid_05 and isotonic_05 = fixed calibration families at .5; selected_05 = calibration selected from inner Brier at .5; selected_adaptive = same selected probabilities with inner-selected classification threshold.

| Family / procedure | AUC | AP | Brier ↓ | Log loss ↓ | ECE ↓ | F1 | Balanced acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR raw | .983828 | .962669 | .036597 | .126458 | .044949 | .945946 | .965563 |
| LR sigmoid | .977740 | .960270 | .048794 | .178559 | .078488 | .945946 | .965563 |
| LR isotonic | .979833 | .956751 | .039910 | .140490 | .048652 | .933333 | .958714 |
| LR selected | .983828 | .962669 | .038369 | .135888 | .050160 | .945946 | .965563 |
| LR adaptive | .983828 | .962669 | .038369 | .135888 | .050160 | .921053 | .951865 |
| GB raw | .990487 | .979654 | .041584 | .158652 | .066534 | .916667 | .937785 |
| GB sigmoid | .978311 | .948173 | .052845 | .187627 | .050593 | .885714 | .910008 |
| GB isotonic | .974886 | .920787 | .063311 | .510865 | .035010 | .865672 | .889079 |
| GB selected | .969178 | .953600 | .056897 | .195386 | .021454 | .885714 | .910008 |
| GB adaptive | .969178 | .953600 | .056897 | .195386 | .021454 | .852941 | .882230 |

The primary objective was proper probability scoring, not minimizing ECE alone. Raw LR had lowest Brier and log loss of all procedures; raw GB had highest AUC and AP. Neither fixed calibration nor inner-selected calibration improved Brier in either family. LR selected calibration increased Brier 4.84% and log loss 7.46%. GB selected calibration increased Brier 36.83% and log loss 23.15%, notwithstanding a reduction in ECE by 0.04508 (approximately 67.8%). The objectives measure different properties; GB's improved coarse bin agreement did not translate into lower individual probability error. GB isotonic log loss was .510865 versus .158652 raw, showing much worse penalization of forecast errors. Exact extreme probability attribution cannot be confirmed without individual probabilities.

## 3. Calibration interpretation

| Family / procedure | Mean predicted p | Prevalence | Gap | Calibration-in-the-large intercept | Joint calibration slope |
|---|---:|---:|---:|---:|---:|
| LR raw | .331146 | .330275 | +.000871 | -.020947 | 1.106198 |
| LR selected | .336357 | .330275 | +.006082 | -.149554 | 1.026384 |
| GB raw | .335259 | .330275 | +.004984 | -.065634 | 1.688905 |
| GB selected | .321385 | .330275 | -.008890 | +.135059 | 1.162787 |

Ideal intercept 0 and slope 1 are descriptive. The slope approaches 1 after selection, especially GB, but Brier/log loss do not improve; intercept and slope are not sufficient evidence of full calibration. Raw LR mean p=33.11%, observed=33.03%, absolute gap=.087 percentage points. This agreement at aggregate level is not proof of individual probability reliability.

Raw LR bin evidence: n=68/3/1/6/31, positives=0/1/1/6/28. High-probability bin mean .944941, observed .903226 (31 profiles); very-low bin mean .017706, observed 0 (68 profiles). Very sparse middle bins preclude strong local calibration claims. GB isotonic has an empty .6-.8 bin; ECE depends on bin occupancy. Binned Brier = weighted reliability - resolution + uncertainty; the reported binning residual reconciles it to raw unbinned Brier, not an exact unbinned decomposition.

## 4. Selection stability

| Fold | LR calibrator | LR threshold | GB calibrator | GB threshold |
|---:|---|---:|---|---:|
| 1 | raw | .15 | raw | .50 |
| 2 | raw | .15 | isotonic | .50 |
| 3 | raw | .20 | raw | .65 |
| 4 | raw | .65 | raw | .50 |
| 5 | sigmoid | .50 | raw | .50 |

Identity selected 4/5 in each family (8/10 overall). LR threshold spans .15-.65, GB .50-.65. This suggests unstable LR thresholds in small development partitions; do not interpret a most frequent choice or mean threshold as a validated clinical cutoff. Thresholds were selected using the predeclared statistical balanced accuracy objective, not a clinical utility objective. Inner winner reports are plausible and match grid constraints, but full trial scores were not supplied for independent re-ranking.

## 5. Classification effects

| Family / procedure | TP | TN | FP | FN | Sensitivity | Specificity | Balanced acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR raw | 35 | 70 | 3 | 1 | 97.22% | 95.89% | 96.56% |
| LR sigmoid | 35 | 70 | 3 | 1 | 97.22% | 95.89% | 96.56% |
| LR isotonic | 35 | 69 | 4 | 1 | 97.22% | 94.52% | 95.87% |
| LR selected | 35 | 70 | 3 | 1 | 97.22% | 95.89% | 96.56% |
| LR adaptive | 35 | 68 | 5 | 1 | 97.22% | 93.15% | 95.19% |
| GB raw | 33 | 70 | 3 | 3 | 91.67% | 95.89% | 93.78% |
| GB sigmoid | 31 | 70 | 3 | 5 | 86.11% | 95.89% | 91.00% |
| GB isotonic | 29 | 71 | 2 | 7 | 80.56% | 97.26% | 88.91% |
| GB selected | 31 | 70 | 3 | 5 | 86.11% | 95.89% | 91.00% |
| GB adaptive | 29 | 70 | 3 | 7 | 80.56% | 95.89% | 88.22% |

LR adaptive compared with selected .5: same 35 TP, FP rises from 3 to 5 (+2 net), BA decreases 1.37 percentage points and F1 .024893. GB adaptive vs selected .5: FN rises 5 to 7 (+2 net), BA decreases 2.78 percentage points and F1 .032773. Comparison against GB raw: FN 3 to 7 (+4 net). Aggregate counts do not prove which individual cases changed; do not claim particular profiles were harmed/corrected. Calibration and threshold effects are separated; threshold-only AUC, Brier, ECE and log loss are unchanged by definition.

## 6. Paired conditional group-bootstrap results

All 1000 draws reported accepted; the 12 point differences were independently reproduced. No raw OOF/decisions supplied to reproduce percentile endpoints. Candidate minus reference: lower Brier is favorable; higher F1/BA favorable.

| Family comparison | Metric | Delta | Conditional 2.5%, 97.5% |
|---|---|---:|---|
| LR selected vs raw | Brier | +.001772 | [-.000959, +.007074] |
| LR selected vs raw | F1 | .000000 | [.000000, .000000] |
| LR selected vs raw | BA | .000000 | [.000000, .000000] |
| LR adaptive vs selected | Brier | .000000 | [.000000, .000000] |
| LR adaptive vs selected | F1 | -.024893 | [-.082951, .000000] |
| LR adaptive vs selected | BA | -.013699 | [-.037754, .000000] |
| GB selected vs raw | Brier | +.015313 | [-.000384, +.047745] |
| GB selected vs raw | F1 | -.030952 | [-.089748, .000000] |
| GB selected vs raw | BA | -.027778 | [-.074074, .000000] |
| GB adaptive vs selected | Brier | .000000 | [.000000, .000000] |
| GB adaptive vs selected | F1 | -.032773 | [-.111825, .000000] |
| GB adaptive vs selected | BA | -.027778 | [-.090909, .000000] |

Every interval includes or touches zero; no decisive improvement or deterioration can be established. Furthermore, these are descriptive conditional percentile ranges of fixed OOF predictions/decisions, not training-and-selection uncertainty or externally validated confidence intervals. No clinical superiority, no significance test, and no proof of equivalence from zero-containing intervals. Brier differences of exactly zero in threshold-only contrasts are mathematical consequences of unchanged probabilities.

## 7. Hypothetical decision curve analysis

At fixed hypothetical risk t: NB = TP/n - FP/n × t/(1-t); act-on-all = prevalence - (1-prevalence) × t/(1-t), act-on-none = 0. DCA applies a common fixed risk cutoff at each plotted t, not adaptive fold thresholds.

| Fixed risk t | LR raw | LR selected | GB raw | GB selected | Act all | Act none |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.318807 | 0.318807 | 0.314220 | 0.286697 | 0.162844 | 0.000000 |
| 0.30 | 0.309305 | 0.309305 | 0.310616 | 0.283093 | 0.043250 | 0.000000 |
| 0.50 | 0.293578 | 0.293578 | 0.275229 | 0.256881 | -0.339450 | 0.000000 |
| 0.70 | 0.229358 | 0.229358 | 0.195719 | 0.195719 | -1.232416 | 0.000000 |

On the 17-point grid .10 to .90, each raw family exceeds both reference strategies at all 17 grid points. LR raw exceeds LR selected at 4 points and ties at 13, GB raw exceeds GB selected at 9 points and ties at 8, neither loses against its respective inner-selected procedure. This is within the predeclared illustrative utility function in this cohort only. Fixed sigmoid/isotonic sometimes exceed raw at particular thresholds; the evidence does not justify choosing a new threshold or calibration from the outer curve. No specific clinical action, benefit-harm ratio, representative prevalence, intervention effectiveness or externally validated probability estimates exist; **no claim of clinical benefit or deployment readiness**.

## 8. Decision and scientific limitations

- Keep the primary uncalibrated tuned Logistic Regression using fixed .5 as the provisional research reference based on lower held-out Brier/log loss and favorable fixed-threshold classification, with raw tuned Gradient Boosting as challenger (higher AUC/AP).
- Calibration and threshold changes did not improve the prespecified held-out probability and classification objectives in this cohort. Preserve the negative result and avoid widening or changing search grids retrospectively in an attempt to improve outer results.
- Classification is of contemporaneous reported low sleep quality, not future disease prediction; 109 profiles in 51 reconstructed groups are not independently validated patients. Feature/model/calibration research reused the same cohort across days. Nested design mitigates additional within-experiment selection but not all prior researcher selection or source limitations.
- The provisional raw/.5 decision is now informed by outer results, so any future confirmation requires an independent cohort, with the finalized development procedure prespecified. No clinical use until appropriate external/temporal validation and an action-specific threshold justified by clinical benefits and harms.
- Suggested next step: Day 11 — model interpretation and error analysis with robust grouped OOF evaluation, coefficient stability and permutation feature importance on held-out data. Treat findings as descriptive, not causal; preserve verified assignments and avoid additional tuning from outer results.

## 9. Documentation and GitHub

Save this report as docs/day10_scientific_validation.md. If source and methodology have not yet been committed, stage those and .gitignore as appropriate. Keep dataset, profile-level reports and predictions in local ignored reports/day10*/ and review staged content before pushing.

```bash
git status
git add docs/day10_scientific_validation.md
git diff --cached --stat
git diff --cached
git commit -m "Document Day 10 calibration and threshold scientific validation"
git push -u origin day10-probability-calibration
```

No repository actions were performed by this audit. Local Day 10 tests confirmed; all previous regression tests and GitHub commit/push not confirmed in the present submission.

## Sources
User-provided local pytest output; Day 10 summary.csv, day9_parity.csv, split_audit.csv, selected_procedures.csv, reliability.csv, decision_curve.csv and paired_bootstrap(1).csv; previously verified Day 9 actual results and Day 8 fold_assignments.csv.

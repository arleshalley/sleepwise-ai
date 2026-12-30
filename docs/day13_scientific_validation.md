# Sleepwise AI | Day 13 scientific validation audit

**Decision.** Retain tuned L1 logistic regression (LR) as the primary research reference and gradient boosting (GB) as the challenger. Keep the raw probability threshold at 0.5. The historical reports are internally consistent. No policy has demonstrated safe autonomous use.

## Evidence and scope

The historical run completed all five folds and reported a successful verification. The earlier local test log recorded 24 passes with 12 pandas deprecation warnings. A warning-free rerun was not supplied.

This review used metadata.json, fold_audit.csv, selective_summary.csv, uncertainty_summary.csv, conformal_folds.csv, stress_summary.csv, stress_repeats.csv and five figures. It checked the reported fold counts and prediction differences, recalculated policy rates, pooled conformal counts and rebuilt all 36 stress summaries from 268 unique model, scenario and repeat combinations. The private predictions and training data stayed local. The review therefore cannot independently reconstruct individual assignments, model fits or every point on the risk curves.

## Historical continuity

- The run used F_near_inputs with the reduced features, 109 profiles, 36 positive labels and 73 negative labels in 51 inferred groups. A positive label denotes low reported sleep quality. These groups do not establish patient identity.
- The reported dataset, outer manifest and Day 9 inner manifest digests match the project references. Outer folds held 22, 22, 22, 22 and 21 profiles across 8, 8, 12, 11 and 12 groups.
- All ten model and fold combinations reported zero group overlap and zero maximum probability differences against Days 9 through 12. Baseline Brier losses were 0.036597 for LR and 0.041584 for GB.
- The bootstrap completed 50 valid group refits per model per fold, totaling 500. No one-class or convergence skips occurred. These refits measure stability with fixed candidate settings. They do not supply 500 independent evaluations.
- Entropy cutoffs used training-side out-of-fold scores. The 80% target applies to those scores, with ties retained. Observed inner coverage ranged from 80.46% to 80.68% for LR and 80.68% to 89.66% for GB. Held-out coverage can differ.

## Clean profiles and the cost of deferral

Coverage is the fraction receiving a decision. Selective risk equals (FP + FN) divided by accepted profiles. Positive coverage counts every accepted positive-label profile, including false negatives. The last column counts true positives divided by all 36 positives. Deferred profiles have no issued classification.

| Model and policy | Issued | Coverage | FP / FN | Risk | Positives deferred | Positives detected |
|---|---:|---:|---:|---:|---:|---:|
| LR baseline | 109 | 100% | 3 / 1 | 3.67% | 0 | 35/36 |
| LR entropy | 84 | 77.06% | 0 / 0 | 0% | 15 | 21/36 |
| LR agreement | 105 | 96.33% | 2 / 1 | 2.86% | 2 | 33/36 |
| LR bootstrap stability | 78 | 71.56% | 1 / 0 | 1.28% | 21 | 15/36 |
| LR combined | 71 | 65.14% | 0 / 0 | 0% | 23 | 13/36 |
| GB baseline | 109 | 100% | 3 / 3 | 5.50% | 0 | 33/36 |
| GB entropy | 91 | 83.49% | 1 / 0 | 1.10% | 10 | 26/36 |
| GB agreement | 105 | 96.33% | 2 / 1 | 2.86% | 2 | 33/36 |
| GB bootstrap stability | 70 | 64.22% | 0 / 0 | 0% | 29 | 7/36 |
| GB combined | 70 | 64.22% | 0 / 0 | 0% | 29 | 7/36 |

**Entropy.** LR deferred all four baseline errors along with 21 correct decisions. Of 25 deferred profiles, 15 were positive. Acceptance was 58.33% among positives and 86.30% among negatives. Giving each original group equal total weight reduced LR coverage from 77.06% to 64.71%. GB deferred five of six baseline errors along with 13 correct decisions. Its positive and negative coverage were 72.22% and 89.04%, with group-weighted coverage of 79.55%.

**Agreement.** Both models made the same three errors among the 105 agreements. The four disagreements contained one LR error and three GB errors. Agreement retained the highest coverage among the selective policies while leaving a shared false negative.

**Stability.** The central bootstrap ranges crossed the decision boundary for 31 LR and 39 GB profiles. Mean bootstrap probability standard deviations were 0.0937 and 0.1074 respectively. The combined rule deferred eight additional positives compared with LR entropy without reducing observed errors further. GB stability alone already produced the combined result. Its zero observed errors came with only seven of 36 positives detected.

The risk curves rank profiles using pooled scores. Fold-specific entropy rules can select different profiles at similar coverage. The curves are descriptive. Choosing a new cutoff from them would reuse outer outcomes for tuning.

## Stress analysis

The replay evaluated completeness followed by entropy. The table reports coverage and error among issued decisions. Stochastic rows average 30 repeats. Repeats with no decisions contribute to coverage and have undefined risk.

| Scenario | LR coverage | LR risk | GB coverage | GB risk |
|---|---:|---:|---:|---:|
| Clean | 77.06% | 0% | 83.49% | 1.10% |
| Stress Level reduced by 1 | 79.82% | 1.15% | 83.49% | 6.59% |
| Noise 1× | 75.93% | 1.71% | 77.92% | 3.77% |
| Noise 2× | 74.37% | 8.19% | 69.02% | 6.97% |
| 10% missing completely at random per field | 30.09% | 0% | 32.57% | 0.86% |
| 30% missing completely at random per field | 3.30% | 0% | 3.61% | 0% |
| Sleep Duration or Stress Level entirely missing | 0% | Undefined | 0% | Undefined |

**Coverage can conceal errors.** With Stress Level reduced by one point, GB still issued 91 decisions. It moved from one false positive and zero false negatives to zero false positives and six false negatives. It detected 19 of 36 positives, down from 26. Equal counts do not establish that the same profiles received decisions. Under doubled noise LR averaged 3.20 false negatives and GB averaged 3.53 per repeat.

**Missing inputs interrupt service.** With nine independently masked fields, the expected complete fraction before entropy is 0.9⁹ = 38.74% or 0.7⁹ = 4.04%. At 30% missingness each model issued at least one decision in only 27 of 30 repeats. Zero observed errors on this small remainder say little about the full cohort. Whole-field outages halted scoring as designed. A workflow would need to obtain missing inputs or arrange review.

## Separate conformal feasibility experiment

Fixed LR and GB candidates (lr_04 and gb_09) used a separate proper training split. Each fold reserved 12 calibration groups. At nominal 90% group coverage, the rank was ceil(13 × 0.90) = 12, the largest calibration group score. A covered group requires the true label to belong to the prediction set for every member.

| Fixed model | Profiles covered | Groups covered | Singleton | Both labels | Empty |
|---|---:|---:|---:|---:|---:|
| LR | 104/109 (95.41%) | 47/51 (92.16%) | 97 | 10 | 2 |
| GB | 108/109 (99.08%) | 50/51 (98.04%) | 76 | 32 | 1 |

GB returned both labels for every one of the 21 profiles in fold 5. This gave complete label coverage in that fold without resolving a single classification. LR had more singleton sets, three of which excluded the true label. Both models produced empty sets in fold 4. Empty and two-label sets require separate handling.

Both pooled group proportions exceeded 90% on this cohort. Small calibration samples, inferred groups, stratified folds and repeated use of the same data limit any claim about future coverage.

## Research implications

Freeze the reported policies. Assess any proposed workflow on independent data with a defined review process for deferred profiles. Record the number reviewed, time to resolution, unresolved positives and final errors across all profiles. Track input quality and outcome-linked errors alongside coverage. This study cannot estimate how often review would recover deferred positives.

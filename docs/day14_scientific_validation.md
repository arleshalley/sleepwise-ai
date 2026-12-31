# Sleepwise AI | Day 14 scientific validation audit

**Implementation reviewed** — commit `4a84878` on `day14-subgroup-fairness`.

**Decision** — Keep tuned L1 logistic regression (LR) as the research reference and tuned gradient boosting (GB) as the challenger. Preserve the raw probability threshold of 0.5 and all five historical decision policies. The reports pass internal consistency checks. The observed differences in deferral warrant independent evaluation before any operational use.

## Evidence and reproducibility

The Mac test log records 26 passes in 62.12 seconds. The historical Day 13 and Day 14 checks passed. The supplied Git log confirms a successful branch push and a clean working tree.

The audit used the metadata, overall totals, subgroup counts, estimates and six figures. The uploaded metadata filename carried a download suffix. Using the original metadata.json name in a separate review directory allowed the Day 14 verifier to run without changing the source files.

- All three CSV checksums matched. The historical dataset, outer manifest and inner assignment fingerprints matched the stored references.
- The F_near_inputs reduced-feature analysis retained 109 profiles, including 36 with low reported sleep quality, in 51 inferred groups. Only 17 groups contained positive labels.
- All ten model-policy totals reproduced Day 13. Each of the five subgroup partitions reconciled to its model-policy totals. The 230 count rows include the ten overall rows.
- Across 6,215 estimate rows, the audit reconciled denominators, count-based rates, subgroup differences and paired model differences. Brier comparisons used the reported mean losses weighted by accepted counts. All six figures were regenerated from the aggregate tables and checked against the supplied plots.
- The aggregate files cannot independently establish individual fold membership, recover raw probability losses or reproduce the bootstrap draws. Those checks depend on the local prediction and group records. The metadata records 2,000 draws and seed 14014.

## How to read the results

Coverage is the share of all profiles receiving a decision. Detection is the share of all positive profiles receiving a positive decision. Accepted sensitivity excludes deferred positives. With no accepted false negatives, detection equals positive coverage. A deferred profile still needs a resolution process.

| Model | Baseline detected | Entropy decisions | Entropy detected | Deferred positives | Accepted errors |
|---|---:|---:|---:|---:|---:|
| LR | 35/36 | 84/109 | 21/36 | 15 | 0 |
| GB | 33/36 | 91/109 | 26/36 | 10 | 1 |

The paired GB minus LR difference in detection under entropy screening was +13.89 percentage points. The 95% grouped bootstrap interval ranged from −5.77 to +35.14 points. The higher observed GB detection does not establish a general advantage.

## Coverage and detection by recorded BMI category

The table compares the recorded Overweight category with all remaining BMI categories pooled. Differences are signed percentage points. Intervals are the reported pointwise 95% grouped bootstrap percentiles.

| Model and measure | Overweight | Remaining profiles | Difference | Interval |
|---|---:|---:|---:|---:|
| LR coverage | 22/42 | 62/67 | −40.16 | −80.19 to −10.48 |
| GB coverage | 26/42 | 65/67 | −35.11 | −64.52 to −12.76 |
| LR detection | 9/22 | 12/14 | −44.81 | −96.00 to +8.08 |
| GB detection | 14/22 | 12/14 | −22.08 | −74.61 to +14.29 |

Both coverage intervals fell below zero. Both detection intervals included zero. The difference in access to a decision is the more consistent finding in this sample. The audit cannot isolate the effect of BMI from other correlated features, label prevalence or group composition.

## Gender, age and occupation

- Under entropy screening the female minus male detection gap was +33.12 points for LR (−51.07 to +77.29) and −1.30 points for GB (−73.56 to +32.66). The ranges allow large differences in either direction.
- At full coverage all baseline errors for each model occurred in the 40-and-over band. Only four inferred groups contributed positive labels in that age band. The audit therefore withheld the age-specific positive detection interval.
- One gender-by-age intersection had complete deferral of its positive profiles under LR entropy screening. For this intersection accepted sensitivity is undefined. The small number of contributing groups makes this a priority for replication.
- Occupation coverage varied across the recorded labels. Several categories have too little independent support for comparisons. The plots include very small cells. Keep the detailed figures and counts private.

## Uncertainty and limitations

Of the 6,215 rows, 1,992 reported an interval, 2,407 had sparse support, 1,091 had effectively constant bootstrap values and 725 were undefined. These counts include repeated, complementary and dependent comparisons. The number of intervals excluding zero cannot be interpreted as a count of independent findings.

The bootstrap reflects variation in the observed groups with fitted predictions held fixed. It omits retraining and model-selection uncertainty. Inferred groups may differ from actual patient identities. The same historical cohort has been examined repeatedly. No multiplicity adjustment was applied. The analysis cannot establish demographic parity, causal discrimination, clinical benefit or generalization to a new population.

## Follow-up study

Before collecting independent data, specify a primary coverage contrast, a positive detection contrast and a review pathway for deferred profiles. Recruit enough independent groups with positive labels across age and gender intersections. Track review completion, time to resolution, unresolved positives and final errors. Evaluate the full workflow using frozen decisions. Reserve any subsequent threshold or mitigation changes for separate development data.

This repository summary omits rare intersection and occupation counts. Keep the original reports and profile-level predictions outside version control.

# Sleepwise AI · Day 12
## Model robustness, sensitivity analysis and distribution shift stress testing

### 1. Research question

How much do the two historical predictors change when recorded measurements become less reliable, fields disappear or the composition of the evaluation cohort changes? Day 11 identified sleep duration and stress as the leading pair across all five folds. The analysis is exploratory because that same historical cohort informed these questions. Freeze the scenario settings before inspecting Day 12 outcomes. Keep all scenarios in the report, including improvements. A fresh population is needed to assess transportability.

### 2. Lineage and leakage checks

Start from Day 11 commit 92a4ac1. Preserve the F_near_inputs reduced profile definition, all nine source variables, labels, connected similarity groups and original Day 8 outer and Day 9 inner assignments. The historical cohort has 374 source records, 109 deduplicated profiles, 36 positives and 51 inferred groups. The five held-out counts are 22, 22, 22, 22 and 21. Inferred groups are a dependence safeguard. They do not establish patient identity.

Day 11 verified_inputs reuses the original data and manifest checks. Day 12 compares Day 11 metadata, outer and inner membership, candidates and raw predictions with that lineage. Each training partition receives its own preprocessing and one fit per frozen candidate. For folds 1–5 the primary L1 LR IDs are lr_06, lr_04, lr_04, lr_04, lr_04. GB uses gb_13, gb_13, gb_09, gb_12, gb_15. No new grid search, calibration, threshold selection, feature removal, group reassignment or training on stressed records occurs. The binary rule is p ≥ 0.5 throughout. Each fold must match all three historical prediction files to 1e-6 absolute probability tolerance with exactly the same decisions before stress. Any failure stops the run. Synthetic mode is reserved for generated fixtures.

All perturbations use held-out inputs only. The original fold, group and outcome stay attached to every profile. The training median, category mode and novelty reference come exclusively from the current outer training sample. Both families receive exactly the same perturbed rows. A perturbed row can become identical to a training input. The train_match_rate records this occurrence without silently deleting a record or changing its group. It measures exact collisions only. New near matches are possible. Baseline group and exact exposure must be zero.

### 3. Fixed experimental design

The following magnitudes are engineering assumptions selected for this exercise. They have no validated instrument-error interpretation. A bias is a common signed offset, while noise is a random reading error. Imagine a sleep diary that rounds every duration upward versus entries that sometimes round up and sometimes down.

| Input | One standard deviation of 1× noise | Separate systematic offsets |
|---|---:|---:|
| Sleep Duration | 0.25 hour | ±0.25 hour |
| Stress Level | 1 scale point | ±1 point |
| Physical Activity Level | 5 source units | ±5 units |
| Systolic_BP | 5 source units | ±5 units |
| Heart Rate | 3 source units | ±3 units |

There are 18 scenarios per model. One clean baseline, ten single-variable signed biases, two complete field outages, one unseen occupation scenario, two random noise levels and two random missing-cell levels. Four stochastic scenarios use 30 repeats each. Fourteen deterministic scenarios use one pass each. Total per family is 134 passes through the held-out cohort. Case mix and the finite grid are separate analyses.

- **Random error.** For each selected variable j, use x′ = clip(x + k σⱼ ε), ε drawn independently from a standard normal, k in {1,2}. The same underlying draws pair severities. Seed sequence [12042, outer fold, zero-based repetition]. Sleep is bounded to [0,24], stress to [1,10] and the other perturbed measurements to nonnegative values. Continuous fractional stress and activity readings are sensitivity probes. Clipping can introduce asymmetry. No random jitter is applied to age or category fields.
- **Missing values.** Independently mask each of the nine cells with probabilities 0.10 or 0.30 using shared uniforms. Separately remove all sleep-duration values or all stress values. Fill only the masked entries with outer-training numerical medians or the first training mode for a category. This simulates a fallback wrapper around the fixed pipeline. It does not establish how a real missingness mechanism would behave. A replacement may equal the original. Compare masked_fraction with changed_rate, the proportion of rows with a changed value.
- **Unseen occupation.** Substitute a reserved category absent from training. The existing unknown-category handling applies. Track the resulting probabilities and the separate novelty flag. This tests encoder behavior under a single artificial unknown level.
- **Held labels.** The target remains the historical low-quality label. A change to a recorded hour represents an input error. A genuine change in sleep behavior could change the outcome, which these experiments cannot estimate.

### 4. Probability and decision stability

For profile i let p be its clean probability, q its stressed probability, y its fixed binary label and h(p)=1[p≥0.5]. Measure

    dᵢ = (qᵢ − yᵢ)² − (pᵢ − yᵢ)²
    ΔBrier = Σᵢ dᵢ / N
    Equal-group ΔBrier = Σg mean(dᵢ within group g) / G
    Mean absolute change = Σᵢ |qᵢ − pᵢ| / N
    Flip rate = Σᵢ 1[h(qᵢ) ≠ h(pᵢ)] / N

A positive ΔBrier indicates higher loss. A flip can create an error or correct one. Both rates use all profiles as denominator, so their sum equals the flip rate. A change from 0.49 to 0.51 flips the research label with only 0.02 absolute movement. A change from 0.10 to 0.40 moves by 0.30 without flipping. Inspect both measures. For example, when y=1, a move from 0.80 to 0.60 raises squared error by 0.12. The reported AUC, sensitivity and specificity are pooled across held-out folds within a repetition. Summaries average metrics over repetitions. They do not score the average probability. Repeat SD is undefined on a single pass.

### 5. Novelty screen

For two profiles use the sum of six absolute numerical differences divided by their respective training population SDs, plus three categorical mismatch indicators, all divided by nine. Replace zero SD with one source unit. For each training row compute the minimum distance to any training row in another inferred group. Use the 95th percentile of these training distances as the fold cutoff. Score each validation row against all training rows. Flag it when distance exceeds the cutoff or a category is unseen.

This heuristic can flag clean inputs. It does not estimate the probability that a record belongs to a new population. It has no guaranteed false-positive rate. Flagged rows remain in every score. The two models share the screen. Median filling can hide novelty, so evaluate missingness separately. Report the clean flag rate alongside stressed rates.

### 6. Finite worst-case sensitivity

For each held-out profile evaluate every pair in {−0.5, 0, +0.5} hours × {−1, 0, +1} stress points with the same clipping. The center must reproduce the original score. Record the minimum L, maximum H and largest absolute change max(H−p,p−L). A profile can flip iff L < 0.5 ≤ H. This is the worst observed change among nine specified combinations. It gives neither a certified bound over continuous inputs nor an estimate of how frequently such changes occur. No outcome is used to pick a direction.

### 7. Simulated population composition

Reweight clean predictions under three schemes. Use unit weights, double weights for age ≥40, or double weights for age <40. The cutoff is an illustrative convention retained from the Day 11 audit. Compute weighted Brier = Σwᵢ(pᵢ−yᵢ)² / Σwᵢ and weighted discrimination, sensitivity, specificity and prevalence. Report effective profile size (Σwᵢ)²/Σwᵢ². This quantity describes weight concentration and ignores within-group dependence. No individual prediction changes. Think of two clinics seeing different proportions of older adults. These weights cannot simulate new physiology, label drift or a population outside this dataset.

### 8. Paired uncertainty

Average each profile's loss differences over repeats before resampling. Draw G whole groups with replacement 1,000 times using seed 12043, retaining all member profiles and repeated group multiplicity. Report 2.5th and 97.5th percentile endpoints for each model's ΔBrier and the paired GB minus LR degradation under both weightings. A positive paired value means GB loss increased more, or decreased less. It is a difference of changes, distinct from a difference in stressed scores. For the clean scenario all changes are zero by construction.

The intervals condition on the observed profiles, fixed fitted predictions and simulated repeats. They omit model refitting uncertainty. Repeat SD describes simulation variability separately. Intervals are pointwise, without multiplicity adjustment. No model winner, deployment threshold or revised feature set is selected from these results.

### 9. Reading the reports

1. Check parity.csv and metadata.json. Match the ten candidates and the three lineage digests. Check the baseline against Day 11.
2. Review scenario_summary.csv alongside repeat_metrics.csv. Compare ΔBrier, group ΔBrier, flips, error creation, corrections and actual input change. Blank repeat SD on deterministic rows is expected.
3. Read paired_bootstrap.csv using the difference-of-changes definition. Keep both weighting conventions visible.
4. Inspect grid_summary.csv and case_mix.csv separately. The former measures possible decision instability, the latter describes composition effects.
5. Keep private_predictions.csv and private_grid.csv local. They include profile and group identities. Review only deidentified aggregates before sharing.
6. Preserve failures and unexpected improvements. Document plausible mechanisms as hypotheses for independent follow-up. No result establishes clinical utility, patient safety or diagnostic accuracy in a new population.

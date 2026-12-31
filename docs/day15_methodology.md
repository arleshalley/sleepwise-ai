# Day 15 | Final development fit and portable research models

## Decision and evidence boundary

Freeze two uncalibrated models. L1 logistic regression remains primary and gradient boosting remains the challenger. Both report the score for Low_Sleep_Quality = 1 and a research decision at p ≥ 0.5. There is no automatic switch, voting, calibration or entropy cutoff. Day 13 cutoffs belonged to specific models trained on specific outer training sets. Carrying them over to a full-data fit would change the evaluated procedure.

The project defines the positive label from reported sleep quality of 6 or less. It does not establish a sleep disorder. Day 15 produces a local engineering artifact. Neither its search scores nor its serialization checks estimate future clinical performance.

## Two distinct uses of the cohort

1. Historical evaluation stays frozen. The Day 9 loader validates the original Day 8 prepared dataset and five recorded outer folds, recomputes strict near-input grouping and checks exact exposure. The historical path also verifies the Day 14 report files and requires matching pre-recorded dataset and outer fingerprints. Day 14 metadata includes the Day 9 inner fingerprint. No outer score, selected fold winner or subgroup outcome is used to rank candidates. Day 15 relies on the previously verified report chain for intermediate days.
2. Final development uses all 109 retained profiles, 36 positive labels and 51 inferred groups. A separate three-fold stratified group partition with seed 15015 is created solely for development. It is saved privately as selection_folds.csv. It never overwrites a historical manifest. Every profile must appear once in validation, no group may straddle training and validation, both classes must occur on each side, and selected-input exposure must be zero. Infeasibility stops the run. Synthetic mode uses a generated Day 8 fixture and bypasses historical identity checks.

All historical profiles now participate in model development, including profiles previously held out in individual outer folds. There is no remaining independent test set. Prior research informed the choice of model families. Another run on the same cohort cannot establish generalization.

## Ranking and refitting

The Day 9 grid contributes three L1 alternatives with C-equivalent values 0.1, 1 and 10. It also contributes 16 boosting candidates including the original fixed baseline. For each of the 19 candidates, train three times with fresh preprocessing restricted to the training portion. The original Day 9 model builder controls parameter mapping, solver and seed. Any convergence failure stops publication.

For profile i let pᵢ be its probability from the development fold that excluded its group. The pooled Brier objective is

    B = (1/n) Σᵢ (pᵢ − yᵢ)²

A positive profile scored 0.8 contributes 0.04. The same profile scored 0.2 contributes 0.64. All retained profiles have equal weight. Grouping constrains splitting, so larger groups still contribute more to this objective.

Choose the lowest B within each family. Exact ties favor higher pooled ROC-AUC, then a fixed baseline, then the earliest candidate ID in lexical order. Fit each winner once on the entire development dataset. This yields 57 selection fits plus two final fits. The selected score is affected by selection optimism. The chart uses separate horizontal scales to compare settings within each family.

## Portable representation

The JSON format stores the feature order, numeric limits, categorical vocabularies, preprocessing and both fitted functions. It requires no executable Python object deserialization. The supplied runtime uses the Python standard library.

For logistic regression, standardize numeric inputs using zⱼ = (xⱼ − μⱼ)/sⱼ, then append one-hot indicators. Calculate

    p = sigmoid(b + Σⱼ βⱼ zⱼ)
    sigmoid(u) = 1 / (1 + exp(−u))

The L1 penalty encourages zero coefficients. For boosting, concatenate unscaled numeric values with the same indicators. With fitted class prior π, learning rate η and regression tree leaves Tₘ, calculate

    p = sigmoid(log(π / (1 − π)) + η Σₘ Tₘ(x))

Tree comparisons use float32 inputs and stored double-precision thresholds. A split sends values equal to its threshold left. The export assumes the binary Day 9 estimators. Changes to preprocessing or model definitions require fresh parity tests.

## Input contract

Provide exactly one JSON object with all nine keys. Field order is flexible. Category spelling, capitalization and whitespace must match the vocabulary in model.json. Numbers must be finite JSON numbers. Nulls, booleans, duplicate keys, unknown fields, targets, extra identifiers, new categories and values outside the observed numeric ranges stop scoring. The strict inference check differs from the evaluation encoder's unseen-category handling. Historical coverage does not describe this additional restriction.

| Field | Representation |
|---|---|
| Gender | Recorded category |
| Age | Years |
| Occupation | Recorded category |
| Sleep Duration | Hours |
| Physical Activity Level | Daily activity in the original dataset units |
| Stress Level | Original numeric stress scale |
| BMI Category | Recorded category |
| Systolic_BP | mmHg |
| Heart Rate | Beats per minute |

Use original measurement conventions. Training extrema are engineering limits. They do not define physiological normality. The runtime does not check cross-feature plausibility, measurement validity, integer semantics or distribution shift. An invalid input yields an error and no prediction. Never replace a missing field with zero to force a score.

## Verification and reproducibility

The freeze command writes into a temporary directory, reloads model.json and compares both models against the fitted pipelines on every development profile plus an artificial midpoint probe, all observed category substitutions and numeric endpoints. Publication requires maximum absolute probability difference ≤ 1e−10 and identical decisions. It also checks a saved test vector, group membership and candidate ranking. An existing version path is refused.

The standalone verifier checks saved digests, structure, winner selection and the probe. It reads the stored full parity result. Reproduce the original training comparison by freezing a new version. Git HEAD identifies the parent revision when uncommitted code exists. Day 15 module hashes record the actual local implementation. Retain the Git revision, exact environment and reports locally. Differences in library versions or platforms can change fitted coefficients and tree structure. Byte identity is tested in the same environment only.

SHA-256 detects changes relative to a trusted digest. A sidecar beside a model is only a local consistency check. Store the printed model digest separately and pass it with --sha256 when transferring the model. A replacement manifest and matching files can defeat local consistency checks. Only use bundles from controlled sources. The model digest covers model.json only. No digital signature or external registry is supplied.

## Interpretation and model card

A laboratory analogy helps distinguish parity from performance. Running the same controls before and after transferring an assay checks that the transfer preserved the outputs. Estimating sensitivity in a new population requires separate specimens with known reference outcomes. Day 15 performs the transfer check.

The local model card records the selected IDs and limitations. Day 12 identified sensitivity to missing inputs. Days 13 and 14 showed how deferral can reduce detection for some groups. Independent assessment should measure rejected inputs, unresolved positive cases, error rates, calibration and subgroup coverage. Keep the research threshold and model version fixed during that assessment. Do not use this artifact for diagnosis, treatment or autonomous triage.

## Windows portability

Run python -m day15.preflight before fitting. The historical path requires the original LF serialization of the prepared dataset to match the recorded Mac digest and the pinned project identity. Only then can the older loader compare a CRLF serialization in memory. Any other native serialization fails. No old source file or input report is rewritten. The Day 14 CSV checksums remain strict byte comparisons. Use the original report files without resaving them in Excel. JSON export explicitly writes LF line endings. Different library versions may still yield different model parameters.

# Sleepwise AI | Day 15 scientific validation audit

**Decision.** Retain v1 as a reproducible research artifact for software integration. Keep lr_04 as primary and gb_11 as challenger. Both use uncalibrated scores and a research threshold of 0.5. No entropy gate, model switch or clinical decision rule was validated for this artifact.

## Provenance

The Windows run used commit `34a15a3b8849071e9031558deed0e12d1458d97a` on `day15-model-freezing`. The terminal log shows a successful push and a clean working tree. The manifest records Python 3.14.11, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.10.0.

The review used the Windows transcript, manifest.json, trials.json, model_card.md and selection.webp, together with the archived outer assignments and distributed Windows source. The trial file and model card match their recorded SHA-256 digests. All seven recorded Day 15 module hashes match the distributed source. The chart shows the expected rankings and highlights. The uploaded WebP cannot verify the original PNG checksum.

## Cohort and partitions

The dataset and historical assignment fingerprints match the recorded F_near_inputs reduced-feature references. The manifest records 109 profiles, 36 positive labels and 51 inferred groups. The Windows serialization adaptation was active. The original historical dataset digest remained unchanged. The five historical folds remain the earlier evaluation design.

The reviewer reconstructed the separate development folds from the archived profile IDs, labels and group IDs using seed 15015. The reconstructed assignment CSV, serialized with Windows line endings, matched the SHA-256 recorded for selection_folds.csv.

| Development fold | Training | Validation | Validation positives | Validation groups | Shared groups |
|---|---:|---:|---:|---:|---:|
| 1 | 72 | 37 | 12 | 19 | 0 |
| 2 | 73 | 36 | 12 | 16 | 0 |
| 3 | 73 | 36 | 12 | 16 | 0 |

Each profile contributed once to candidate scoring. The raw feature matrix was unavailable for independent rechecking of exact-input exposure. The supplied training implementation checks exposure before fitting.

## Selection audit

All 19 candidate IDs and parameter grids matched the implementation. All trial statuses were completed. Ranking the reported pooled Brier losses within family gave the following results. Lower Brier loss wins. ROC-AUC breaks an exact tie.

| Family | Candidate | Development Brier | Development ROC-AUC |
|---|---|---:|---:|
| L1 logistic regression | lr_04 | 0.030902 | 0.990677 |
| L1 runner-up | lr_06 | 0.041099 | 0.992770 |
| Gradient boosting | gb_11 | 0.035669 | 0.986301 |
| Boosting runner-up | gb_07 | 0.038382 | 0.987062 |

The LR winner used SAGA, alpha 1.0, L1 ratio 1.0 and a maximum of 10,000 iterations. The challenger used 80 estimators, learning rate 0.03, maximum depth 2 and minimum leaf size 3. Both used seed 42. The higher ROC-AUC of lr_06 does not override its higher probability loss. The chart panels have separate scales, so use the numbers for comparisons across families.

The procedure specifies 57 fold fits and two full-development refits. The same development scores informed hyperparameter selection. These scores cannot estimate performance on independent data. The review confirmed the ranking from stored scores without recomputing losses from individual predictions.

## Export and repeatability

The manifest reports comparisons on 138 inputs per model. These include the 109 development profiles and 29 artificial checks. The maximum absolute score differences were 1.11 × 10⁻¹⁶ for LR and 5.55 × 10⁻¹⁷ for GB, both below 10⁻¹⁰. There were zero decision mismatches.

The ordinary and isolated Python commands returned identical artificial probe scores of 0.01384538048390509 and 0.037392682717573344 respectively for LR and GB. Both decisions were zero. The probe is a software test, with no patient interpretation.

Both local bundle checks passed. The Windows binary comparison reported no differences between v1 and v1_repeat model.json. The recorded model digest agrees across the manifest, model card, repeated freeze, Windows hash output and sidecar text.

```text
d83e41d13fdaaa64be85c9ae2a02c455dd078d210f8eed23ccf6427b38df7415
```

This evidence supports same-environment repeatability. The reviewer did not receive the private model bytes or independently refit the historical models. Cross-machine training identity and independent predictive validity remain untested. The submitted transcript does not include a native Windows pytest summary. Earlier synthetic tests passed in the development environment.

## Integration constraints

Preserve the exact nine-feature contract and category spelling. Reject missing, unfamiliar and out-of-range inputs explicitly. Report rejected inputs separately from negative decisions. Record model version and verify a separately trusted digest before loading. Keep model files, individual inputs and private assignments outside Git.

Prior stress and subgroup analyses warrant monitoring of measurement quality, rejected inputs and unresolved positive profiles. The strict runtime contract changes which profiles can receive a score. Evaluate coverage, calibration, errors and subgroup performance on independent data before considering any clinical use.

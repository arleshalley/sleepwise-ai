
# Cross-Platform Migration and Reproducibility Audit

## 1. Executive Summary

Migration of Sleepwise AI from macOS to Windows was completed
successfully on December 31, 2026.

The migration preserved the source implementation, datasets,
historical research artifacts, duplicate-aware validation
methodology, and scientific verification results through Day 14.

All defined migration acceptance criteria were satisfied.

Status: PASSED

## 2. Migration Scope

- Source code through Day 14
- Raw and processed datasets
- Historical research reports
- Frozen out-of-fold predictions
- Outer and inner validation assignments
- Model explainability artifacts
- Robustness and distribution shift reports
- Uncertainty and selective prediction reports
- Subgroup fairness audit reports
- Automated test suites
- Scientific verification modules
- Core dependency compatibility

## 3. Repository Reference

Branch:

    day14-subgroup-fairness

Original migration snapshot:

    4a84878c4c4cf7d3125ec0d226fe382b05b4378d

Final audited commit:

    5945e48d0c10d451a5a5466ad74788486cbe6b88

The difference between these commits consisted exclusively of
the addition of docs/day14_scientific_validation.md.

The documentation-only commit introduced 60 lines and did not
modify source code, tests, dependencies, or research
configuration.

At the final repository audit:

- Working tree: clean
- Local commits ahead: 0
- Local commits behind: 0
- Remote synchronization: passed

## 4. Hardware and Software Environment

| Component | Source | Destination |
|---|---|---|
| Operating system | macOS | Windows 10 Pro |
| Processor | Intel Core i9 | Intel Core i5-4570 |
| RAM | 32 GB | 3.92 GiB usable |
| Python | 3.14.0 | 3.14.11 |

The destination environment used an isolated Python virtual
environment.

To reduce memory pressure, numerical computation threads
were limited to one per supported backend during testing.

Matplotlib used the non-interactive Agg backend.

## 5. Dependency Parity

The following audited package versions matched across platforms.

| Package | Version |
|---|---|
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Streamlit | 1.69.0 |
| SHAP | 0.54.1 |
| Joblib | 1.6.0 |
| Pytest | 9.2.0 |
| Slicer | 0.0.8 |
| Cloudpickle | 3.1.3 |
| TQDM | 4.70.2 |

All audited imports succeeded.

The final pip dependency integrity check reported:

    No broken requirements found.

## 6. Raw Dataset Integrity

Dataset:

    data/raw/Sleep_health_and_lifestyle_dataset.csv

SHA-256:

    1efe7b6f781ff88078d08d81fe136cff98b1b0c32560f35f8650ca5984b77841

The source and destination dataset hashes were identical.

Result: PASSED

## 7. Migration Archive Integrity

Archive:

    SLEEPWISE_AI_v2_4a84878.zip

SHA-256:

    53966b6b39dfe7534b93f5a0fb1825f10d7eb96feea53e135434f3335f4a168d

Archive SHA-256 verification: PASSED

Archive CRC verification: PASSED

| Artifact category | Count |
|---|---:|
| Processed datasets | 7 |
| Generated research reports | 205 |
| Total migrated artifacts | 212 |
| Identical artifacts | 212 |
| Missing artifacts | 0 |
| Different artifacts | 0 |

The final independent verification established byte-for-byte
identity between all migrated artifacts and the authenticated
source archive.

## 8. Dataset Line Ending Normalization

Four previously generated Windows CSV files initially differed
from their macOS counterparts at the byte level.

The differences were caused by CRLF versus LF line endings.

All four files passed:

- Line-ending-normalized byte comparison
- Exact Pandas DataFrame comparison
- Column equality checks
- Shape equality checks

The original Windows files were backed up and quarantined
before restoring the canonical macOS artifacts.

No scientific data differences were detected.

## 9. Automated Testing

| Test suite | Passed | Duration (seconds) |
|---|---:|---:|
| Core | 66 | 4.84 |
| Day 8 | 24 | 18.54 |
| Day 9 | 23 | 11.64 |
| Day 10 | 27 | 31.77 |
| Day 11 | 23 | 17.32 |
| Day 12 | 24 | 53.38 |
| Day 13 | 24 | 82.61 |
| Day 14 | 26 | 89.59 |
| Total | 237 | 309.69 |

Additional successful subtests: 9

Failed tests: 0

The test suites were executed sequentially to reduce memory
pressure on the destination system.

Result: PASSED

## 10. Historical Scientific Verification

The following commands were executed successfully:

    python -m day12.verify
    python -m day13.verify
    python -m day14.verify

Observed results:

    Day 12 report checks passed historical
    Day 13 report checks passed historical
    Day 14 report checks passed historical

These checks verified the historical report consistency,
accounting identities, stored prediction parity, selective
prediction metrics, and subgroup audit integrity covered
by the respective verification modules.

Result: PASSED

## 11. Duplicate-Aware Validation Preservation

The historical research artifacts retained the established
duplicate-aware validation methodology.

The F_near_inputs reduced-feature reference cohort comprised:

- 109 unique profiles
- 51 inferred groups
- 36 positive profiles
- 73 negative profiles

Historical fold assignments and frozen predictions were
preserved without additional outer-validation-driven tuning.

The primary research reference remained uncalibrated tuned
L1 Logistic Regression at a fixed threshold of 0.5.

Tuned Gradient Boosting remained the challenger model.

## 12. Migration Exception Handling

The original migration utility enforced an exact Git commit
match against the migration snapshot.

After a documentation-only commit advanced the branch,
the utility rejected the final verification preflight.

A Git difference audit established that no implementation,
test, dependency, or configuration changes had occurred.

An independent read-only cryptographic verification was
therefore performed against the original migration archive.

All 212 migrated artifacts passed.

No rollback, destructive cleanup, or repeated restoration
was required.

## 13. Acceptance Criteria

| Criterion | Result |
|---|---|
| Source implementation parity | PASS |
| Raw dataset integrity | PASS |
| Processed dataset integrity | PASS |
| Historical artifact integrity | PASS |
| Archive SHA-256 verification | PASS |
| Archive CRC verification | PASS |
| Audited dependency parity | PASS |
| Import compatibility | PASS |
| Dependency integrity | PASS |
| Automated testing | PASS |
| Day 12 scientific verification | PASS |
| Day 13 scientific verification | PASS |
| Day 14 scientific verification | PASS |
| Clean Git working tree at audit | PASS |
| Remote synchronization at audit | PASS |

Final migration acceptance: 15 of 15 criteria passed.

## 14. Limitations

This audit establishes cross-platform implementation
compatibility, automated test compatibility, and exact
preservation of frozen research artifacts.

It does not establish:

- Bitwise-identical full model retraining across platforms
- Full numerical equivalence of newly generated experiments
- External dataset generalizability
- Prospective clinical validity
- Clinical deployment readiness
- Complete parity of every historical local Git branch

Python patch versions differed between the two platforms.

The Windows destination had substantially less available RAM,
requiring conservative execution settings.

The original migration utility also had a strict commit
validation limitation, which was addressed through an
independent read-only artifact verification.

## 15. Final Conclusion

The Sleepwise AI cross-platform migration through Day 14
satisfied all defined technical acceptance criteria.

The Windows environment is accepted as a compatible
development environment for subsequent project stages,
subject to its documented hardware limitations.

Historical research artifacts remain preserved.

Migration v2.0: COMPLETED

Audit date: December 31, 2026

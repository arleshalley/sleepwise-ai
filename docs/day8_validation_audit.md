# SLEEPWISE AI — Day 8 validation audit addendum
**Date:** 28 December 2026  
**Status:** Outer assignments independently audited; inner fold aggregate audit consistent. This document supplements the Day 8 scientific report and GitHub results note.

## Evidence
The user supplied the actual Day 8 `fold_assignments.csv` (872 records) and `stacking_inner_audit.csv` (120 records). These were checked against the previously supplied `fold_metrics.csv` (360 records) and `feasibility.csv`. This audit used the exported artifacts, not the original feature table or predicted probabilities.

## Outer assignment audit (verified from profile-level manifest)

| Check | Finding |
|---|---|
| Feasible configurations | 8; 5 outer fold assignments each = 40 distinct configuration-fold pairs |
| Profile ID coverage | Every configuration contains all IDs 0–108 exactly once; 109 unique profiles each |
| Duplicate assignments / missing fields | 0 duplicate configuration/profile keys; no missing fields |
| Target consistency | Every profile has the same target across configurations: 36 positive, 73 negative |
| Group containment | Each group belongs to exactly one outer validation fold per configuration |
| Reference groups retained | Every reference group is contained within one group in each E/F configuration |
| Group counts and composition | All six reported group statistics match the manifest across eight configurations (counts, largest group, singleton groups, mixed-label groups, class-containing group counts) |
| Fold-level benchmark reconciliation | 360/360 rows match derived validation/training profile count, validation/training group count, positive/negative validation class counts and exposure count |
| Paired fold assignment | All 109 profile IDs have identical fold assignments across the six D/E/F full/reduced combinations; D minimal also shares this reference split |
| Historical comparison | Day 7 aggregate parity previously verified 12/12; historical assignment manifest itself is not supplied |

Strict reduced-feature F outer validation distribution:

| Fold | Profiles | Groups | Target 0 | Target 1 |
|---|---:|---:|---:|---:|
| 1 | 22 | 8 | 14 | 8 |
| 2 | 22 | 8 | 15 | 7 |
| 3 | 22 | 12 | 15 | 7 |
| 4 | 22 | 11 | 15 | 7 |
| 5 | 21 | 12 | 14 | 7 |
| Total | 109 | 51 | 73 | 36 |

The six full/reduced configurations reuse the same holdout assignments, so their scores are paired for a feature/model comparison, not six independent samples. D/minimal shares the reference assignment but has 59/109 (54.13%) recorded exact-input exposure. E/minimal records 0 exposure, 28 groups (2 mixed-label groups), and uneven positive counts [12, 2, 1, 18, 3] across the five folds. F/minimal is infeasible (previous feasibility report: 1 group); there is no assignment manifest for this intentionally skipped configuration. Recorded exposure flags were checked against fold counts, not independently recomputed from raw predictors.

## Nested stacking audit (aggregate scope)
120 records = 8 feasible protocol/feature configurations × 5 outer folds × 3 inner folds. Every record is of group_stacking and all reported overlap values are zero.

| Check | Result |
|---|---|
| Missing fields or duplicated config/outer/inner keys | None |
| Inner folds per outer training partition | 3 for all 40 outer partitions |
| Inner rows accounted for | Each inner train + validation count equals size of corresponding outer training set (120/120) |
| Inner groups accounted for | Each inner train + validation group count equals outer training group count (120/120) |
| Sum of inner held-out counts | For all 40 outer partitions, sum of inner validation profile counts equals corresponding outer-training profile count; same check passes for group counts |
| Reported group overlap | 0 for 120/120 records |
| Smallest inner validation partition | 22 profiles, at least 6 groups |

These checks establish **aggregate consistency of the recorded inner split audit**, not independent verification of exact profile or group identities in inner training/validation folds, class coverage in each inner fold, or that all inner OOF predictions were produced exclusively using the intended rows. The supplied inner audit contains counts, not individual assignments or predictions. For a fully independent audit, export per-profile outer/inner group assignments (or verify from reproducible source with the same data and seed), confirm no outer validation profile appears in any inner training/validation split, and validate exactly-once meta-training OOF coverage. Do not publish row-level assignments or patient records without appropriate authorization.

## Disposition
The actual Day 8 benchmark completed; the outer assignment audit and reconciliation passed. Nested stacking audit counts are consistent. Thus reduced LR remains the provisional research lead and reduced GB the nonlinear challenger; no change to the scientific shortlist is warranted. Original data provenance, original Day 7 fold manifest identity, per-profile inner assignment checks, independent validation, and exact post-fix full pytest results remain unverified.

## GitHub closeout
Copy this aggregate-only addendum into `docs/day8-validation-audit.md` if that destination is unused (otherwise inspect and merge). Reference it from earlier Day 8 documentation so its previously listed outer-fold audit limitation is resolved, while keeping the precise inner audit limitation. Preserve local input artifacts privately. Run:
~~~bash
python -m pytest tests day8/tests -v
git status --short
git add docs/day8-validation-audit.md
git diff --cached
~~~
After reviewing the full test transcript and staged changes, commit/push intended code and docs only. No repository change or push has been performed by this review. Do not claim all tests pass without actual post-fix output or clinical validation.

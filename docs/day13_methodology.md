# Sleepwise AI · Day 13
## Uncertainty, selective prediction and abstention

### Question and protocol

Can a research model defer uncertain profiles without disproportionately withholding outputs from people with the positive dataset label? Report the cost in coverage alongside the remaining errors. The outcome is low reported sleep quality. No action in patient care follows from these experiments.

The Day 12 median fallback missed 15 of 36 positive profiles for logistic regression (LR) and 31 for gradient boosting (GB) when all sleep durations disappeared. The novelty screen actually flagged fewer records. Day 13 checks completeness before inference. This is a response to findings in a reused cohort. All comparisons remain exploratory.

Retain F_near_inputs, the nine reduced predictors, 109 deduplicated profiles in 51 inferred groups, the five verified outer splits, historical inner memberships, uncalibrated L1 LR as primary and GB as challenger. Only p ≥ 0.5 defines a positive classification. The production-mode research run reuses Day 12's loader and Days 8–11 validation code. It checks Day 12 metadata and both clean score columns against fresh fold refits. Tolerance is 1e-6 with identical binary decisions. The ten per-fold candidates remain frozen. No outer outcome selects a model, cutoff or preferred policy.

### Selection using training data

Within outer fold f, retrieve the raw Day 10 middle OOF predictions for each family on exactly the outer training IDs. Verify group and label identity. The original Day 10 process selected and fitted each middle model without its middle validation groups. Its predictions estimate the score distribution of the tuning process and can involve different candidates from the final fold refit. The program relies on the integrity of those saved scores. It checks identity and range, without independently rebuilding Day 10.

Binary entropy in bits is H(p) = −p log₂ p − (1−p) log₂(1−p), taking 0 log 0 as 0. Margin is |p−0.5|. H is 1 at 0.5 and 0 at the endpoints. For binary scores they induce the same confidence ranking in opposite directions. Neither gives an observed error probability. A confident model can make a systematic mistake.

For n training OOF scores, take sorted entropy number ceil(0.80 n), counting from one. Accept when H ≤ that fold's limit. This target is an illustrative workload assumption. Ties stay together, so training coverage can exceed 80%. Held-out coverage may be lower or higher. Labels verify identity only in this step. The classification threshold stays at 0.5.

### Five clean-input policies

1. **All** issues every clean score.
2. **Entropy** is the primary selective policy. It uses the training-derived limit.
3. **Agreement** issues when both families classify on the same side of 0.5. Each retains its own probability. The disagreement score for descriptive curves is |pLR−pGB|.
4. **Bootstrap stable** issues when the empirical 2.5th and 97.5th probability percentiles lie on the same decision side. Defer when low < 0.5 ≤ high.
5. **Combined** requires entropy acceptance, agreement and bootstrap stability. It can sharply reduce access to scores and is evaluated as a diagnostic comparison.

For the fourth policy, sample as many groups as are in the training fold with replacement, including all member profiles for every occurrence. Refit preprocessing and the same candidate from scratch on the resample. The seed [13013, fold] pairs both models' requested draws. Log one-class and nonconverged attempts separately. Stop with fewer than two valid fits. Report sample SD and central percentile range among successful refits. Fifty attempts per family per fold limit runtime and yield coarse tail estimates. These ranges describe training-sample instability conditional on fixed candidate selection. They do not include all uncertainty about a future outcome. Compare valid counts before interpreting. No new outer predictions feed into a fit.

### Reading selective performance

For an acceptance indicator A and error indicator E, coverage = ΣA/N and selective risk = Σ(A E)/ΣA. Brier loss is averaged over accepted profiles. For group weighting set wᵢ = 1/size(groupᵢ), then compute ΣwA/Σw and ΣwAE/ΣwA. This weights groups equally before selection. A partially retained group has less total accepted weight than a fully retained group. Positive and negative coverage use their respective class denominators. The fraction of all positives detected is accepted true positives divided by all positives. Count accepted false negatives, accepted false positives and deferred positive profiles separately. Deferred baseline errors are errors a full-coverage model would have made on withheld records. They have no observed resolution after referral.

Example: if 10 positive profiles include six detected, one missed and three deferred, sensitivity among scored positives is 6/7. Only 6/10 received a positive output. Both matter. In a clinical analogy, requesting a missing diary entry leaves an assessment unfinished. It cannot count as a correct classification.

The diagnostic curves sweep unique observed uncertainty scores on pooled OOF predictions. All ties enter together. At each cutoff the curve reports error among accepted profiles. Curves are descriptive and cannot be used to choose an operating point on these folds. The primary fold-specific entropy rule can differ from a single pooled cutoff. At zero coverage risk is undefined and the CSV cell is blank.

### Stress replay

Reproduce all 18 Day 12 scenarios with common input perturbations and 30 repetitions per stochastic scenario. Recreate the original masks from seed [12042, fold, repeat] after the five numerical noise draws. Day 12's generator creates fallback copies internally. Day 13 reconstructs the missing cells on the original unfilled inputs before sending any rows to the gated model. The gate checks for null Sleep Duration or Stress Level first and labels those critical_missing. Other nulls receive other_missing. Only complete rows reach predict_proba. Among complete rows entropy can cause a further deferral. The model receives schema-validated data from the historical loader. Empty strings, arbitrary external input and measurement validity need separate handling in a future application.

The stress experiment evaluates the primary completeness-plus-entropy rule only. Whole-field outages must yield zero coverage, undefined conditional risk and zero positive outputs. At independent 30% cell masking the chance of all nine fields being available is 0.7⁹ ≈ 4.04% before entropy selection. At 10% masking it is 0.9⁹ ≈ 38.74%. That loss of access is a cost of the complete-case design. Report actual coverage and the number of repetitions with any accepted profiles. Risk averages only defined repeat risks after pooling folds per repetition. Counts in the summary are repeat averages. Use stress_repeats for integer counts. Day 12 imputed full-cohort loss and Day 13 conditional risk have different denominators and cannot directly establish a performance improvement.

### Separate split-conformal feasibility experiment

A tuned outer candidate has already used inner data for selection. To avoid reusing those labels in a calibration partition, run separate reference models with fixed IDs lr_04 and gb_09, chosen as demonstrations. These fits never replace the primary predictions. In each outer training fold, uniformly permute groups with seed [13014, fold]. Reserve 12 groups when available, keeping at least two proper-training groups. Fit preprocessing and classifier solely on proper training groups. Record infeasible fits. Do not retry splits based on outcomes.

For the true label define nonconformity s = |y−p|. Within each calibration group take its maximum, so coverage concerns all observed profiles in a group. Set k = ceil((m+1)(1−α)) with m calibration groups and α = 0.10. Use the kth smallest group maximum. If k exceeds m use 1, giving the full label set. With m = 12 the rank is 12, so the largest calibration score sets the cutoff. This can make sets uninformative.

Include label 0 when p ≤ q and label 1 when 1−p ≤ q. Report empty, singleton and both-label counts, profile coverage and the number of held-out groups with every member covered. Empty and both-label sets provide no unique classification. Pool counts across folds before dividing. Prediction-set coverage and the fraction of predictions issued by a selective classifier measure different events. Historical groups are inferred from similar inputs and splits were stratified. Exchangeability of future groups has not been established. No 90% coverage guarantee is claimed for this cohort or future patients.

### Audit plan

Inspect fold_audit first. Compare all vs entropy for each model, with positive coverage, deferred positives and group-weighted risk. Check the saved Day 9 prediction benchmark: agreement accepts 105/109 profiles with three shared errors, including one false negative. Correct classifications among the remaining four withheld profiles differ across models. Agreement cannot identify shared errors. Investigate high score uncertainty alongside the stress replay and prediction-set efficiency. Keep all prespecified policies in the report. Use independent data for future policy revisions or clinical claims.

### Method references

- Geifman and El-Yaniv, Selective Classification for Deep Neural Networks (2017). https://arxiv.org/abs/1705.08500
- Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification (2021). https://arxiv.org/abs/2107.07511

The specific grouping, gate, scenario settings and fixed comparator choices are Sleepwise AI research decisions.

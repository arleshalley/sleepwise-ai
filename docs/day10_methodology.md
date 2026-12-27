# Day 10 — Learning notes and scientific methodology

## 1. Discrimination versus calibration
ROC AUC is the probability a randomly drawn positive profile receives a higher score than a randomly drawn negative profile (half credit for ties). Good discrimination does not imply good probability calibration. With 10 profiles each assigned p=.8, a calibrated population would have about 8 positives on average, not necessarily exactly 8 in a sample of 10. The endpoint here is contemporaneously reported low sleep quality, NOT future disease or a validated diagnosis.

Clinical analogy: a score may rank higher-risk people correctly, but if it systematically predicts 80% when the corresponding observed frequency is 50%, its probability estimates are misleading. Calibration aims to correct probabilities, rather than simply improve classification. The small reconstructed groups are not verified patient identities.

## 2. Calibration models
Let p be an original probability, z=log(p/(1-p)), with p clipped to [1e-6,1-1e-6] only for the logit transformation.
- Raw identity map: q=p.
- Monotone sigmoid (Platt-style) recalibration: q=sigmoid(a+bz), b>=0. Fit a,b on honest OOF base-model probabilities with binary negative log likelihood plus .01*b²/2 (mean loss); fixed ridge slope penalty and slope nonnegative by design. This is not the historical textbook Platt target smoothing or sklearn's exact CalibratedClassifierCV implementation. The penalty was prespecified to reduce extreme fits in small samples; it is not empirically optimized. A monotone map preserves ranking within a fold except ties, but pooled cross-fold AUC can change because maps differ by fold.
- Isotonic: minimize Σ(y_i-q_i)^2 subject to q_i<=q_j whenever p_i<=p_j; predictions piecewise monotone, constant outside training range. Flexible but can produce 0/1 and ties on very small samples; log loss penalizes confident mistakes strongly. Identity is always an option.

Clinical analogy: sigmoid fits a restrained correction to a score; isotonic allows the shape to follow observed frequency with fewer assumptions but higher variance. Neither is guaranteed better than the original probability.

## 3. Why another level of nesting?
Reusing predictions made by a candidate whose hyperparameters were tuned using that same profile's label can leak through selection, even if the pipeline never fitted the row itself. Worse, evaluating calibrated scores on the cases used to fit the calibration map overstates calibration quality. To choose both calibrator and threshold, form honest predictions from the entire tuned-and-calibrated procedure.

Definitions: O original outer validation, T original outer training. For V_j a middle holdout inside T, D_j=T\V_j. For C a calibration holdout inside D_j, tune using grouped sub-CV only on D_j\C, refit there, predict C. This produces raw OOF calibration training data inside D_j. Independently tune the base on D_j with grouped 3-fold CV and predict V_j. Fit calibration on the raw honest D_j predictions, apply to V_j. Thus no data in V_j or O is used to fit its middle base/calibrator or choose hyperparameters. Pool all V_j predictions, select calibration and threshold. On T, tune with the original Day 9 middle splits; train final calibrators on pooled raw middle scores and T outcomes; apply to O once.

Final hyperparameter selection uses its T labels only; comparing it to Day 9 stored candidate/predictions is a deterministic parity check, not selecting a new model from O. A mismatch stops the experiment. Original Day 9 data and mapping hashes pinned to the audited artifacts, and all grouping checks retained. Subfolds use first feasible fixed seed from 42..105 only on class/group support, no outcome-performance search. Small group counts still limit precision. No patient-level or external validation is implied.

## 4. Probability metrics and reliability
Brier = (1/n) Σ (q_i-y_i)^2, lower better. Log loss = -(1/n)Σ[y_i log q_i + (1-y_i)log(1-q_i)]. For numerical safety sklearn clips probabilities at machine precision in log loss.
Reliability diagram: bin q into five fixed equal-width bins; in each bin b plot mean p_b versus observed fraction o_b. Report n_b; empty bins omitted. ECE = Σ(n_b/n)|p_b-o_b|. ECE is bin-dependent, unstable with small sample sizes and not a proper scoring rule. It is secondary only.
Binned Murphy-style decomposition: UNC=π(1-π), REL=Σ w_b(p_b-o_b)^2, RES=Σ w_b(o_b-π)^2. Brier of bin-mean predictions = REL - RES + UNC. Continuous unbinned Brier may differ; binning_residual = raw Brier - binned Brier, explicitly reported. Do not equate binned approximation to the original Brier.
Calibration-in-the-large intercept: solve mean(sigmoid(a+logit(q)))=mean(y), with slope fixed to 1; ideal a=0. Descriptive joint calibration regression logit Pr(Y=1)=a+b logit(q); ideal b=1 (a=0). In the event of constant scores, complete/quasi separation, or fitting failure, return unavailable slope with status, not infinite coefficients. Training pooled regressions on held-out scores for diagnostics is not used to adjust these scores. No confidence intervals for these descriptive coefficients. Clipping 0/1 affects these diagnostics.

Clinical analogy: inspect whether observed frequencies agree with expected frequencies across clinically meaningful risk strata, but these bins are illustrative and their counts small. No calibration metric guarantees reliable individual probability or clinical utility.

## 5. Threshold optimization
For t, predict positive if q>=t. Sens=TP/(TP+FN), Spec=TN/(TN+FP), BA=(Sens+Spec)/2, F1=2TP/(2TP+FP+FN). Youden J=Sens+Spec-1=2 BA-1. Choose t in [.10,.15,...,.90] on middle OOF only, maximizing BA (equivalently J), ties nearest .5 then smaller. This prespecified statistical objective gives equal weight to class-conditional error rates, not clinical harm or real prevalence. A 0.5 reference is held fixed for comparison, not a justified clinical action threshold. The adaptive-threshold procedure can choose different t in every outer fold. Only decisions change; the OOF probabilities for selected_05 and selected_adaptive must be identical, and probability metrics identical. Do not optimize thresholds from outer ROC curves. The adaptive thresholds are not a final operating point.

Illustrative example: for 10 positives, 20 negatives, TP=8 FP=4 FN=2 TN=16, sensitivity=.8, specificity=.8, BA=.8. Moving the threshold lower can increase sensitivity at expense of specificity; real clinical costs, harms and benefits must be known before interpreting a decision threshold.

## 6. Hypothetical Decision Curve Analysis
At a **fixed probability risk threshold** t in (0,1), decision rule act if q>=t. Relative false-positive cost to true-positive benefit w=t/(1-t). Net benefit NB=TP/n - FP/n * w.
Act on all: NB_all=π-(1-π)w; act on none: NB_none=0. The DCA curve compares each probability procedure with these references across a prespecified illustrative grid .10.. .90. At t=.2, w=.25; if n=100, TP=20, FP=12, NB=.20-.12*.25=.17 (17 net true-positive equivalents per 100 profiles under the hypothetical utility).
The example does not recommend a medical intervention, and this dataset has no specified action, treatment effect, real harms or target clinical prevalence. DCA is a methodological demonstration; graph viewing must not select a clinical threshold or claim clinical benefit. The DCA is not computed by applying the per-fold selected adaptive threshold at every t; that would confuse decision cost and probability cutoff. Selected_05 probabilities and selected_adaptive probabilities are identical.

## 7. Paired group bootstrap
Resample all existing groups with replacement, preserving each group's profiles and the same resampled indices for compared procedures within a family (1000 default, seed 2026, omit one-class draws). Compute candidate minus reference Brier, F1 and BA using fixed OOF probabilities and the actual saved decisions; do not threshold adaptive predictions at .5. Percentile intervals are conditional on already estimated scores and decisions; do not capture fitting, calibration selection, threshold variation, overlapping training sets, data dependence or earlier researcher choices. A zero Brier difference for adaptive vs selected_05 is mathematically expected, not evidence of equal clinical outcomes. Report as descriptive paired uncertainty; no p-values or claims of superiority. No cross-family bootstrap contrast in this implementation; both family summaries available.

## 8. Research interpretation rubric
1. Verify raw probability parity and group integrity before interpreting numbers.
2. Compare raw_05 vs selected_05 on Brier, log loss, ECE, slope and reliability. Prefer raw if calibrated procedure fails to improve probability accuracy; avoid retrospective changes to the selection rule based on this outer assessment.
3. Compare selected_05 versus selected_adaptive classification metrics and TN/FP/FN/TP; note threshold changes can hurt generalization. Never use Brier change to evaluate threshold-only improvement; probabilities are identical.
4. Check selected calibrator and threshold stability; instability may reflect few effective groups. The primary LR and challenger GB were chosen in prior exploratory work. Model/feature/threshold choices on this cohort are not final deployment settings.
5. Assess hypothetical decision curves at prespecified illustrative thresholds; no medical action is defined. Need a new patient-level independent/temporal cohort, realistic prevalence, specified action, utility, calibration and clinical protocol before clinical implementation.

## 9. Coding walkthrough and exercises
- validation.py: read and verify original assignments, exact hashes, preflight all nested splits, persist complete memberships.
- calibration.py: stable clipped logit, monotone fixed sigmoid, isotonic, method and threshold selection.
- nested.py: training-side tuning on locally sliced data; independent deeper raw OOF calibration scores; final raw probability parity with Day 9; no holdout used for training/selection.
- metrics.py: proper probability scores, binned calibration diagnostics, decision curve, classification and paired uncertainty.
- visualize.py: plotting from reports only.
- tests/test_day10.py: synthetic and arithmetic verification; reduced-grid end-to-end test plus separately executed full synthetic CLI.

Knowledge checks:
1. If AUC stays unchanged but log loss decreases, did calibration necessarily improve ranking? No.
2. If q changes after isotonic calibration but ranking largely stays intact, can Brier improve? Yes.
3. Can the optimal threshold be chosen using the outer ROC curve and then report outer sensitivity as unbiased? No.
4. What is the net benefit at t=.2 with TP=20, FP=12 and n=100? .17.
5. Why tune base inside each calibration training split? Prevent each held-out calibration label from influencing base hyperparameter choice.
6. Why do fewer unique groups matter? Effective independent support is smaller than nominal profile count.
7. Why is ECE not exact calibration error? Binning, limited data and finite sample uncertainty.
8. Why not deploy the most frequent Day 9 parameter or Day 10 threshold? The modal choice is descriptive; need a prespecified full-data development method and untouched validation.
9. Why does changing threshold not improve Brier? It changes binary decisions, not probabilities.
10. Why not infer clinical treatment benefit from DCA here? The action, harm, benefit, actual patient population and independence have not been established.

Suggested 5–7 hours: 45 min calibration mathematics; 60 min nested diagrams and code; 45 min tests; 60 min full benchmark/debugging; 60 min analysis; 30 min documentation and Git.

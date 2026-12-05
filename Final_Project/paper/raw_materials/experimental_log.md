# Beyond Ensemble Agreement — experimental log

## Experimental setup
CIFAR-10 uses fixed, stratified splits (split seed 42): 35,000 CNN-training images, 10,000 detector-training images, 5,000 validation images, and the separate official 10,000-image test set. Three CIFAR-adapted ResNet-18s (seeds 1/2/3) use a 3×3 stride-1 stem, no initial maxpool, and 512-dimensional penultimate features. The recorded recipe is 100 epochs, SGD (LR 0.1, momentum 0.9, weight decay 0.0005), cosine scheduling, batch 128, random crop/horizontal flip on CNN training only. Evaluation preprocessing is deterministic.

The ensemble averages member softmax probabilities. Its uncalibrated argmax fixes predictions and error targets throughout. Output features are confidence, predictive entropy, top-two margin, and mutual information. Within each network's own feature space, Euclidean distance is measured to its centroid for the **ensemble-predicted class**. Centroids use CNN-training labels only; per-network distance mean/std use detector-training predictions without labels. Standardized distances yield mean novelty, population standard deviation across members (novelty variation), and maximum novelty. Raw representation vectors are never compared across networks.

| Detector | Features |
| --- | --- |
| A | Four output features |
| B | A + mean novelty |
| C | B + novelty variation |
| D | C + maximum novelty |

Each feature set has logistic regression (C=1, max_iter=2000) and an MLP: Linear(d,32), ReLU, Linear(32,1), sigmoid risk at inference. MLP training uses BCEWithLogits, Adam 0.001, batch 256, up to 200 epochs, patience 20. Scalers fit detector-training data only. MLP seeds 11/22/33 are each early-stopped on validation AURC; the lowest validation-AURC seed is frozen (original ensemble A/B/C=33, D=22). Three-seed sensitivity is separate from selected-model evaluation.

Metrics: error AUROC (higher better), AURC (lower better), and selective risk at exact 80%/90% coverage. AURC averages cumulative error fractions over all accepted-prefix sizes after sorting by increasing risk, then original example ID. Validation-only thresholds separately measure actual coverage and accepted risk. Paired 95% percentile bootstrap intervals use 2,000 resamples; pooled corruption analyses resample original-image clusters. These quantify uncertainty conditional on the fitted system, not across independently trained ensembles.

**Protocol deviation:** CNN checkpoints were selected by minimum validation loss, although the original specification requested maximum validation accuracy. Existing selections were preserved after test evaluation. Sources: ensemble configuration (`configs/ensemble.json`), detector protocol (`results/validation/frozen_protocol.json`), evaluation code (`src/final_evaluation.py`).

### Fit and evaluation boundaries

| Samples | Fitted or evaluated components |
|---|---|
| 35,000 CNN-train | CNN weights, centroids, H7 covariance |
| 10,000 detector-train | Label-free novelty reference statistics, detector feature scalers and detector weights |
| 5,000 validation | CNN checkpoint selection, shared temperature, detector checkpoint/seed selection, risk thresholds |
| Official 10,000 test | Final clean evaluation |
| CIFAR-10-C official test copies | Frozen evaluation on Gaussian noise, motion blur, and JPEG, each at 1/3/5 |
| Clean and synthetic noise 1/3/5 versions of detector-train/validation | Adapted A/B only. Training sources fit scaler/weights. Validation sources select checkpoint and seed by mean of four per-condition AURCs. Thresholds use clean validation only. |

Development Gaussian noise uses clipped additive noise in [0,1], sigma 0.04/0.08/0.10 and uint8 truncation before deterministic preprocessing. The adaptation leaves original clean centroids and novelty normalization frozen. Versions remain in their source split and each condition has equal weighting. CNN augmentation uses random crop 32 with padding 4 and horizontal flip. Corruption-adapted epochs process four times as many rows as clean-only epochs. Unanimous means all three member argmaxes agree. Confident-unanimous additionally requires uncalibrated ensemble confidence ≥0.9.

The ten new ensembles use the original architecture and recipe with distinct configured CNN seeds. Per-ensemble fitting and validation selection precede evaluation. Versions and seeds are recorded in the setup provenance.

Fixed split (`splits/cifar10_seed42.npz`), CNN config (`configs/ensemble.json`), replication seeds (`configs/replication.json`), adaptation config (`configs/adaptation.json`), extension config (`configs/extensions_h7_h8.json`), locked final dependencies (`results/final/requirements.lock.txt`)


### Additional reproducibility details

- Cross-entropy for CNN fitting. CosineAnnealingLR uses T_max equal to the configured 100 epochs. RGB normalization mean (0.4914, 0.4822, 0.4465) and standard deviation (0.2470, 0.2435, 0.2616).
- The ten replication CNN seed triples are (1011,1012,1013), (1021,1022,1023), (1031,1032,1033), (1041,1042,1043), (1051,1052,1053), (1061,1062,1063), (1071,1072,1073), (1081,1082,1083), (1091,1092,1093), and (1101,1102,1103).
- Adaptation development noise seed is 20261106. Validation selection breaks ties by earliest epoch then lowest seed. The archive realizations are distinct from development-generated noise. The adaptation bootstrap seed is 20261107.
- The seed-1 training log records 100 epochs and minimum validation loss 0.2377 at epoch 96. Final test accuracy is a separate endpoint. Artifact provenance: `cifar10-890604.log`, `cifar10-890616.log`, `cifar10-890617.log`, `adaptation-1047614.log`, `results/final/sealed_protocol.json`, `results/adaptation/frozen.json`.

## Experiment log

The tables below contain the principal experiment evidence. The original ensemble and the ten fresh ensembles are separate evidence sets. Checkpoint hashes and run timestamps belong to the sealed protocols, audits, and run manifests.

### Experiment E01 — Clean novelty and output baselines

#### Research question
Does adding mean novelty improve error detection?

#### Hypothesis
H2 predicts B−A < 0. H6 predicts an MLP advantage.

#### Protocol
Original clean test, fixed uncalibrated predictions, 523 errors. See setup for seeds and frozen selection.

#### Baselines
All single-score baselines plus learned A–D LR and selected MLP.

#### Results
| detector | aurc | auroc | risk80 | risk90 |
| --- | --- | --- | --- | --- |
| confidence | 0.0054271212241569 | 0.9364053577636184 | 0.00625 | 0.0166666666666666 |
| entropy | 0.0055221634483194 | 0.9348857281723224 | 0.00625 | 0.0167777777777777 |
| margin | 0.0054059245742442 | 0.9362637247347962 | 0.006125 | 0.0168888888888888 |
| mutual_information | 0.005828387813133 | 0.9261466474836632 | 0.006875 | 0.0188888888888888 |
| A_lr | 0.0054597772086934 | 0.9359092386498378 | 0.00625 | 0.0165555555555555 |
| A_mlp_selected | 0.0054349934563107 | 0.9362836986234762 | 0.00625 | 0.0165555555555555 |
| B_lr | 0.0050164920891805 | 0.9390283933871498 | 0.00575 | 0.0158888888888888 |
| B_mlp_selected | 0.0049547798928348 | 0.9400688514065754 | 0.006 | 0.0155555555555555 |
| C_lr | 0.0050344821957237 | 0.9386946882166768 | 0.005625 | 0.0164444444444444 |
| C_mlp_selected | 0.0051600517457818 | 0.9365611137440328 | 0.006 | 0.0172222222222222 |
| D_lr | 0.0050300483793578 | 0.938772566206884 | 0.00575 | 0.0166666666666666 |
| D_mlp_selected | 0.0050181359118594 | 0.9389910684436568 | 0.006375 | 0.0155555555555555 |
| temperature_confidence | 0.0054811563888408 | 0.936421700036175 | 0.0065 | 0.0161111111111111 |

Selected-MLP clean results:

| Configuration | AUROC | AURC | Accepted errors at 90% coverage |
| --- | --- | --- | --- |
| A | 0.9363 | 0.005435 | 149 |
| B | 0.9401 | 0.004955 | 140 |
| C | 0.9366 | 0.005160 | 155 |
| D | 0.9390 | 0.005018 | 140 |

**H1, primary:** C−B AURC = +0.0002053, CI [+0.0000870, +0.0003528]. Novelty variation worsens the primary comparison; H1 is unsupported. LR C−B is inconclusive (+0.0000180, CI [−0.0000704, +0.0000922]).

**H2:** B−A is −0.0004802, CI [−0.0010193, −0.0000757], for MLP; −0.0004433, CI [−0.0010320, −0.0000057], for LR. Mean novelty provides conditional evidence of improvement, about 8.8% relative MLP AURC reduction and nine additional errors rejected at equal 90% coverage. H2 is secondary and unadjusted. The adaptation analysis reproduces the LR point estimate with a different bootstrap seed and an interval that marginally crosses zero.

**H3:** MLP D−C = −0.0001419, CI [−0.0003971, +0.0000427]; maximum novelty has no clear incremental benefit. **H6:** clean MLP−LR intervals span zero for every feature set; nonlinear superiority is not established.

**Sensitivity/diagnostics:** three-seed AURC mean±population std is 0.004952±0.000003 for B versus 0.005126±0.000055 for C. Permuting variation over 100 permutations raises AURC by 0.000145 (LR) / 0.000339 (MLP): this demonstrates reliance, not independent useful information. Validation correlations include mean/max novelty 0.976, variation/mean 0.646, and variation/mutual information 0.673; collinearity complicates interpretation. Original clean intervals and seed sensitivity are in the cluster’s `results/final/clean_bootstrap.csv` and `results/final/seed_sensitivity.csv`. Validation correlations (`results/validation/feature_correlations.csv`).

#### Interpretation
B gives the clearest incremental gain over A on the original clean set.

#### Limitations
One fitted ensemble. Secondary comparisons are unadjusted.

#### Provenance
`results/final/main_table.csv`, `results/final/clean_bootstrap.csv`, `results/final/sealed_protocol.json`, `src/final_evaluation.py`


### Experiment E02 — Training-seed replication

#### Research question
Does the incremental effect repeat across fresh ensembles?

#### Hypothesis
Carry forward original H1–H3.

#### Protocol
Ten fresh three-CNN ensembles on the fixed splits, fit and freeze independently.

#### Baselines
Same A–D and output baselines.

#### Results
The ten new ensembles each trained three fresh CNNs and fit their own geometry, normalization, and detectors on the same fixed data partitions. The table shows mean selected-MLP AURC differences and pointwise 95% percentile intervals from 20,000 ensemble resamples. Negative differences favor the added feature.

| Condition and comparison | Mean ΔAURC | 95% interval | Negative effects |
| --- | ---: | ---: | ---: |
| Clean, B−A | −0.000161 | [−0.000277, −0.000053] | 8/10 |
| Clean, C−B (H1) | +0.000037 | [+0.000001, +0.000076] | 2/10 |
| Clean, D−C | −0.000001 | [−0.000013, +0.000012] | 5/10 |
| Clean, confident unanimous, B−A | −0.000130 | [−0.000270, +0.000002] | 6/10 |
| Noise 3, clean-trained B−A | +0.005745 | [+0.003255, +0.008294] | 0/10 |
| Noise 3, adapted B−A | −0.005184 | [−0.008207, −0.002747] | 10/10 |
| Noise 5, clean-trained B−A | +0.003097 | [+0.000958, +0.005270] | 3/10 |
| Noise 5, adapted B−A | −0.003661 | [−0.005134, −0.002385] | 10/10 |

Clean C−B provides no support for H1. Its small positive bootstrap interval is sensitive to interval method. The Student-t interval includes zero (approximately [−0.000009, +0.000083]). The clean B−A benefit survives both interval methods on all examples. Evidence for that benefit among confident unanimous examples is less conclusive. Effect summary (`results/replication_analysis/effect_summary.csv`), per-ensemble effects (`results/replication_analysis/per_ensemble_effects.csv`).

Clean-trained MLP B improved on A in all ten ensembles at every tested blur/JPEG severity. Noise adaptation weakened the mean B−A effect on clean and every blur/JPEG condition, with positive Gamma intervals. The adapted B−A intervals for those conditions span zero. Mild noise offers no clear MLP recovery, and adapted LR has positive mean B−A with intervals above zero at all three noise severities. For clean B, Mahalanobis novelty and stage-1/stage-2 Euclidean novelty each gave higher AURC than stage-4 Euclidean novelty in all ten ensembles. Shift figure (`results/replication_analysis/04_shift.png`), adaptation figure (`results/replication_analysis/05_adaptation.png`), geometry and depth figure (`results/replication_analysis/08_geometry_depth.png`).

#### Interpretation
Mean novelty has a modest clean advantage in the replication set.

#### Limitations
Shared data and architecture.

#### Provenance
`configs/replication.json`, `src/replicate.py`, `results/replication_analysis/per_ensemble_effects.csv`, `results/replication_analysis/manifest.json`


### Experiment E03 — Confident unanimous errors

#### Research question
Do representation features identify errors even when members agree?

#### Hypothesis
H4 predicts a benefit within agreement subsets.

#### Protocol
Evaluate unchanged scores in all, unanimous, and confident-unanimous subsets.

#### Baselines
A–D per detector family.

#### Results
**Method:** evaluate unchanged detectors on unanimous predictions and on unanimous predictions with uncalibrated confidence ≥0.9. Suppress AUROC when either class has fewer than 20 examples.

**Results:** 9,274 test predictions are unanimous (9,050 correct, 224 wrong); 8,850 are confident and unanimous (8,719 correct, 131 wrong). Within the confident-unanimous subset, A/B/C MLP AURCs are 0.002428/0.001947/0.001992; AUROCs are 0.8858/0.8978/0.8961. At 90% **subset** coverage they accept 49/45/42 errors; at 80% they accept 21/22/20.

**Validity:** novelty helps some confident errors, but B is not better at every operating point. C can beat B at a chosen coverage while having worse integrated AURC. Subset point estimates have no new paired intervals in this analysis. Frozen-threshold galleries show both successes and regressions; they are descriptive, not causal explanations. Matched-coverage subset counts (`results/exploratory/matched_coverage_errors.csv`).

#### Interpretation
Conclusions depend on the metric and operating point.

#### Limitations
Restrict claims to observed subsets and intervals.

#### Provenance
`results/final/agreement_table.csv`, `results/exploratory/matched_coverage_errors.csv`, `results/replication_analysis/integrity_audit.csv`


### Experiment E04 — Dispersion and maximum

#### Research question
Does variation add value beyond mean novelty?

#### Hypothesis
H1 requires negative C−B with paired CI below zero. H3 predicts D−C < 0.

#### Protocol
Use the validation-selected MLPs and paired test rankings. Report LR and seeds separately. Permute D_novelty as a diagnostic.

#### Baselines
B vs C and C vs D.

#### Results
Selected-MLP clean results:

| Configuration | AUROC | AURC | Accepted errors at 90% coverage |
| --- | --- | --- | --- |
| A | 0.9363 | 0.005435 | 149 |
| B | 0.9401 | 0.004955 | 140 |
| C | 0.9366 | 0.005160 | 155 |
| D | 0.9390 | 0.005018 | 140 |

**H1, primary:** C−B AURC = +0.0002053, CI [+0.0000870, +0.0003528]. Novelty variation worsens the primary comparison; H1 is unsupported. LR C−B is inconclusive (+0.0000180, CI [−0.0000704, +0.0000922]).

**H2:** B−A is −0.0004802, CI [−0.0010193, −0.0000757], for MLP; −0.0004433, CI [−0.0010320, −0.0000057], for LR. Mean novelty provides conditional evidence of improvement, about 8.8% relative MLP AURC reduction and nine additional errors rejected at equal 90% coverage. H2 is secondary and unadjusted. The adaptation analysis reproduces the LR point estimate with a different bootstrap seed and an interval that marginally crosses zero.

**H3:** MLP D−C = −0.0001419, CI [−0.0003971, +0.0000427]; maximum novelty has no clear incremental benefit. **H6:** clean MLP−LR intervals span zero for every feature set; nonlinear superiority is not established.

**Sensitivity/diagnostics:** three-seed AURC mean±population std is 0.004952±0.000003 for B versus 0.005126±0.000055 for C. Permuting variation over 100 permutations raises AURC by 0.000145 (LR) / 0.000339 (MLP): this demonstrates reliance, not independent useful information. Validation correlations include mean/max novelty 0.976, variation/mean 0.646, and variation/mutual information 0.673; collinearity complicates interpretation. Original clean intervals and seed sensitivity are in the cluster’s `results/final/clean_bootstrap.csv` and `results/final/seed_sensitivity.csv`. Validation correlations (`results/validation/feature_correlations.csv`).

#### Interpretation
The original clean primary contrast worsens. The ten-ensemble mean C−B is also positive.

#### Limitations
Three-member population SD is based on three distances. Correlated features complicate permutation interpretation.

#### Provenance
`results/final/clean_bootstrap.csv`, `results/final/permutation_diagnostic.csv`, `results/validation/feature_correlations.csv`, `results/replication_analysis/effect_summary.csv`


### Experiment E05 — Distance geometry and layer depth

#### Research question
Do geometry or layer choice change performance?

#### Hypothesis
H7 predicts a Mahalanobis advantage. H8 anticipates different layer strengths for clean and corrupted data.

#### Protocol
Reuse trained CNNs, refit novelty and detectors with alternative geometry or layers.

#### Baselines
Euclidean stage 4 and shared output-only A.

#### Results
**Method:** retain stage-4 features and centroids; fit one Ledoit–Wolf covariance per CNN to true-class-centered CNN-training residuals. Use Cholesky solves for predicted-class Mahalanobis distance. Fit normalization on detector-train and refit B–D with the original detector recipe; reuse A. Freeze on clean validation before evaluating.

**Results:** clean B MLP AURC is 0.005112, worse than Euclidean B by +0.000157 (CI approximately [+0.000001, +0.000307]). Mahalanobis C−B is +0.000037, CI [−0.000070, +0.000148]: no recovered variation benefit. Mahalanobis B−A is also inconclusive. Its B improves over Euclidean B under noise 3/5, but worsens under JPEG 1/3/5 and blur 3 with intervals excluding zero. Geometry changes where novelty succeeds rather than universally improving it.

**Validity:** all extension comparisons are exploratory and unadjusted. A favorable change in C−B relative to Euclidean does not establish negative C−B within Mahalanobis. Original details are in the cluster’s `results/extensions_h7_h8/h7/summary.md`.

**Method:** spatially average stages 1/2/4 (64/128/512 dimensions), using Euclidean novelty at every depth and identical detector procedures. Verify logits, predictions and stage-4 features against original caches during early-feature extraction. Reuse stage 4; no CNN retraining.

**Results:** stage-1/stage-2 B MLP clean AURCs are 0.006055/0.005490 versus stage-4 0.004955. Differences are +0.001100 (CI [+0.000259, +0.002132]) and +0.000536 ([+0.000154, +0.001018]). Stage-4 B is better on clean data. Earlier B improves over stage-4 B under noise 3/5, while stage-1 B worsens under all blur/JPEG conditions. Stage-2 C is frequently worse; early representations are not generally superior shift monitors. For correct→correct noise-5 images, mean standardized novelty increases by 3.979/3.514/1.255 at stages 1/2/4: a stronger corruption response does not itself imply better error detection.

**Validity:** depth is confounded with dimension and spatial pooling; responses use stage-specific standardization. Results suggest task/condition dependence, not a universal layer rule. Extension reports record unchanged-file audits of 247 pre-existing files. Original details are in the cluster’s `results/extensions_h7_h8/h8/summary.md`.

#### Interpretation
Tradeoffs vary with corruption and feature representation.

#### Limitations
Layer, dimension, and pooling change together.

#### Provenance
`configs/extensions_h7_h8.json`, `src/run_extensions.py`, `results/replication_analysis/geometry_metrics.csv`, `results/replication_analysis/depth_metrics.csv`


### Experiment E06 — Frozen corruption transfer

#### Research question
Does clean-trained novelty help on CIFAR-10-C?

#### Hypothesis
H5 predicts useful transfer. The original protocol already identified a possible Gaussian-noise failure.

#### Protocol
Gaussian noise, motion blur, JPEG at severities 1/3/5. Report all conditions separately.

#### Baselines
Frozen A–D and output baselines.

#### Results
**Method:** evaluate unchanged CNNs, detectors, scalers and thresholds on CIFAR-10-C Gaussian noise, motion blur, and JPEG compression, each at severities 1/3/5. Report each condition separately.

| Corruption | B−A MLP AURC at severities 1 / 3 / 5 | Interpretation |
| --- | --- | --- |
| Gaussian noise | +0.001032 / +0.006791 / +0.002850 | Mean novelty hurts integrated ranking |
| Motion blur | −0.000995 / −0.004327 / −0.006499 | Favorable mean-novelty point estimates |
| JPEG | −0.001264 / −0.000409 / −0.003004 | Favorable mean-novelty point estimates |

Both detector families show these B−A directions. The original frozen shift analysis provided C−B intervals, and the later adaptation analysis supplies original B−A intervals for all examples. H5 therefore has mixed, condition-dependent evidence. C−B MLP improves under noise severity 3 (−0.004635, CI [−0.005911, −0.003439]) and 5 (−0.002670, CI [−0.004127, −0.001318]), but worsens under mild noise and all blur/JPEG conditions. Even at noise 3/5, C does not beat A on integrated AURC. This secondary exception does not rescue clean H1.

**Deployment:** clean-validation 90%-coverage thresholds do not retain 90% coverage under shift. At noise severity 5, B accepts 46.60% of images with 68.80% accepted error rate. Ranking gains and threshold reliability must be reported separately. Pooled C−B can conceal opposite per-condition directions. Exploratory shift intervals (`results/exploratory/existing_shift_bootstrap.csv`), frozen thresholds (`results/exploratory/frozen_threshold_metrics.csv`), matched coverage (`results/exploratory/matched_coverage_errors.csv`).

**Method:** reuse cached features/scores in fixed confidence bins [0,.5,.7,.8,.9,.95,1], and pair each clean image with its corrupted version. Compare correct→correct, correct→wrong, wrong→wrong and wrong→correct transitions; retain unchanged-prediction checks. Report matched-coverage counts separately from frozen-threshold behavior.

**Results:** mean novelty is higher for errors in every confidence bin. At confidence ≥0.95, 8,481 correct and 92 wrong predictions have median novelty −0.402 and +0.745; novelty-only AUROC is 0.878. Variation AUROC is below 0.5 in every lower-confidence bin and 0.681 in the highest. Correct→correct novelty rises in all nine corruptions. Under noise 3/5, its mean increase is +1.280/+1.255, close to +1.495/+1.501 for new errors. Mean-novelty AUROC falls to 0.640/0.633, compared with 0.784 for blur 5 and 0.827 for JPEG 5.

**Validity:** confidence varies within bins; this is not exact confidence matching or proof of conditional independence. Correct images also become atypical under blur/JPEG, where B still helps, so rising correct-image novelty alone is an incomplete failure explanation. Prediction changes switch the reference centroid; transition differences are not causal effects. These analyses do not separate lost novelty discrimination from detector-transfer failure. Confidence bins (`results/exploratory/confidence_novelty.csv`), paired changes (`results/exploratory/paired_novelty_changes.csv`), novelty discrimination (`results/exploratory/novelty_discrimination.csv`).

#### Interpretation
Integrated ranking and threshold reliability answer separate questions.

#### Limitations
Same source images under corruption. Diagnostic transitions do not identify a mechanism.

#### Provenance
`results/final/shift_table.csv`, `results/final/shift_bootstrap.csv`, `results/replication_analysis/baseline_metrics.csv`, `results/replication_analysis/threshold_metrics.csv`, `src/exploratory_analysis.py`


### Experiment E07 — Gaussian-noise adaptation

#### Research question
Can noise exposure recover incremental mean novelty benefit?

#### Hypothesis
The protocol requires adapted B to beat adapted A in the condition.

#### Protocol
Fit A/B on equally weighted clean and noise 1/3/5 source versions, then compare four fixed scores.

#### Baselines
Original and adapted A/B, within LR and MLP.

#### Results
A/B detectors were refit on equally weighted clean and Gaussian noise 1/3/5 versions of detector-training sources. Corresponding validation versions selected MLP checkpoints and seeds by equal-weight mean per-condition AURC. The CNNs, centroids, clean novelty normalization, and evaluation predictions stayed fixed. Feature scalers used the training mixture. Clean-validation thresholds were frozen before evaluation.

| Gaussian noise | Clean-trained MLP B−A | Adapted MLP B−A [95% paired CI] | Additional errors caught by adapted B at 90% coverage |
| --- | ---: | ---: | ---: |
| Severity 1 | +0.001032 | +0.002873 [+0.001745, +0.004122] | −51 |
| Severity 3 | +0.006791 | −0.014348 [−0.017326, −0.011344] | +65 |
| Severity 5 | +0.002850 | −0.009998 [−0.013088, −0.006982] | +50 |

At noise 3/5, the change in B−A (Gamma) was −0.021140/−0.012848, with both intervals below zero. Adapted B also had lower absolute AURC than clean-trained B in those conditions. Adapted LR B−A remained positive for all noise severities. Adapted MLP B−A was positive on clean and all six blur/JPEG conditions in this ensemble. At noise 5, adapted B’s frozen threshold targeting 90% clean-validation coverage kept only 34.80% of examples, with 62.21% error among those accepted. Adaptation analysis (`results/adaptation/analysis/ANALYSIS.md`), paired intervals (`results/adaptation/bootstrap.csv`), protocol (`configs/adaptation.json`).

#### Interpretation
Moderate/severe noise recovery is MLP- and condition-specific and repeats across the ten new ensembles.

#### Limitations
Previously inspected test images. Adaptation changes sample exposure, scaler fitting and selection.

#### Provenance
`configs/adaptation.json`, `src/adaptation.py`, `results/adaptation/metrics.csv`, `results/adaptation/bootstrap.csv`, `results/adaptation/threshold_metrics.csv`, `results/replication_analysis/adaptation_metrics.csv`


### Experiment E08 — Three-member mean versus one-member novelty

#### Research question
Does aggregation outperform a validation-selected single novelty feature?

#### Hypothesis
Protocol defined a worthwhile gain of five fewer accepted errors per 10,000 images.

#### Protocol
Refit equal-dimensional MLPs across the ten ensembles. Select the single arm among three member candidates and seeds using validation.

#### Baselines
Single distance + outputs, mean distance + outputs, outputs alone, raw ensemble margin.

#### Results
Full clean set, mean minus single ΔAURC = −0.00025503, 95% CI [−0.00034165, −0.00016686]. At 90% coverage mean minus single accepted errors = −6.9 [−9.7, −4.3], favorable in 10/10. Mean minus raw margin accepted errors = −8.9 [−12.7, −5.2].

#### Interpretation
Aggregation helps on this comparison. Its upper accepted-error bound of −4.3 leaves the prespecified five-error compute gate unresolved.

#### Limitations
Both models retain ensemble output features. The experiment compares the novelty feature, with a larger candidate search for the single arm.

#### Provenance
`MEMBER_SWAP.md`, `src/member_swap.py`, `results/member_swap/summary.csv`, `results/member_swap/all_pairs.csv`


### E09 status — Second dataset

No completed second-dataset experiment is documented in the project evidence checked for this packet. CIFAR-10-C uses corruptions of CIFAR-10 test sources.

### Experiment E10 — Per-member logit follow-up

#### Research question
Does novelty add value over richer output features?

#### Hypothesis
The follow-up compute gate requires favorable clean full-set dispersion AURC and at least five fewer errors per 10,000 at 90% coverage.

#### Protocol
Start from 30 member logits plus four summaries and add mean, max and then population SD. Evaluate clean/noise and agreement subsets.

#### Baselines
Rich outputs with and without novelty additions.

#### Results
Exploratory evaluation on previously inspected CIFAR-10/CIFAR-10-C images. Intervals resample the ten paired ensembles conditional on the shared images and splits. The original ensemble is shown separately in the per-ensemble CSV.

| Training | Test | Subset | Mean total errors | ΔAURC × 1,000 (95% CI) | Δerrors at 90% (95% CI) | AURC wins |
|---|---|---|---:|---:|---:|---:|
| clean_trained | clean | all | 519.3 | -0.031 [-0.177, +0.146] | -3.5 [-7.5, +0.5] | 6/10 |
| clean_trained | clean | confident_unanimous | 122.2 | -0.021 [-0.182, +0.168] | +1.5 [-1.1, +4.1] | 5/10 |
| clean_trained | gaussian_noise_1 | all | 1913.0 | +0.091 [-0.608, +0.764] | -7.0 [-23.8, +8.6] | 4/10 |
| clean_trained | gaussian_noise_1 | confident_unanimous | 386.0 | +0.616 [-0.103, +1.357] | -10.6 [-15.8, -4.6] | 4/10 |
| clean_trained | gaussian_noise_3 | all | 6176.1 | +0.406 [-3.732, +4.568] | -19.6 [-49.6, +5.0] | 4/10 |
| clean_trained | gaussian_noise_3 | confident_unanimous | 2009.6 | +8.544 [+1.251, +14.882] | -25.4 [-39.8, -10.5] | 1/10 |
| clean_trained | gaussian_noise_5 | all | 7469.4 | +2.286 [-1.434, +5.731] | -8.8 [-32.1, +11.3] | 3/10 |
| clean_trained | gaussian_noise_5 | confident_unanimous | 2499.4 | +10.292 [+2.921, +16.939] | -11.5 [-22.9, -0.1] | 1/10 |
| noise_adapted | clean | all | 519.3 | +0.123 [-0.121, +0.390] | -1.5 [-5.8, +3.2] | 3/10 |
| noise_adapted | clean | confident_unanimous | 122.2 | +0.054 [-0.185, +0.288] | +0.6 [-2.0, +3.4] | 4/10 |
| noise_adapted | gaussian_noise_1 | all | 1913.0 | +0.269 [-0.026, +0.525] | +3.6 [-3.8, +10.8] | 2/10 |
| noise_adapted | gaussian_noise_1 | confident_unanimous | 386.0 | +0.186 [-0.010, +0.390] | -0.8 [-4.7, +3.2] | 4/10 |
| noise_adapted | gaussian_noise_3 | all | 6176.1 | -0.388 [-0.806, -0.030] | +0.5 [-0.5, +1.6] | 6/10 |
| noise_adapted | gaussian_noise_3 | confident_unanimous | 2009.6 | -0.042 [-0.426, +0.339] | -0.8 [-2.0, +0.3] | 5/10 |
| noise_adapted | gaussian_noise_5 | all | 7469.4 | +0.163 [-0.293, +0.642] | -0.3 [-1.5, +0.9] | 4/10 |
| noise_adapted | gaussian_noise_5 | confident_unanimous | 2499.4 | +0.682 [-0.094, +1.561] | +0.2 [-0.8, +1.2] | 4/10 |

The compute criterion uses the clean-trained, clean-test, full-set std contrast. Advance to an independent setting if the AURC interval is below zero and the mean accepted-error reduction at 90% coverage is at least five per 10,000 images.

Compute criterion met **false**.

#### Interpretation
Clean full-set dispersion contrast did not satisfy the gate.

#### Limitations
This is exploratory and uses a different feature order from H1.

#### Provenance
`LOGIT_ABLATION.md`, `src/logit_ablation.py`, `results/logit_ablation/summary.csv`, `results/logit_ablation/per_ensemble_changes.csv`


### Experiment E11 — Cost and qualitative failure cases

#### Research question
What does the pipeline cost, and where does it fail?

#### Hypothesis
The original protocol calls for measurement and examples in both directions.

#### Protocol
Time synchronized inference on RTX A4500, and inspect fixed-source-ID galleries.

#### Baselines
Single CNN, ensemble logits, features and detector.

#### Results
**Method:** RTX A4500, synchronized CUDA, five warmups and 30 timing repeats, batch sizes 1/128; exclude disk I/O and preprocessing. Compare single CNN, ensemble, feature extraction and detectors. Inspect fixed-source-ID galleries in both directions.

**Results:** batch-1 median latency is 1.95 ms for one CNN, 5.83 ms for ensemble logits, and 7.45 ms for ensemble features plus selected C MLP; the latter is approximately 3.8× single-CNN latency. At batch 128 it is 0.250 ms/image versus 0.079 for one CNN. Penultimate features require no additional CNN pass. Clean example 1492 is an incorrect truck→automobile prediction caught by C but accepted by B; examples 6709/9218 are incorrect cat→dog predictions caught by B but accepted by C.

**Validity:** timing is hardware/implementation specific; gallery catches use frozen thresholds with potentially unequal actual coverage. They neither establish equal-coverage superiority nor explain a causal mechanism. Original latency and failure analysis are in the cluster’s `results/final/latency.csv` and `results/final/summary.md`.

#### Interpretation
Deployment overhead depends on the full ensemble and operating point.

#### Limitations
Latency is hardware-specific and gallery cases are descriptive.

#### Provenance
`results/final/latency.csv`, `results/final/failure_conditions.csv`, `results/final/discordant_error_counts.csv`, `results/replication_analysis/latency.csv`


### Experiment E12 — Raw margin follow-up

#### Research question
How does novelty compare with a strong single-score ranking?

#### Hypothesis
Exploratory benchmark after the original experiments.

#### Protocol
Compare saved rankings and validation-selected refits. Consult per-arm CSVs for model definitions and matched examples.

#### Baselines
Raw ensemble margin and alternative output/novelty arms.

#### Results
Cached selected B versus raw margin: full clean mean ΔAURC −0.00012209 and Δ accepted errors at 90% −7.1 [−11.1, −3.0]. Confident-unanimous Δ accepted errors −1.8 [−2.9, −0.6].

#### Interpretation
B can improve matched-coverage error counts against raw margin in these comparisons.

#### Limitations
Comparisons reuse inspected images. Distinguish B variants across follow-up tables.

#### Provenance
`src/margin_followup.py`, `results/margin_followup/cached_summary.csv`, `results/margin_followup/screen_summary.csv`, `results/margin_followup/members_summary.csv`


### Numerical evidence tables

AURC, AUROC, risk, and coverage are fractions. Count columns are images. For interval tables, differences follow the stated arm order.


#### Original clean and nonlinearity intervals

Artifact: `results/final/clean_bootstrap.csv`. Floating-point values are rounded to seven significant digits.

| family | comparison | delta_aurc | ci_low | ci_high | resamples |
| --- | --- | --- | --- | --- | --- |
| lr | B_minus_A | -0.0004432851 | -0.001032042 | -5.707869e-06 | 2000 |
| lr | C_minus_B | 1.799011e-05 | -7.040574e-05 | 9.220665e-05 | 2000 |
| lr | D_minus_C | -4.433816e-06 | -2.233769e-05 | 1.457915e-05 | 2000 |
| mlp_selected | B_minus_A | -0.0004802136 | -0.001019323 | -7.568007e-05 | 2000 |
| mlp_selected | C_minus_B | 0.0002052719 | 8.696793e-05 | 0.0003528374 | 2000 |
| mlp_selected | D_minus_C | -0.0001419158 | -0.0003970979 | 4.26582e-05 | 2000 |
| A | MLP_minus_LR | -2.478375e-05 | -7.140974e-05 | 2.020137e-05 | 2000 |
| B | MLP_minus_LR | -6.17122e-05 | -0.0001262654 | 1.799104e-07 | 2000 |
| C | MLP_minus_LR | 0.0001255696 | -6.102304e-05 | 0.0003515733 | 2000 |
| D | MLP_minus_LR | -1.191247e-05 | -0.0001144627 | 8.704835e-05 | 2000 |

#### Original unanimous and confident-unanimous results

Artifact: `results/final/agreement_table.csv`. Floating-point values are rounded to seven significant digits.

| condition | subset | detector | count | errors | aurc | auroc | risk80 | risk90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | unanimous | A_lr | 9274 | 224 | 0.003166744 | 0.9087623 | 0.003504043 | 0.008386247 |
| clean | unanimous | A_mlp_selected | 9274 | 224 | 0.003151519 | 0.9091604 | 0.003504043 | 0.00850605 |
| clean | unanimous | B_lr | 9274 | 224 | 0.002729732 | 0.914632 | 0.003504043 | 0.00814664 |
| clean | unanimous | B_mlp_selected | 9274 | 224 | 0.002675532 | 0.9166441 | 0.003504043 | 0.00814664 |
| clean | unanimous | C_lr | 9274 | 224 | 0.002758112 | 0.9134141 | 0.003638814 | 0.008386247 |
| clean | unanimous | C_mlp_selected | 9274 | 224 | 0.002729441 | 0.915217 | 0.003504043 | 0.008865461 |
| clean | unanimous | D_lr | 9274 | 224 | 0.002759961 | 0.9133169 | 0.003504043 | 0.00850605 |
| clean | unanimous | D_mlp_selected | 9274 | 224 | 0.002724728 | 0.9148051 | 0.003369272 | 0.007787229 |
| clean | confident_unanimous | A_lr | 8850 | 131 | 0.002434519 | 0.8857606 | 0.002966102 | 0.006151915 |
| clean | confident_unanimous | A_mlp_selected | 8850 | 131 | 0.002427772 | 0.8858245 | 0.002966102 | 0.006151915 |
| clean | confident_unanimous | B_lr | 8850 | 131 | 0.001989085 | 0.8952923 | 0.003389831 | 0.005649718 |
| clean | confident_unanimous | B_mlp_selected | 8850 | 131 | 0.00194711 | 0.8978497 | 0.003107345 | 0.005649718 |
| clean | confident_unanimous | C_lr | 8850 | 131 | 0.002008161 | 0.8938792 | 0.003107345 | 0.005398619 |
| clean | confident_unanimous | C_mlp_selected | 8850 | 131 | 0.001992037 | 0.8961118 | 0.002824859 | 0.00527307 |
| clean | confident_unanimous | D_lr | 8850 | 131 | 0.002009684 | 0.8937435 | 0.003107345 | 0.005775267 |
| clean | confident_unanimous | D_mlp_selected | 8850 | 131 | 0.001997481 | 0.8946733 | 0.003107345 | 0.006151915 |

#### Original frozen transfer, all nine conditions

Artifact: `results/final/shift_table.csv`. Floating-point values are rounded to seven significant digits.

| condition | subset | detector | count | errors | aurc | auroc | risk80 | risk90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gaussian_noise_1 | all | A_lr | 10000 | 1953 | 0.0514093 | 0.8636025 | 0.1035 | 0.1488889 |
| gaussian_noise_1 | all | A_mlp_selected | 10000 | 1953 | 0.05115126 | 0.8649351 | 0.1045 | 0.1477778 |
| gaussian_noise_1 | all | B_lr | 10000 | 1953 | 0.05340269 | 0.8588898 | 0.106625 | 0.1484444 |
| gaussian_noise_1 | all | B_mlp_selected | 10000 | 1953 | 0.05218319 | 0.8635485 | 0.105375 | 0.1471111 |
| gaussian_noise_1 | all | C_lr | 10000 | 1953 | 0.05322784 | 0.8589494 | 0.10725 | 0.1483333 |
| gaussian_noise_1 | all | C_mlp_selected | 10000 | 1953 | 0.053182 | 0.8589696 | 0.107 | 0.1495556 |
| gaussian_noise_1 | all | D_lr | 10000 | 1953 | 0.05327116 | 0.8588634 | 0.107875 | 0.1482222 |
| gaussian_noise_1 | all | D_mlp_selected | 10000 | 1953 | 0.0520986 | 0.8634225 | 0.105625 | 0.1486667 |
| gaussian_noise_3 | all | A_lr | 10000 | 6269 | 0.4666708 | 0.6594076 | 0.60025 | 0.6137778 |
| gaussian_noise_3 | all | A_mlp_selected | 10000 | 6269 | 0.466479 | 0.6607678 | 0.596125 | 0.6122222 |
| gaussian_noise_3 | all | B_lr | 10000 | 6269 | 0.4783296 | 0.6432411 | 0.6035 | 0.6182222 |
| gaussian_noise_3 | all | B_mlp_selected | 10000 | 6269 | 0.4732703 | 0.6522975 | 0.601125 | 0.6145556 |
| gaussian_noise_3 | all | C_lr | 10000 | 6269 | 0.4787245 | 0.6427051 | 0.60625 | 0.6172222 |
| gaussian_noise_3 | all | C_mlp_selected | 10000 | 6269 | 0.468635 | 0.6617088 | 0.595 | 0.6116667 |
| gaussian_noise_3 | all | D_lr | 10000 | 6269 | 0.4787764 | 0.6428918 | 0.60475 | 0.6172222 |
| gaussian_noise_3 | all | D_mlp_selected | 10000 | 6269 | 0.471372 | 0.6582253 | 0.5985 | 0.6122222 |
| gaussian_noise_5 | all | A_lr | 10000 | 7619 | 0.630645 | 0.6514598 | 0.742875 | 0.7537778 |
| gaussian_noise_5 | all | A_mlp_selected | 10000 | 7619 | 0.6313069 | 0.6491543 | 0.744375 | 0.7551111 |
| gaussian_noise_5 | all | B_lr | 10000 | 7619 | 0.6376606 | 0.6378608 | 0.747875 | 0.7567778 |
| gaussian_noise_5 | all | B_mlp_selected | 10000 | 7619 | 0.634157 | 0.6449792 | 0.746625 | 0.7565556 |
| gaussian_noise_5 | all | C_lr | 10000 | 7619 | 0.637569 | 0.636989 | 0.747875 | 0.7562222 |
| gaussian_noise_5 | all | C_mlp_selected | 10000 | 7619 | 0.6314869 | 0.6541989 | 0.74275 | 0.7527778 |
| gaussian_noise_5 | all | D_lr | 10000 | 7619 | 0.6374937 | 0.6373202 | 0.74775 | 0.7555556 |
| gaussian_noise_5 | all | D_mlp_selected | 10000 | 7619 | 0.6319214 | 0.6507921 | 0.742875 | 0.7555556 |
| jpeg_compression_1 | all | A_lr | 10000 | 1197 | 0.02458039 | 0.8887803 | 0.04175 | 0.072 |
| jpeg_compression_1 | all | A_mlp_selected | 10000 | 1197 | 0.02458697 | 0.8886405 | 0.040875 | 0.07244444 |
| jpeg_compression_1 | all | B_lr | 10000 | 1197 | 0.02349294 | 0.8904476 | 0.04075 | 0.07277778 |
| jpeg_compression_1 | all | B_mlp_selected | 10000 | 1197 | 0.02332251 | 0.891534 | 0.04075 | 0.07244444 |
| jpeg_compression_1 | all | C_lr | 10000 | 1197 | 0.02362818 | 0.8897244 | 0.041 | 0.07311111 |
| jpeg_compression_1 | all | C_mlp_selected | 10000 | 1197 | 0.02397944 | 0.88697 | 0.0435 | 0.07455556 |
| jpeg_compression_1 | all | D_lr | 10000 | 1197 | 0.02364479 | 0.8896684 | 0.0405 | 0.07344444 |
| jpeg_compression_1 | all | D_mlp_selected | 10000 | 1197 | 0.02342877 | 0.8916697 | 0.040125 | 0.073 |
| jpeg_compression_3 | all | A_lr | 10000 | 1855 | 0.05192591 | 0.8476365 | 0.102125 | 0.1425556 |
| jpeg_compression_3 | all | A_mlp_selected | 10000 | 1855 | 0.05167983 | 0.8490831 | 0.103125 | 0.1422222 |
| jpeg_compression_3 | all | B_lr | 10000 | 1855 | 0.0514832 | 0.850914 | 0.10125 | 0.1406667 |
| jpeg_compression_3 | all | B_mlp_selected | 10000 | 1855 | 0.05127065 | 0.8518653 | 0.10075 | 0.1401111 |
| jpeg_compression_3 | all | C_lr | 10000 | 1855 | 0.05176726 | 0.8499116 | 0.103125 | 0.1406667 |
| jpeg_compression_3 | all | C_mlp_selected | 10000 | 1855 | 0.05262529 | 0.8453332 | 0.107625 | 0.1425556 |
| jpeg_compression_3 | all | D_lr | 10000 | 1855 | 0.05178828 | 0.850094 | 0.10275 | 0.1407778 |
| jpeg_compression_3 | all | D_mlp_selected | 10000 | 1855 | 0.05175834 | 0.8501492 | 0.10225 | 0.1406667 |
| jpeg_compression_5 | all | A_lr | 10000 | 2471 | 0.08896138 | 0.8213354 | 0.16125 | 0.2043333 |
| jpeg_compression_5 | all | A_mlp_selected | 10000 | 2471 | 0.08804871 | 0.8252576 | 0.1585 | 0.2014444 |
| jpeg_compression_5 | all | B_lr | 10000 | 2471 | 0.08570424 | 0.8277309 | 0.157 | 0.1997778 |
| jpeg_compression_5 | all | B_mlp_selected | 10000 | 2471 | 0.08504427 | 0.8297708 | 0.156125 | 0.1991111 |
| jpeg_compression_5 | all | C_lr | 10000 | 2471 | 0.08608476 | 0.8263164 | 0.158625 | 0.1993333 |
| jpeg_compression_5 | all | C_mlp_selected | 10000 | 2471 | 0.0875397 | 0.8202567 | 0.16275 | 0.2043333 |
| jpeg_compression_5 | all | D_lr | 10000 | 2471 | 0.08615034 | 0.8261284 | 0.157875 | 0.1991111 |
| jpeg_compression_5 | all | D_mlp_selected | 10000 | 2471 | 0.08596712 | 0.8261572 | 0.160125 | 0.2005556 |
| motion_blur_1 | all | A_lr | 10000 | 929 | 0.01509615 | 0.9030489 | 0.026875 | 0.04988889 |
| motion_blur_1 | all | A_mlp_selected | 10000 | 929 | 0.01480546 | 0.9061203 | 0.027 | 0.04866667 |
| motion_blur_1 | all | B_lr | 10000 | 929 | 0.01389762 | 0.9108948 | 0.027125 | 0.04766667 |
| motion_blur_1 | all | B_mlp_selected | 10000 | 929 | 0.01381018 | 0.9116904 | 0.027 | 0.04755556 |
| motion_blur_1 | all | C_lr | 10000 | 929 | 0.01394514 | 0.9106773 | 0.02625 | 0.04611111 |
| motion_blur_1 | all | C_mlp_selected | 10000 | 929 | 0.01461776 | 0.9036131 | 0.027 | 0.05166667 |
| motion_blur_1 | all | D_lr | 10000 | 929 | 0.0139674 | 0.9104815 | 0.02675 | 0.04644444 |
| motion_blur_1 | all | D_mlp_selected | 10000 | 929 | 0.01423248 | 0.9079802 | 0.027625 | 0.04988889 |
| motion_blur_3 | all | A_lr | 10000 | 2511 | 0.09119561 | 0.8145833 | 0.1695 | 0.2108889 |
| motion_blur_3 | all | A_mlp_selected | 10000 | 2511 | 0.09044579 | 0.8175657 | 0.167625 | 0.2082222 |
| motion_blur_3 | all | B_lr | 10000 | 2511 | 0.0852518 | 0.8276523 | 0.165125 | 0.2053333 |
| motion_blur_3 | all | B_mlp_selected | 10000 | 2511 | 0.08611862 | 0.8248573 | 0.167 | 0.2066667 |
| motion_blur_3 | all | C_lr | 10000 | 2511 | 0.08603932 | 0.8249047 | 0.16575 | 0.2087778 |
| motion_blur_3 | all | C_mlp_selected | 10000 | 2511 | 0.08810176 | 0.8181721 | 0.171625 | 0.2094444 |
| motion_blur_3 | all | D_lr | 10000 | 2511 | 0.08624834 | 0.8241524 | 0.166125 | 0.2084444 |
| motion_blur_3 | all | D_mlp_selected | 10000 | 2511 | 0.08752199 | 0.8198452 | 0.167375 | 0.2101111 |
| motion_blur_5 | all | A_lr | 10000 | 3412 | 0.1624918 | 0.7690888 | 0.268625 | 0.3055556 |
| motion_blur_5 | all | A_mlp_selected | 10000 | 3412 | 0.1616901 | 0.771274 | 0.268875 | 0.3032222 |
| motion_blur_5 | all | B_lr | 10000 | 3412 | 0.1535526 | 0.7827659 | 0.2655 | 0.3011111 |
| motion_blur_5 | all | B_mlp_selected | 10000 | 3412 | 0.1551911 | 0.7789758 | 0.268 | 0.3014444 |
| motion_blur_5 | all | C_lr | 10000 | 3412 | 0.1550507 | 0.7790979 | 0.266875 | 0.3032222 |
| motion_blur_5 | all | C_mlp_selected | 10000 | 3412 | 0.1572641 | 0.7739554 | 0.269 | 0.3041111 |
| motion_blur_5 | all | D_lr | 10000 | 3412 | 0.1552444 | 0.7785373 | 0.2675 | 0.3034444 |
| motion_blur_5 | all | D_mlp_selected | 10000 | 3412 | 0.1568475 | 0.7746066 | 0.26975 | 0.303 |

#### Original Gaussian-noise adaptation, all ten conditions

Artifact: `results/adaptation/metrics.csv`. Floating-point values are rounded to seven significant digits.

| condition | detector | errors | aurc | auroc | accepted_errors80 | accepted_errors90 | risk80 | risk90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | original_A_lr | 523 | 0.005459777 | 0.9359092 | 50 | 149 | 0.00625 | 0.01655556 |
| clean | original_A_mlp_selected | 523 | 0.005434993 | 0.9362837 | 50 | 149 | 0.00625 | 0.01655556 |
| clean | original_B_lr | 523 | 0.005016492 | 0.9390284 | 46 | 143 | 0.00575 | 0.01588889 |
| clean | original_B_mlp_selected | 523 | 0.00495478 | 0.9400689 | 48 | 140 | 0.006 | 0.01555556 |
| clean | adapted_A_lr | 523 | 0.005769411 | 0.9300674 | 50 | 157 | 0.00625 | 0.01744444 |
| clean | adapted_A_mlp_selected | 523 | 0.005521629 | 0.9349898 | 53 | 152 | 0.006625 | 0.01688889 |
| clean | adapted_B_lr | 523 | 0.005227846 | 0.9349374 | 46 | 151 | 0.00575 | 0.01677778 |
| clean | adapted_B_mlp_selected | 523 | 0.006252898 | 0.9189585 | 69 | 187 | 0.008625 | 0.02077778 |
| gaussian_noise_1 | original_A_lr | 1953 | 0.0514093 | 0.8636025 | 828 | 1340 | 0.1035 | 0.1488889 |
| gaussian_noise_1 | original_A_mlp_selected | 1953 | 0.05115126 | 0.8649351 | 836 | 1330 | 0.1045 | 0.1477778 |
| gaussian_noise_1 | original_B_lr | 1953 | 0.05340269 | 0.8588898 | 853 | 1336 | 0.106625 | 0.1484444 |
| gaussian_noise_1 | original_B_mlp_selected | 1953 | 0.05218319 | 0.8635485 | 843 | 1324 | 0.105375 | 0.1471111 |
| gaussian_noise_1 | adapted_A_lr | 1953 | 0.05436828 | 0.8488012 | 948 | 1386 | 0.1185 | 0.154 |
| gaussian_noise_1 | adapted_A_mlp_selected | 1953 | 0.05156522 | 0.8626295 | 850 | 1349 | 0.10625 | 0.1498889 |
| gaussian_noise_1 | adapted_B_lr | 1953 | 0.05569416 | 0.8463148 | 939 | 1407 | 0.117375 | 0.1563333 |
| gaussian_noise_1 | adapted_B_mlp_selected | 1953 | 0.05443822 | 0.8511951 | 897 | 1400 | 0.112125 | 0.1555556 |
| gaussian_noise_3 | original_A_lr | 6269 | 0.4666708 | 0.6594076 | 4802 | 5524 | 0.60025 | 0.6137778 |
| gaussian_noise_3 | original_A_mlp_selected | 6269 | 0.466479 | 0.6607678 | 4769 | 5510 | 0.596125 | 0.6122222 |
| gaussian_noise_3 | original_B_lr | 6269 | 0.4783296 | 0.6432411 | 4828 | 5564 | 0.6035 | 0.6182222 |
| gaussian_noise_3 | original_B_mlp_selected | 6269 | 0.4732703 | 0.6522975 | 4809 | 5531 | 0.601125 | 0.6145556 |
| gaussian_noise_3 | adapted_A_lr | 6269 | 0.4672274 | 0.6576087 | 4810 | 5535 | 0.60125 | 0.615 |
| gaussian_noise_3 | adapted_A_mlp_selected | 6269 | 0.4641975 | 0.6614751 | 4818 | 5530 | 0.60225 | 0.6144444 |
| gaussian_noise_3 | adapted_B_lr | 6269 | 0.4789058 | 0.6387979 | 4868 | 5569 | 0.6085 | 0.6187778 |
| gaussian_noise_3 | adapted_B_mlp_selected | 6269 | 0.449849 | 0.6910942 | 4708 | 5465 | 0.5885 | 0.6072222 |
| gaussian_noise_5 | original_A_lr | 7619 | 0.630645 | 0.6514598 | 5943 | 6784 | 0.742875 | 0.7537778 |
| gaussian_noise_5 | original_A_mlp_selected | 7619 | 0.6313069 | 0.6491543 | 5955 | 6796 | 0.744375 | 0.7551111 |
| gaussian_noise_5 | original_B_lr | 7619 | 0.6376606 | 0.6378608 | 5983 | 6811 | 0.747875 | 0.7567778 |
| gaussian_noise_5 | original_B_mlp_selected | 7619 | 0.634157 | 0.6449792 | 5973 | 6809 | 0.746625 | 0.7565556 |
| gaussian_noise_5 | adapted_A_lr | 7619 | 0.6308111 | 0.6554478 | 5932 | 6766 | 0.7415 | 0.7517778 |
| gaussian_noise_5 | adapted_A_mlp_selected | 7619 | 0.6255399 | 0.65963 | 5951 | 6794 | 0.743875 | 0.7548889 |
| gaussian_noise_5 | adapted_B_lr | 7619 | 0.6365916 | 0.6398378 | 5974 | 6793 | 0.74675 | 0.7547778 |
| gaussian_noise_5 | adapted_B_mlp_selected | 7619 | 0.615542 | 0.6837724 | 5879 | 6744 | 0.734875 | 0.7493333 |
| motion_blur_1 | original_A_lr | 929 | 0.01509615 | 0.9030489 | 215 | 449 | 0.026875 | 0.04988889 |
| motion_blur_1 | original_A_mlp_selected | 929 | 0.01480546 | 0.9061203 | 216 | 438 | 0.027 | 0.04866667 |
| motion_blur_1 | original_B_lr | 929 | 0.01389762 | 0.9108948 | 217 | 429 | 0.027125 | 0.04766667 |
| motion_blur_1 | original_B_mlp_selected | 929 | 0.01381018 | 0.9116904 | 216 | 428 | 0.027 | 0.04755556 |
| motion_blur_1 | adapted_A_lr | 929 | 0.0161796 | 0.8915884 | 225 | 526 | 0.028125 | 0.05844444 |
| motion_blur_1 | adapted_A_mlp_selected | 929 | 0.01512252 | 0.903168 | 213 | 467 | 0.026625 | 0.05188889 |
| motion_blur_1 | adapted_B_lr | 929 | 0.01471684 | 0.901971 | 211 | 485 | 0.026375 | 0.05388889 |
| motion_blur_1 | adapted_B_mlp_selected | 929 | 0.01759895 | 0.87699 | 259 | 555 | 0.032375 | 0.06166667 |
| motion_blur_3 | original_A_lr | 2511 | 0.09119561 | 0.8145833 | 1356 | 1898 | 0.1695 | 0.2108889 |
| motion_blur_3 | original_A_mlp_selected | 2511 | 0.09044579 | 0.8175657 | 1341 | 1874 | 0.167625 | 0.2082222 |
| motion_blur_3 | original_B_lr | 2511 | 0.0852518 | 0.8276523 | 1321 | 1848 | 0.165125 | 0.2053333 |
| motion_blur_3 | original_B_mlp_selected | 2511 | 0.08611862 | 0.8248573 | 1336 | 1860 | 0.167 | 0.2066667 |
| motion_blur_3 | adapted_A_lr | 2511 | 0.09432859 | 0.8020286 | 1450 | 1956 | 0.18125 | 0.2173333 |
| motion_blur_3 | adapted_A_mlp_selected | 2511 | 0.09140437 | 0.8140717 | 1366 | 1904 | 0.17075 | 0.2115556 |
| motion_blur_3 | adapted_B_lr | 2511 | 0.08790223 | 0.8168848 | 1392 | 1915 | 0.174 | 0.2127778 |
| motion_blur_3 | adapted_B_mlp_selected | 2511 | 0.1021981 | 0.7769784 | 1508 | 2015 | 0.1885 | 0.2238889 |
| motion_blur_5 | original_A_lr | 3412 | 0.1624918 | 0.7690888 | 2149 | 2750 | 0.268625 | 0.3055556 |
| motion_blur_5 | original_A_mlp_selected | 3412 | 0.1616901 | 0.771274 | 2151 | 2729 | 0.268875 | 0.3032222 |
| motion_blur_5 | original_B_lr | 3412 | 0.1535526 | 0.7827659 | 2124 | 2710 | 0.2655 | 0.3011111 |
| motion_blur_5 | original_B_mlp_selected | 3412 | 0.1551911 | 0.7789758 | 2144 | 2713 | 0.268 | 0.3014444 |
| motion_blur_5 | adapted_A_lr | 3412 | 0.1671451 | 0.7576744 | 2208 | 2774 | 0.276 | 0.3082222 |
| motion_blur_5 | adapted_A_mlp_selected | 3412 | 0.1634176 | 0.7661265 | 2173 | 2775 | 0.271625 | 0.3083333 |
| motion_blur_5 | adapted_B_lr | 3412 | 0.157087 | 0.7722824 | 2158 | 2757 | 0.26975 | 0.3063333 |
| motion_blur_5 | adapted_B_mlp_selected | 3412 | 0.1797825 | 0.7289016 | 2309 | 2888 | 0.288625 | 0.3208889 |
| jpeg_compression_1 | original_A_lr | 1197 | 0.02458039 | 0.8887803 | 334 | 648 | 0.04175 | 0.072 |
| jpeg_compression_1 | original_A_mlp_selected | 1197 | 0.02458697 | 0.8886405 | 327 | 652 | 0.040875 | 0.07244444 |
| jpeg_compression_1 | original_B_lr | 1197 | 0.02349294 | 0.8904476 | 326 | 655 | 0.04075 | 0.07277778 |
| jpeg_compression_1 | original_B_mlp_selected | 1197 | 0.02332251 | 0.891534 | 326 | 652 | 0.04075 | 0.07244444 |
| jpeg_compression_1 | adapted_A_lr | 1197 | 0.02672018 | 0.8783075 | 362 | 731 | 0.04525 | 0.08122222 |
| jpeg_compression_1 | adapted_A_mlp_selected | 1197 | 0.02496346 | 0.8859464 | 334 | 676 | 0.04175 | 0.07511111 |
| jpeg_compression_1 | adapted_B_lr | 1197 | 0.02438636 | 0.8828803 | 347 | 714 | 0.043375 | 0.07933333 |
| jpeg_compression_1 | adapted_B_mlp_selected | 1197 | 0.02669627 | 0.8685254 | 391 | 740 | 0.048875 | 0.08222222 |
| jpeg_compression_3 | original_A_lr | 1855 | 0.05192591 | 0.8476365 | 817 | 1283 | 0.102125 | 0.1425556 |
| jpeg_compression_3 | original_A_mlp_selected | 1855 | 0.05167983 | 0.8490831 | 825 | 1280 | 0.103125 | 0.1422222 |
| jpeg_compression_3 | original_B_lr | 1855 | 0.0514832 | 0.850914 | 810 | 1266 | 0.10125 | 0.1406667 |
| jpeg_compression_3 | original_B_mlp_selected | 1855 | 0.05127065 | 0.8518653 | 806 | 1261 | 0.10075 | 0.1401111 |
| jpeg_compression_3 | adapted_A_lr | 1855 | 0.05471756 | 0.8330033 | 923 | 1351 | 0.115375 | 0.1501111 |
| jpeg_compression_3 | adapted_A_mlp_selected | 1855 | 0.05225129 | 0.8459012 | 834 | 1286 | 0.10425 | 0.1428889 |
| jpeg_compression_3 | adapted_B_lr | 1855 | 0.05385572 | 0.8379461 | 903 | 1338 | 0.112875 | 0.1486667 |
| jpeg_compression_3 | adapted_B_mlp_selected | 1855 | 0.05803592 | 0.8216132 | 938 | 1371 | 0.11725 | 0.1523333 |
| jpeg_compression_5 | original_A_lr | 2471 | 0.08896138 | 0.8213354 | 1290 | 1839 | 0.16125 | 0.2043333 |
| jpeg_compression_5 | original_A_mlp_selected | 2471 | 0.08804871 | 0.8252576 | 1268 | 1813 | 0.1585 | 0.2014444 |
| jpeg_compression_5 | original_B_lr | 2471 | 0.08570424 | 0.8277309 | 1256 | 1798 | 0.157 | 0.1997778 |
| jpeg_compression_5 | original_B_mlp_selected | 2471 | 0.08504427 | 0.8297708 | 1249 | 1792 | 0.156125 | 0.1991111 |
| jpeg_compression_5 | adapted_A_lr | 2471 | 0.09433368 | 0.800202 | 1416 | 1914 | 0.177 | 0.2126667 |
| jpeg_compression_5 | adapted_A_mlp_selected | 2471 | 0.08869338 | 0.8222977 | 1293 | 1821 | 0.161625 | 0.2023333 |
| jpeg_compression_5 | adapted_B_lr | 2471 | 0.09025445 | 0.8088312 | 1402 | 1878 | 0.17525 | 0.2086667 |
| jpeg_compression_5 | adapted_B_mlp_selected | 2471 | 0.09536615 | 0.7919369 | 1436 | 1955 | 0.1795 | 0.2172222 |

#### Original adaptation paired AURC contrasts, all ten conditions

Artifact: `results/adaptation/bootstrap.csv`. Floating-point values are rounded to seven significant digits.

| condition | family | comparison | estimate | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| clean | lr | original_B_minus_A | -0.0004432851 | -0.0009938274 | 5.550509e-06 |
| clean | lr | adapted_B_minus_A | -0.0005415655 | -0.001093688 | -0.0001004642 |
| clean | lr | Gamma | -9.828037e-05 | -0.0001462543 | -5.509609e-05 |
| clean | mlp_selected | original_B_minus_A | -0.0004802136 | -0.0009900683 | -5.738774e-05 |
| clean | mlp_selected | adapted_B_minus_A | 0.0007312693 | 9.894089e-05 | 0.001250764 |
| clean | mlp_selected | Gamma | 0.001211483 | 0.000780656 | 0.001668477 |
| gaussian_noise_1 | lr | original_B_minus_A | 0.001993385 | 0.0009125716 | 0.003089114 |
| gaussian_noise_1 | lr | adapted_B_minus_A | 0.001325876 | 0.0002536394 | 0.002414631 |
| gaussian_noise_1 | lr | Gamma | -0.0006675083 | -0.0009179869 | -0.0004476964 |
| gaussian_noise_1 | mlp_selected | original_B_minus_A | 0.001031933 | 0.0001155865 | 0.002045057 |
| gaussian_noise_1 | mlp_selected | adapted_B_minus_A | 0.002873002 | 0.001745037 | 0.004121677 |
| gaussian_noise_1 | mlp_selected | Gamma | 0.001841069 | 0.0007029687 | 0.003032492 |
| gaussian_noise_3 | lr | original_B_minus_A | 0.01165881 | 0.009292911 | 0.01413463 |
| gaussian_noise_3 | lr | adapted_B_minus_A | 0.01167844 | 0.009358531 | 0.01400594 |
| gaussian_noise_3 | lr | Gamma | 1.962807e-05 | -0.0006020863 | 0.0005888724 |
| gaussian_noise_3 | mlp_selected | original_B_minus_A | 0.006791317 | 0.004898967 | 0.008765611 |
| gaussian_noise_3 | mlp_selected | adapted_B_minus_A | -0.01434848 | -0.01732603 | -0.01134388 |
| gaussian_noise_3 | mlp_selected | Gamma | -0.0211398 | -0.02476954 | -0.01748856 |
| gaussian_noise_5 | lr | original_B_minus_A | 0.007015645 | 0.004428286 | 0.009745305 |
| gaussian_noise_5 | lr | adapted_B_minus_A | 0.00578048 | 0.002926297 | 0.008786226 |
| gaussian_noise_5 | lr | Gamma | -0.001235166 | -0.002814275 | 0.0002384743 |
| gaussian_noise_5 | mlp_selected | original_B_minus_A | 0.002850085 | 0.0007798913 | 0.005052424 |
| gaussian_noise_5 | mlp_selected | adapted_B_minus_A | -0.009997976 | -0.01308792 | -0.006981506 |
| gaussian_noise_5 | mlp_selected | Gamma | -0.01284806 | -0.01678266 | -0.008998958 |
| motion_blur_1 | lr | original_B_minus_A | -0.001198536 | -0.002131095 | -0.0003913681 |
| motion_blur_1 | lr | adapted_B_minus_A | -0.001462764 | -0.002391874 | -0.0006363449 |
| motion_blur_1 | lr | Gamma | -0.0002642283 | -0.0003655901 | -0.0001650548 |
| motion_blur_1 | mlp_selected | original_B_minus_A | -0.0009952802 | -0.001899721 | -0.000240318 |
| motion_blur_1 | mlp_selected | adapted_B_minus_A | 0.002476427 | 0.001613988 | 0.003226653 |
| motion_blur_1 | mlp_selected | Gamma | 0.003471707 | 0.002737068 | 0.004204689 |
| motion_blur_3 | lr | original_B_minus_A | -0.005943816 | -0.007569976 | -0.004411006 |
| motion_blur_3 | lr | adapted_B_minus_A | -0.006426354 | -0.008060147 | -0.004898161 |
| motion_blur_3 | lr | Gamma | -0.0004825387 | -0.0008388699 | -0.0001580501 |
| motion_blur_3 | mlp_selected | original_B_minus_A | -0.004327169 | -0.005779211 | -0.003052668 |
| motion_blur_3 | mlp_selected | adapted_B_minus_A | 0.0107937 | 0.00909691 | 0.01249274 |
| motion_blur_3 | mlp_selected | Gamma | 0.01512086 | 0.01300799 | 0.01723854 |
| motion_blur_5 | lr | original_B_minus_A | -0.00893917 | -0.01098858 | -0.007018203 |
| motion_blur_5 | lr | adapted_B_minus_A | -0.01005807 | -0.0125399 | -0.007675935 |
| motion_blur_5 | lr | Gamma | -0.001118904 | -0.002842207 | 6.711465e-05 |
| motion_blur_5 | mlp_selected | original_B_minus_A | -0.006498938 | -0.008127734 | -0.004890105 |
| motion_blur_5 | mlp_selected | adapted_B_minus_A | 0.01636485 | 0.0140522 | 0.01892201 |
| motion_blur_5 | mlp_selected | Gamma | 0.02286379 | 0.01978553 | 0.02596698 |
| jpeg_compression_1 | lr | original_B_minus_A | -0.001087458 | -0.002921754 | 0.0005770361 |
| jpeg_compression_1 | lr | adapted_B_minus_A | -0.00233382 | -0.004882877 | -0.0001579317 |
| jpeg_compression_1 | lr | Gamma | -0.001246363 | -0.002922076 | -0.0002299131 |
| jpeg_compression_1 | mlp_selected | original_B_minus_A | -0.001264462 | -0.003061707 | 0.0003488561 |
| jpeg_compression_1 | mlp_selected | adapted_B_minus_A | 0.001732814 | 7.439336e-05 | 0.003343119 |
| jpeg_compression_1 | mlp_selected | Gamma | 0.002997276 | 0.002112349 | 0.003931359 |
| jpeg_compression_3 | lr | original_B_minus_A | -0.0004427099 | -0.001408468 | 0.000712761 |
| jpeg_compression_3 | lr | adapted_B_minus_A | -0.0008618383 | -0.001822765 | 0.000278472 |
| jpeg_compression_3 | lr | Gamma | -0.0004191284 | -0.0006439388 | -0.0002022698 |
| jpeg_compression_3 | mlp_selected | original_B_minus_A | -0.0004091838 | -0.001268191 | 0.0005986948 |
| jpeg_compression_3 | mlp_selected | adapted_B_minus_A | 0.005784638 | 0.004526165 | 0.007076929 |
| jpeg_compression_3 | mlp_selected | Gamma | 0.006193822 | 0.004850529 | 0.007539105 |
| jpeg_compression_5 | lr | original_B_minus_A | -0.003257136 | -0.005380984 | -0.001363563 |
| jpeg_compression_5 | lr | adapted_B_minus_A | -0.004079225 | -0.006213609 | -0.002171807 |
| jpeg_compression_5 | lr | Gamma | -0.0008220888 | -0.001149487 | -0.0005104781 |
| jpeg_compression_5 | mlp_selected | original_B_minus_A | -0.003004446 | -0.005051722 | -0.001262882 |
| jpeg_compression_5 | mlp_selected | adapted_B_minus_A | 0.006672766 | 0.00438001 | 0.008737701 |
| jpeg_compression_5 | mlp_selected | Gamma | 0.009677212 | 0.007910216 | 0.01146472 |

#### Ten new ensembles, sample and agreement counts

Artifact: `results/replication_analysis/integrity_audit.csv`. Floating-point values are rounded to seven significant digits.

| ensemble | clean_rows | errors | accuracy | unanimous | confident_unanimous | confident_unanimous_errors |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10000 | 536 | 0.9464 | 9286 | 8892 | 125 |
| 2 | 10000 | 525 | 0.9475 | 9203 | 8790 | 106 |
| 3 | 10000 | 508 | 0.9492 | 9285 | 8870 | 133 |
| 4 | 10000 | 504 | 0.9496 | 9244 | 8858 | 127 |
| 5 | 10000 | 520 | 0.948 | 9235 | 8851 | 123 |
| 6 | 10000 | 537 | 0.9463 | 9221 | 8791 | 123 |
| 7 | 10000 | 510 | 0.949 | 9265 | 8840 | 128 |
| 8 | 10000 | 519 | 0.9481 | 9230 | 8866 | 117 |
| 9 | 10000 | 501 | 0.9499 | 9253 | 8851 | 115 |
| 10 | 10000 | 533 | 0.9467 | 9245 | 8832 | 125 |

#### Ten new ensembles, condition-level AURC contrasts

Artifact: `results/replication_analysis/effect_summary.csv`. Floating-point values are rounded to seven significant digits.

| study | condition | family | comparison | mean | std | median | negative | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptation | clean | lr | Gamma | -0.0002009967 | 0.0003493328 | -5.899176e-05 | 8 | -0.0004214456 | -2.821632e-05 |
| adaptation | clean | lr | adapted_B_minus_A | -0.0003100955 | 0.0003869809 | -0.0002417159 | 7 | -0.0005521454 | -9.395512e-05 |
| adaptation | clean | lr | original_B_minus_A | -0.0001090988 | 0.0002177442 | -7.575616e-05 | 6 | -0.0002429843 | 1.099487e-05 |
| adaptation | clean | mlp_selected | Gamma | 0.0003475422 | 0.0004082241 | 0.0002542575 | 3 | 0.000120883 | 0.0006024315 |
| adaptation | clean | mlp_selected | adapted_B_minus_A | 0.0001863561 | 0.0004718487 | 8.974906e-05 | 4 | -8.377322e-05 | 0.0004719862 |
| adaptation | clean | mlp_selected | original_B_minus_A | -0.0001611861 | 0.000193553 | -0.0001412239 | 8 | -0.0002797426 | -5.067705e-05 |
| adaptation | gaussian_noise_1 | lr | Gamma | 5.580053e-05 | 0.0008322311 | 0.0001532988 | 5 | -0.0004609369 | 0.0005213359 |
| adaptation | gaussian_noise_1 | lr | adapted_B_minus_A | 0.001469039 | 0.001013089 | 0.001198083 | 1 | 0.0008904873 | 0.002075642 |
| adaptation | gaussian_noise_1 | lr | original_B_minus_A | 0.001413239 | 0.001157957 | 0.001423854 | 2 | 0.0007269263 | 0.002082635 |
| adaptation | gaussian_noise_1 | mlp_selected | Gamma | -6.978829e-06 | 0.001347327 | 6.60779e-05 | 5 | -0.0007900042 | 0.0007739511 |
| adaptation | gaussian_noise_1 | mlp_selected | adapted_B_minus_A | 0.0005224946 | 0.001095807 | 0.0004484699 | 3 | -9.936698e-05 | 0.001177318 |
| adaptation | gaussian_noise_1 | mlp_selected | original_B_minus_A | 0.0005294734 | 0.0006658028 | 0.0004253601 | 2 | 0.000154105 | 0.0009220206 |
| adaptation | gaussian_noise_3 | lr | Gamma | -0.000602414 | 0.002269398 | -5.004654e-05 | 5 | -0.002106037 | 0.0005031883 |
| adaptation | gaussian_noise_3 | lr | adapted_B_minus_A | 0.00901418 | 0.006351859 | 0.009890324 | 2 | 0.005259045 | 0.01262396 |
| adaptation | gaussian_noise_3 | lr | original_B_minus_A | 0.009616594 | 0.006881712 | 0.01006995 | 2 | 0.005630661 | 0.01369248 |
| adaptation | gaussian_noise_3 | mlp_selected | Gamma | -0.01092845 | 0.00767804 | -0.009739203 | 10 | -0.01578004 | -0.006823031 |
| adaptation | gaussian_noise_3 | mlp_selected | adapted_B_minus_A | -0.005183908 | 0.004740313 | -0.003813992 | 10 | -0.008207343 | -0.002747018 |
| adaptation | gaussian_noise_3 | mlp_selected | original_B_minus_A | 0.005744542 | 0.004304021 | 0.005676222 | 0 | 0.003255201 | 0.00829411 |
| adaptation | gaussian_noise_5 | lr | Gamma | -0.0002692183 | 0.002018867 | 0.000340722 | 3 | -0.001615069 | 0.0007070027 |
| adaptation | gaussian_noise_5 | lr | adapted_B_minus_A | 0.0053459 | 0.005444466 | 0.006121403 | 1 | 0.002027557 | 0.008368035 |
| adaptation | gaussian_noise_5 | lr | original_B_minus_A | 0.005615118 | 0.005745537 | 0.005600164 | 2 | 0.002191756 | 0.008892 |
| adaptation | gaussian_noise_5 | mlp_selected | Gamma | -0.006758337 | 0.004496186 | -0.006292443 | 10 | -0.009465665 | -0.004190777 |
| adaptation | gaussian_noise_5 | mlp_selected | adapted_B_minus_A | -0.003661261 | 0.002402417 | -0.003255219 | 10 | -0.00513441 | -0.002385273 |
| adaptation | gaussian_noise_5 | mlp_selected | original_B_minus_A | 0.003097075 | 0.003706328 | 0.002651986 | 3 | 0.0009579864 | 0.005269682 |
| adaptation | jpeg_compression_1 | lr | Gamma | 4.914006e-06 | 0.0002571375 | -6.768038e-05 | 6 | -0.0001385159 | 0.0001645868 |
| adaptation | jpeg_compression_1 | lr | adapted_B_minus_A | -0.001264328 | 0.0006127921 | -0.001390527 | 10 | -0.001612854 | -0.0008956164 |
| adaptation | jpeg_compression_1 | lr | original_B_minus_A | -0.001269242 | 0.0005287293 | -0.001303349 | 10 | -0.001570043 | -0.0009512287 |
| adaptation | jpeg_compression_1 | mlp_selected | Gamma | 0.0011978 | 0.001349696 | 0.0007844813 | 3 | 0.0004663137 | 0.002033981 |
| adaptation | jpeg_compression_1 | mlp_selected | adapted_B_minus_A | -0.0001555819 | 0.001281815 | -0.0005149971 | 7 | -0.0008574418 | 0.0006564284 |
| adaptation | jpeg_compression_1 | mlp_selected | original_B_minus_A | -0.001353382 | 0.0004883873 | -0.001327434 | 10 | -0.001647689 | -0.001074322 |
| adaptation | jpeg_compression_3 | lr | Gamma | -0.0002528494 | 0.0003820837 | -0.0003174649 | 8 | -0.0004505234 | -5.23747e-06 |
| adaptation | jpeg_compression_3 | lr | adapted_B_minus_A | -0.00122164 | 0.000713862 | -0.001138271 | 10 | -0.0016496 | -0.000814176 |
| adaptation | jpeg_compression_3 | lr | original_B_minus_A | -0.0009687903 | 0.0005563818 | -0.00102228 | 10 | -0.001292764 | -0.0006386074 |
| adaptation | jpeg_compression_3 | mlp_selected | Gamma | 0.002376332 | 0.002751092 | 0.001286863 | 2 | 0.0009204878 | 0.0041106 |
| adaptation | jpeg_compression_3 | mlp_selected | adapted_B_minus_A | 0.001415602 | 0.002679127 | 0.0006712351 | 4 | -5.05022e-05 | 0.003078505 |
| adaptation | jpeg_compression_3 | mlp_selected | original_B_minus_A | -0.0009607295 | 0.0004432641 | -0.0009449322 | 10 | -0.001210578 | -0.0006905202 |
| adaptation | jpeg_compression_5 | lr | Gamma | -0.000640713 | 0.000657954 | -0.0007306183 | 9 | -0.001027903 | -0.0002511254 |
| adaptation | jpeg_compression_5 | lr | adapted_B_minus_A | -0.002838998 | 0.001112944 | -0.002693992 | 10 | -0.003480578 | -0.002190603 |
| adaptation | jpeg_compression_5 | lr | original_B_minus_A | -0.002198285 | 0.0008185616 | -0.002177361 | 10 | -0.002673635 | -0.001722382 |
| adaptation | jpeg_compression_5 | mlp_selected | Gamma | 0.003625811 | 0.003922481 | 0.002526138 | 1 | 0.001554121 | 0.006105761 |
| adaptation | jpeg_compression_5 | mlp_selected | adapted_B_minus_A | 0.001707056 | 0.00396166 | 0.0007370907 | 4 | -0.0004548324 | 0.004188196 |
| adaptation | jpeg_compression_5 | mlp_selected | original_B_minus_A | -0.001918755 | 0.0006349213 | -0.001918566 | 10 | -0.002284287 | -0.001535947 |
| adaptation | motion_blur_1 | lr | Gamma | -0.0002540719 | 0.000297198 | -0.0001997404 | 9 | -0.0004501214 | -0.0001134412 |
| adaptation | motion_blur_1 | lr | adapted_B_minus_A | -0.0013975 | 0.000521154 | -0.001308394 | 10 | -0.001721461 | -0.001111819 |
| adaptation | motion_blur_1 | lr | original_B_minus_A | -0.001143428 | 0.0003265539 | -0.001091222 | 10 | -0.001339803 | -0.0009557019 |
| adaptation | motion_blur_1 | mlp_selected | Gamma | 0.001303873 | 0.001307474 | 0.0009255322 | 1 | 0.0005784045 | 0.002113392 |
| adaptation | motion_blur_1 | mlp_selected | adapted_B_minus_A | 0.0003362917 | 0.001288306 | 2.576722e-05 | 5 | -0.0003901456 | 0.001135784 |
| adaptation | motion_blur_1 | mlp_selected | original_B_minus_A | -0.0009675809 | 0.0002824943 | -0.000899765 | 10 | -0.001138954 | -0.0008105189 |
| adaptation | motion_blur_3 | lr | Gamma | -0.0007764757 | 0.0009929424 | -0.0003480084 | 9 | -0.001407923 | -0.0002500814 |
| adaptation | motion_blur_3 | lr | adapted_B_minus_A | -0.006572935 | 0.002072986 | -0.0063441 | 10 | -0.007872918 | -0.005465015 |
| adaptation | motion_blur_3 | lr | original_B_minus_A | -0.005796459 | 0.001586818 | -0.005579968 | 10 | -0.006744081 | -0.004915908 |
| adaptation | motion_blur_3 | mlp_selected | Gamma | 0.005972107 | 0.005655242 | 0.004266701 | 1 | 0.002853717 | 0.009397698 |
| adaptation | motion_blur_3 | mlp_selected | adapted_B_minus_A | 0.001430989 | 0.006050643 | -0.0005340909 | 6 | -0.00193491 | 0.005115732 |
| adaptation | motion_blur_3 | mlp_selected | original_B_minus_A | -0.004541118 | 0.001365628 | -0.004320981 | 10 | -0.005357665 | -0.003777817 |
| adaptation | motion_blur_5 | lr | Gamma | -0.001176188 | 0.001472797 | -0.0008839577 | 9 | -0.002113706 | -0.0003488102 |
| adaptation | motion_blur_5 | lr | adapted_B_minus_A | -0.008945222 | 0.002433297 | -0.008643548 | 10 | -0.01035708 | -0.007564589 |
| adaptation | motion_blur_5 | lr | original_B_minus_A | -0.007769035 | 0.001940716 | -0.007814548 | 10 | -0.00889191 | -0.006623819 |
| adaptation | motion_blur_5 | mlp_selected | Gamma | 0.008777759 | 0.007779634 | 0.006609037 | 2 | 0.004474277 | 0.01347722 |
| adaptation | motion_blur_5 | mlp_selected | adapted_B_minus_A | 0.002980347 | 0.007747786 | 0.0009151 | 3 | -0.001398722 | 0.00781916 |
| adaptation | motion_blur_5 | mlp_selected | original_B_minus_A | -0.005797413 | 0.001624291 | -0.00549834 | 10 | -0.006751479 | -0.00486073 |
| replication | clean | lr | lr:B_minus_A | -0.0001090988 | 0.0002177442 | -7.575616e-05 | 6 | -0.0002445989 | 1.221541e-05 |
| replication | clean | lr | lr:C_minus_B | 1.124278e-05 | 2.31666e-05 | 1.481949e-06 | 5 | -1.106154e-06 | 2.583363e-05 |
| replication | clean | lr | lr:D_minus_C | 2.17501e-06 | 3.983156e-06 | 3.181245e-07 | 4 | 5.605557e-08 | 4.667882e-06 |
| replication | clean | mlp_selected | mlp_selected:B_minus_A | -0.0001611861 | 0.000193553 | -0.0001412239 | 8 | -0.0002768677 | -5.281287e-05 |
| replication | clean | mlp_selected | mlp_selected:C_minus_B | 3.720087e-05 | 6.400312e-05 | 3.297919e-05 | 2 | 8.336442e-07 | 7.578537e-05 |
| replication | clean | mlp_selected | mlp_selected:D_minus_C | -5.149037e-07 | 2.061757e-05 | 9.83511e-07 | 5 | -1.267658e-05 | 1.153517e-05 |
| replication | gaussian_noise_1 | lr | lr:B_minus_A | 0.001413239 | 0.001157957 | 0.001423854 | 2 | 0.0007318031 | 0.002095305 |
| replication | gaussian_noise_1 | lr | lr:C_minus_B | -3.670984e-05 | 0.0001810917 | -4.43606e-05 | 7 | -0.000144094 | 6.799531e-05 |
| replication | gaussian_noise_1 | lr | lr:D_minus_C | 1.120864e-05 | 5.210257e-05 | 7.2041e-07 | 5 | -1.565506e-05 | 4.435834e-05 |
| replication | gaussian_noise_1 | mlp_selected | mlp_selected:B_minus_A | 0.0005294734 | 0.0006658028 | 0.0004253601 | 2 | 0.0001544933 | 0.0009313525 |
| replication | gaussian_noise_1 | mlp_selected | mlp_selected:C_minus_B | -0.0002391034 | 0.0003227093 | -0.0002427296 | 8 | -0.0004234291 | -4.123893e-05 |
| replication | gaussian_noise_1 | mlp_selected | mlp_selected:D_minus_C | -1.724677e-05 | 0.0002108002 | 5.426627e-05 | 3 | -0.0001521602 | 9.364287e-05 |
| replication | gaussian_noise_3 | lr | lr:B_minus_A | 0.009616594 | 0.006881712 | 0.01006995 | 2 | 0.00556737 | 0.01371646 |
| replication | gaussian_noise_3 | lr | lr:C_minus_B | -0.0003388029 | 0.001215379 | -0.0001619324 | 6 | -0.001119098 | 0.000279663 |
| replication | gaussian_noise_3 | lr | lr:D_minus_C | 9.328825e-05 | 0.0001595858 | 6.768082e-05 | 4 | 2.522199e-06 | 0.0001896088 |
| replication | gaussian_noise_3 | mlp_selected | mlp_selected:B_minus_A | 0.005744542 | 0.004304021 | 0.005676222 | 0 | 0.003275411 | 0.008329329 |
| replication | gaussian_noise_3 | mlp_selected | mlp_selected:C_minus_B | -0.001096644 | 0.001718756 | -0.001111931 | 9 | -0.002169491 | -0.0001610589 |
| replication | gaussian_noise_3 | mlp_selected | mlp_selected:D_minus_C | 0.0006811241 | 0.001197525 | 0.0003998408 | 2 | 0.0001037605 | 0.001474722 |
| replication | gaussian_noise_5 | lr | lr:B_minus_A | 0.005615118 | 0.005745537 | 0.005600164 | 2 | 0.00208879 | 0.008927999 |
| replication | gaussian_noise_5 | lr | lr:C_minus_B | 0.0001698036 | 0.0007861762 | 0.0002892442 | 4 | -0.0003081933 | 0.0006138195 |
| replication | gaussian_noise_5 | lr | lr:D_minus_C | 8.612147e-05 | 0.0001428864 | 1.758834e-05 | 4 | 1.113074e-05 | 0.0001768983 |
| replication | gaussian_noise_5 | mlp_selected | mlp_selected:B_minus_A | 0.003097075 | 0.003706328 | 0.002651986 | 3 | 0.0009293569 | 0.005280385 |
| replication | gaussian_noise_5 | mlp_selected | mlp_selected:C_minus_B | -0.0007162485 | 0.001380589 | -0.0003816089 | 5 | -0.001593698 | 4.364671e-05 |
| replication | gaussian_noise_5 | mlp_selected | mlp_selected:D_minus_C | 0.0006816495 | 0.001049477 | 0.0003947726 | 2 | 0.0001796416 | 0.001389038 |
| replication | jpeg_compression_1 | lr | lr:B_minus_A | -0.001269242 | 0.0005287293 | -0.001303349 | 10 | -0.001566 | -0.0009522859 |
| replication | jpeg_compression_1 | lr | lr:C_minus_B | 8.196399e-05 | 6.28059e-05 | 7.410744e-05 | 0 | 4.848735e-05 | 0.0001219303 |
| replication | jpeg_compression_1 | lr | lr:D_minus_C | 9.902575e-06 | 2.136032e-05 | 2.650866e-06 | 4 | -9.878616e-07 | 2.395807e-05 |
| replication | jpeg_compression_1 | mlp_selected | mlp_selected:B_minus_A | -0.001353382 | 0.0004883873 | -0.001327434 | 10 | -0.001644396 | -0.001073777 |
| replication | jpeg_compression_1 | mlp_selected | mlp_selected:C_minus_B | 4.667579e-05 | 0.0001209691 | 2.749635e-05 | 4 | -2.367356e-05 | 0.0001197396 |
| replication | jpeg_compression_1 | mlp_selected | mlp_selected:D_minus_C | 1.588619e-05 | 0.0001050017 | 3.396476e-05 | 3 | -5.166082e-05 | 6.947511e-05 |
| replication | jpeg_compression_3 | lr | lr:B_minus_A | -0.0009687903 | 0.0005563818 | -0.00102228 | 10 | -0.001294777 | -0.000640486 |
| replication | jpeg_compression_3 | lr | lr:C_minus_B | 0.000207945 | 0.0002004026 | 0.0001685896 | 1 | 9.722124e-05 | 0.0003327082 |
| replication | jpeg_compression_3 | lr | lr:D_minus_C | 1.365774e-05 | 5.015987e-05 | -3.609994e-06 | 6 | -1.336116e-05 | 4.486298e-05 |
| replication | jpeg_compression_3 | mlp_selected | mlp_selected:B_minus_A | -0.0009607295 | 0.0004432641 | -0.0009449322 | 10 | -0.00121017 | -0.0006972118 |
| replication | jpeg_compression_3 | mlp_selected | mlp_selected:C_minus_B | 0.0001599586 | 0.0002934885 | 0.0001293101 | 3 | -9.014096e-06 | 0.0003342845 |
| replication | jpeg_compression_3 | mlp_selected | mlp_selected:D_minus_C | -7.730845e-05 | 0.0001804356 | -7.300591e-05 | 7 | -0.0001837866 | 2.916374e-05 |
| replication | jpeg_compression_5 | lr | lr:B_minus_A | -0.002198285 | 0.0008185616 | -0.002177361 | 10 | -0.002674484 | -0.001723003 |
| replication | jpeg_compression_5 | lr | lr:C_minus_B | 0.0003379067 | 0.0003020181 | 0.0002876647 | 2 | 0.0001610152 | 0.0005144092 |
| replication | jpeg_compression_5 | lr | lr:D_minus_C | 3.060262e-06 | 2.832646e-05 | 8.385603e-06 | 3 | -1.310141e-05 | 2.032222e-05 |
| replication | jpeg_compression_5 | mlp_selected | mlp_selected:B_minus_A | -0.001918755 | 0.0006349213 | -0.001918566 | 10 | -0.002284486 | -0.00154133 |
| replication | jpeg_compression_5 | mlp_selected | mlp_selected:C_minus_B | 0.0003179452 | 0.0004987579 | 0.0002533193 | 3 | 3.65639e-05 | 0.0006187961 |
| replication | jpeg_compression_5 | mlp_selected | mlp_selected:D_minus_C | -0.0002005841 | 0.0004100123 | -5.213783e-05 | 6 | -0.0004704207 | 1.237364e-05 |
| replication | motion_blur_1 | lr | lr:B_minus_A | -0.001143428 | 0.0003265539 | -0.001091222 | 10 | -0.001337344 | -0.0009566583 |
| replication | motion_blur_1 | lr | lr:C_minus_B | 5.058891e-05 | 4.257809e-05 | 3.975916e-05 | 0 | 2.716679e-05 | 7.701369e-05 |
| replication | motion_blur_1 | lr | lr:D_minus_C | 7.611979e-06 | 1.28413e-05 | 3.203317e-06 | 3 | 9.834546e-07 | 1.595798e-05 |
| replication | motion_blur_1 | mlp_selected | mlp_selected:B_minus_A | -0.0009675809 | 0.0002824943 | -0.000899765 | 10 | -0.001136467 | -0.0008094833 |
| replication | motion_blur_1 | mlp_selected | mlp_selected:C_minus_B | 0.0001318137 | 0.0001798072 | 9.306637e-05 | 1 | 3.250636e-05 | 0.0002427125 |
| replication | motion_blur_1 | mlp_selected | mlp_selected:D_minus_C | -4.789261e-05 | 0.0001113487 | -3.649065e-05 | 8 | -0.0001202382 | 9.293894e-06 |
| replication | motion_blur_3 | lr | lr:B_minus_A | -0.005796459 | 0.001586818 | -0.005579968 | 10 | -0.006782098 | -0.004891937 |
| replication | motion_blur_3 | lr | lr:C_minus_B | 0.0005857744 | 0.0003120146 | 0.0005797713 | 0 | 0.0004015558 | 0.000771288 |
| replication | motion_blur_3 | lr | lr:D_minus_C | 7.019477e-05 | 0.0001335477 | 7.038704e-06 | 5 | -1.350199e-06 | 0.0001549103 |
| replication | motion_blur_3 | mlp_selected | mlp_selected:B_minus_A | -0.004541118 | 0.001365628 | -0.004320981 | 10 | -0.005371462 | -0.003775152 |
| replication | motion_blur_3 | mlp_selected | mlp_selected:C_minus_B | 0.0004614466 | 0.0005243351 | 0.0004961484 | 2 | 0.0001690434 | 0.0007838189 |
| replication | motion_blur_3 | mlp_selected | mlp_selected:D_minus_C | -5.327412e-06 | 0.0002928137 | 7.465767e-05 | 4 | -0.0001808815 | 0.0001606852 |
| replication | motion_blur_5 | lr | lr:B_minus_A | -0.007769035 | 0.001940716 | -0.007814548 | 10 | -0.008917865 | -0.00664065 |
| replication | motion_blur_5 | lr | lr:C_minus_B | 0.001037062 | 0.0004719596 | 0.00118639 | 0 | 0.0007519977 | 0.001303614 |
| replication | motion_blur_5 | lr | lr:D_minus_C | 8.483363e-05 | 0.0001571607 | 4.562659e-05 | 3 | -6.644584e-07 | 0.00018157 |
| replication | motion_blur_5 | mlp_selected | mlp_selected:B_minus_A | -0.005797413 | 0.001624291 | -0.00549834 | 10 | -0.006780889 | -0.004859612 |
| replication | motion_blur_5 | mlp_selected | mlp_selected:C_minus_B | 0.0007590605 | 0.0008123995 | 0.000738443 | 2 | 0.0002925051 | 0.00123695 |
| replication | motion_blur_5 | mlp_selected | mlp_selected:D_minus_C | 2.87081e-05 | 0.0004562286 | 7.346514e-05 | 5 | -0.0002401921 | 0.0002957832 |
| replication | pooled_source_clustered | lr | lr:B_minus_A | 0.0006028677 | 0.002956318 | 0.0005685732 | 5 | -0.001190728 | 0.002297811 |
| replication | pooled_source_clustered | lr | lr:C_minus_B | 0.0001131433 | 0.0005685936 | 0.000195669 | 2 | -0.0002585458 | 0.0004126044 |
| replication | pooled_source_clustered | lr | lr:D_minus_C | 3.896432e-05 | 6.617714e-05 | 1.330531e-05 | 4 | 2.689048e-06 | 7.993857e-05 |
| replication | pooled_source_clustered | mlp_selected | mlp_selected:B_minus_A | -0.0002185515 | 0.001774076 | -0.0002109459 | 5 | -0.00126557 | 0.0008134054 |
| replication | pooled_source_clustered | mlp_selected | mlp_selected:C_minus_B | -0.0001073897 | 0.0005154237 | -0.0001055275 | 7 | -0.0004114418 | 0.0001891911 |
| replication | pooled_source_clustered | mlp_selected | mlp_selected:D_minus_C | 5.435628e-05 | 0.0002505608 | 5.572174e-05 | 4 | -9.191608e-05 | 0.0002037537 |

#### Ten new ensembles, agreement-subset clean contrasts

Artifact: `results/replication_analysis/effect_summary.csv`. Floating-point values are rounded to seven significant digits.

| subset | family | comparison | mean | ci_low | ci_high | negative |
| --- | --- | --- | --- | --- | --- | --- |
| confident_unanimous | lr | lr:B_minus_A | -6.546319e-05 | -0.0002052192 | 6.202968e-05 | 6 |
| confident_unanimous | lr | lr:C_minus_B | 7.04874e-07 | -1.113472e-05 | 1.400572e-05 | 7 |
| confident_unanimous | mlp_selected | mlp_selected:B_minus_A | -0.0001303454 | -0.0002695908 | 1.739627e-06 | 6 |
| confident_unanimous | mlp_selected | mlp_selected:C_minus_B | 2.292602e-06 | -2.124511e-05 | 2.334339e-05 | 4 |
| unanimous | lr | lr:B_minus_A | -7.48847e-05 | -0.0002157392 | 5.276504e-05 | 6 |
| unanimous | lr | lr:C_minus_B | 4.917923e-06 | -7.087566e-06 | 1.950001e-05 | 6 |
| unanimous | mlp_selected | mlp_selected:B_minus_A | -0.000144165 | -0.0002752052 | -1.946134e-05 | 6 |
| unanimous | mlp_selected | mlp_selected:C_minus_B | 1.272337e-05 | -1.381565e-05 | 3.800873e-05 | 2 |

#### Individual ensemble effects

Artifact: `results/replication_analysis/per_ensemble_effects.csv`. Each numbered column is one of the ten fresh ensembles. Values are paired ΔAURC in unscaled units.

| Condition | Contrast | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | lr:B_minus_A | -0.0005230905 | 7.534975e-05 | -0.0003017575 | 5.850133e-05 | -0.0003449901 | -7.813539e-05 | -7.337693e-05 | 0.0001641003 | 4.442464e-05 | -0.0001120132 |
| clean | lr:C_minus_B | 4.826543e-05 | -9.337855e-06 | 1.93373e-05 | 3.271782e-06 | -3.078837e-07 | -7.214691e-06 | -5.344669e-06 | 5.536126e-05 | -3.284911e-06 | 1.168206e-05 |
| clean | lr:D_minus_C | 9.262974e-06 | 3.570951e-06 | -7.84621e-07 | -7.037959e-07 | -1.609303e-06 | -2.494279e-07 | 3.535511e-07 | 2.826978e-07 | 2.652868e-06 | 8.974209e-06 |
| clean | mlp_selected:B_minus_A | -0.0005220946 | -7.136893e-06 | -0.0003076944 | -7.324607e-06 | -0.000352416 | -0.0001434265 | -0.0001390212 | 8.770206e-05 | 1.924655e-05 | -0.0002396959 |
| clean | mlp_selected:C_minus_B | 2.57521e-05 | 0.0001541492 | -7.001125e-05 | 3.499458e-05 | 2.196428e-06 | -2.316595e-05 | 3.096381e-05 | 4.591976e-05 | 5.486417e-05 | 0.0001163459 |
| clean | mlp_selected:D_minus_C | 3.627558e-06 | 2.44954e-06 | 2.613261e-05 | 1.306251e-05 | -3.925889e-05 | -1.782925e-05 | -7.576637e-06 | -4.825178e-07 | -1.420659e-05 | 2.893263e-05 |
| gaussian_noise_1 | lr:B_minus_A | 0.002803893 | 0.0005064791 | 0.002796267 | 0.0006047814 | -3.336054e-05 | -5.745125e-05 | 0.002650761 | 0.0008770845 | 0.002013312 | 0.001970623 |
| gaussian_noise_1 | lr:C_minus_B | -0.0001147285 | -2.023994e-05 | -7.676835e-05 | 0.0002795975 | 3.650548e-05 | 0.0001425482 | -6.848125e-05 | -0.0004125506 | -0.0001194108 | -1.357021e-05 |
| gaussian_noise_1 | lr:D_minus_C | 0.0001294618 | -1.756461e-05 | -1.877636e-05 | -3.976986e-05 | 2.672158e-06 | 3.210588e-06 | -2.717678e-05 | -1.231338e-06 | 4.393848e-06 | 7.6867e-05 |
| gaussian_noise_1 | mlp_selected:B_minus_A | 0.001387674 | -0.0001793017 | 0.0009641698 | 4.192886e-05 | 0.0003104126 | -0.000285433 | 0.001664496 | 3.670082e-05 | 0.0008137786 | 0.0005403076 |
| gaussian_noise_1 | mlp_selected:C_minus_B | -0.0002776244 | 0.0004129333 | -0.0002078349 | -0.0002052531 | -0.0003707023 | -0.0001522354 | -0.0005780032 | 7.424791e-05 | -0.0003364501 | -0.0007501116 |
| gaussian_noise_1 | mlp_selected:D_minus_C | 0.0001297362 | -0.0003603248 | -5.581466e-05 | 4.144803e-05 | 0.000174955 | 6.361464e-06 | 8.360142e-05 | -0.0004260624 | 6.70845e-05 | 0.0001665475 |
| gaussian_noise_3 | lr:B_minus_A | 0.01007472 | 0.004629783 | 0.02104274 | -8.189024e-05 | -0.0003019792 | 0.01006519 | 0.01769169 | 0.008934547 | 0.0116213 | 0.01248985 |
| gaussian_noise_3 | lr:C_minus_B | 0.0006602161 | -0.0002329207 | -0.001553037 | 0.001018851 | 0.0003936528 | -0.0002415152 | -0.0001835795 | -0.003198051 | -0.0001402853 | 8.864073e-05 |
| gaussian_noise_3 | lr:D_minus_C | 0.0002203914 | 0.0003479301 | 0.0001520658 | -8.863051e-05 | 3.378203e-05 | 0.0001015796 | -2.196919e-05 | -3.815759e-05 | -8.29076e-05 | 0.0003087984 |
| gaussian_noise_3 | mlp_selected:B_minus_A | 0.00491698 | 0.0009039032 | 0.01175931 | 9.283596e-05 | 0.0008826489 | 0.005992333 | 0.01232561 | 0.005360111 | 0.007159207 | 0.008052488 |
| gaussian_noise_3 | mlp_selected:C_minus_B | -0.001128127 | -0.000163385 | -0.001491687 | -1.648105e-05 | -0.001095736 | -0.0003429138 | -0.001739867 | 0.001636897 | -0.001563634 | -0.005061509 |
| gaussian_noise_3 | mlp_selected:D_minus_C | 0.0006068025 | 0.001192517 | -2.534251e-05 | 0.0004195337 | 0.0003524512 | 0.000280452 | 0.0003801479 | -0.0007200156 | 0.0005250268 | 0.003799668 |
| gaussian_noise_5 | lr:B_minus_A | 0.004384936 | 0.0009738316 | 0.0133389 | -0.0004957637 | -0.004223721 | 0.00966267 | 0.01227054 | 0.003908778 | 0.006815392 | 0.009515616 |
| gaussian_noise_5 | lr:C_minus_B | 0.00105566 | -0.0001677379 | -0.0005694651 | 0.00116836 | 0.0008186716 | 0.0004047168 | 0.0001904052 | -0.001400763 | -0.0001898948 | 0.0003880832 |
| gaussian_noise_5 | lr:D_minus_C | 0.0001775348 | 0.0004105364 | 1.217825e-05 | -5.131376e-05 | -1.248953e-05 | 0.0001942303 | -1.060718e-06 | -1.907889e-05 | 2.299843e-05 | 0.0001276794 |
| gaussian_noise_5 | mlp_selected:B_minus_A | 0.001325684 | -0.001113834 | 0.007067371 | -0.0002439594 | -0.001340795 | 0.006738145 | 0.008350739 | 0.0004113488 | 0.003978288 | 0.005797766 |
| gaussian_noise_5 | mlp_selected:C_minus_B | -0.001175052 | 0.0002616242 | -0.0007900544 | 0.0005506218 | -0.00221952 | 2.683663e-05 | 0.0002608715 | 0.0007629139 | -0.001277035 | -0.003563692 |
| gaussian_noise_5 | mlp_selected:D_minus_C | 0.0006832341 | 0.00134851 | 0.0002921389 | 0.0004974062 | 0.0007229946 | 0.0001044009 | -5.578965e-05 | -0.0002466986 | 0.0001038996 | 0.003366399 |
| motion_blur_1 | lr:B_minus_A | -0.001144873 | -0.0007985614 | -0.001405018 | -0.001037572 | -0.001448748 | -0.0007787511 | -0.001669724 | -0.001432893 | -0.0007801356 | -0.0009380036 |
| motion_blur_1 | lr:C_minus_B | 7.34345e-05 | 2.939473e-05 | 8.720654e-06 | 4.756955e-05 | 3.194877e-05 | 5.371931e-05 | 9.261888e-06 | 0.0001093943 | 1.118894e-05 | 0.0001312565 |
| motion_blur_1 | lr:D_minus_C | 1.929726e-05 | 3.581868e-06 | 3.302859e-06 | -3.40202e-06 | 3.103775e-06 | -2.234569e-06 | 1.953096e-06 | -2.486738e-06 | 1.586102e-05 | 3.714325e-05 |
| motion_blur_1 | mlp_selected:B_minus_A | -0.0009001943 | -0.0005937908 | -0.001051055 | -0.0008858888 | -0.001083646 | -0.0006482202 | -0.001499979 | -0.001322199 | -0.0007915008 | -0.0008993357 |
| motion_blur_1 | mlp_selected:C_minus_B | 0.000144233 | 0.0005045416 | -0.0001592637 | 2.781033e-05 | 7.411421e-05 | 9.14807e-05 | 0.0001092752 | 9.465205e-05 | 8.250884e-05 | 0.0003487852 |
| motion_blur_1 | mlp_selected:D_minus_C | -1.877128e-05 | -0.0003265301 | 9.346943e-05 | 5.021986e-05 | -1.152363e-05 | -7.227047e-05 | -5.421002e-05 | -6.65473e-05 | -1.492674e-05 | -5.783587e-05 |
| motion_blur_3 | lr:B_minus_A | -0.005926617 | -0.006589679 | -0.006256937 | -0.008712272 | -0.005123135 | -0.004087821 | -0.007721647 | -0.005233319 | -0.004669958 | -0.003643206 |
| motion_blur_3 | lr:C_minus_B | 0.0007728395 | 0.0004005141 | 0.0006497204 | 0.001086361 | 0.0003413755 | 0.0007874079 | 9.253385e-05 | 0.000926158 | 0.0002910122 | 0.0005098222 |
| motion_blur_3 | lr:D_minus_C | 0.0002318549 | 0.0001833351 | -2.033429e-05 | -2.314507e-05 | -4.739686e-05 | -1.266998e-05 | 2.674739e-05 | -1.841714e-05 | 4.089223e-05 | 0.0003410814 |
| motion_blur_3 | mlp_selected:B_minus_A | -0.004325188 | -0.005562888 | -0.004316774 | -0.006635444 | -0.003429072 | -0.00296107 | -0.00672109 | -0.00469942 | -0.003220597 | -0.003539636 |
| motion_blur_3 | mlp_selected:C_minus_B | 0.0004129033 | 0.001570052 | 0.000112125 | 0.0005793935 | -0.0001436186 | 0.000647993 | 0.0007568573 | 0.0001185115 | -0.0001865205 | 0.000746769 |
| motion_blur_3 | mlp_selected:D_minus_C | 0.0001302509 | -0.0005636625 | 0.0002647432 | 0.0003228928 | 0.000179682 | -0.0002355081 | -0.0002712995 | 0.0002695304 | -0.0001689679 | 1.906444e-05 |
| motion_blur_5 | lr:B_minus_A | -0.008548019 | -0.008422819 | -0.009169191 | -0.01072425 | -0.00603587 | -0.006950359 | -0.01008822 | -0.005682743 | -0.007206278 | -0.004862596 |
| motion_blur_5 | lr:C_minus_B | 0.001343312 | 0.0007344312 | 0.001427005 | 0.001580961 | 0.0005046867 | 0.001306829 | 0.0002891984 | 0.00153565 | 0.0005826013 | 0.00106595 |
| motion_blur_5 | lr:D_minus_C | 0.0003771388 | 0.0001250766 | -9.294151e-05 | 3.242478e-06 | -4.809508e-05 | 3.601539e-05 | 5.52378e-05 | -4.507556e-05 | 0.0001110818 | 0.0003266556 |
| motion_blur_5 | mlp_selected:B_minus_A | -0.005477092 | -0.006214287 | -0.006803728 | -0.008128015 | -0.003169413 | -0.00497786 | -0.00837576 | -0.005519589 | -0.004885595 | -0.004422788 |
| motion_blur_5 | mlp_selected:C_minus_B | 0.0005723892 | 0.00198398 | 0.0001655841 | 0.001256977 | -0.0004213122 | 0.0009044969 | 0.001466034 | 2.468601e-05 | -8.163553e-07 | 0.001638586 |
| motion_blur_5 | mlp_selected:D_minus_C | 0.0004265385 | -0.0005795611 | 0.0003234192 | 0.00056255 | 0.0003856185 | -0.000328504 | -0.0005152361 | 0.0005254223 | -0.000176489 | -0.0003366773 |
| jpeg_compression_1 | lr:B_minus_A | -0.002180563 | -0.001348678 | -0.001553678 | -0.001182077 | -0.001023668 | -0.001258019 | -0.001617899 | -0.001561007 | -0.0006937826 | -0.0002730496 |
| jpeg_compression_1 | lr:C_minus_B | 0.0002250595 | 4.530621e-05 | 3.194482e-05 | 8.421351e-05 | 1.533993e-05 | 9.860817e-05 | 2.479682e-05 | 0.0001333557 | 9.701384e-05 | 6.400136e-05 |
| jpeg_compression_1 | lr:D_minus_C | 1.159026e-05 | 5.979514e-05 | 1.821124e-06 | 3.480607e-06 | -3.67036e-06 | -6.032168e-06 | 8.226877e-06 | -1.799141e-06 | -8.558626e-06 | 3.417204e-05 |
| jpeg_compression_1 | mlp_selected:B_minus_A | -0.002233731 | -0.001481624 | -0.001497128 | -0.00108639 | -0.0009122671 | -0.001173245 | -0.001669154 | -0.001887411 | -0.0009208865 | -0.000671981 |
| jpeg_compression_1 | mlp_selected:C_minus_B | -6.441069e-05 | 0.0002661841 | -0.0001429219 | 0.0001234909 | 3.347119e-05 | 2.152151e-05 | 0.0001532284 | 0.0001250878 | -4.570494e-05 | -3.188531e-06 |
| jpeg_compression_1 | mlp_selected:D_minus_C | 2.559979e-05 | -0.0002348836 | 0.0001443291 | 8.891904e-05 | 2.992741e-05 | -2.04175e-05 | -5.949108e-05 | 6.614282e-05 | 8.073389e-05 | 3.80021e-05 |
| jpeg_compression_3 | lr:B_minus_A | -0.001515736 | -0.001118462 | -0.001462351 | -0.001857239 | -0.001070559 | -0.0001301492 | -0.0009740019 | -0.0005679328 | -0.0007298327 | -0.0002616399 |
| jpeg_compression_3 | lr:C_minus_B | 0.0005162619 | 0.0001757781 | 0.0001779295 | 0.0005601959 | 0.0001049918 | 0.0003337263 | 3.15371e-05 | -1.729044e-05 | 0.000161401 | 3.491897e-05 |
| jpeg_compression_3 | lr:D_minus_C | 2.190003e-05 | 0.00011352 | -5.266719e-05 | -8.492197e-06 | -5.53602e-06 | 1.645202e-05 | -1.50777e-05 | -1.80846e-05 | -1.683968e-06 | 8.624708e-05 |
| jpeg_compression_3 | mlp_selected:B_minus_A | -0.001390655 | -0.0008753162 | -0.001347031 | -0.001606491 | -0.0006697846 | -4.85374e-05 | -0.001092526 | -0.0009605354 | -0.000929329 | -0.0006870884 |
| jpeg_compression_3 | mlp_selected:C_minus_B | -8.553095e-05 | 0.0006697708 | 5.386439e-05 | 0.0004022132 | -0.0002636436 | -0.0001396276 | 0.0002205531 | 0.0001830181 | 7.560207e-05 | 0.0004833665 |
| jpeg_compression_3 | mlp_selected:D_minus_C | 5.966451e-05 | -0.0003609381 | -0.0001495942 | 0.0002184062 | -0.0001757367 | -1.508453e-05 | -6.016468e-05 | 0.0001054667 | -8.584713e-05 | -0.0003092565 |
| jpeg_compression_5 | lr:B_minus_A | -0.001663604 | -0.002735874 | -0.00274971 | -0.003043526 | -0.001520241 | -0.002617837 | -0.003454864 | -0.001736884 | -0.0009705417 | -0.001489768 |
| jpeg_compression_5 | lr:C_minus_B | 0.0006620818 | 0.0003072183 | -0.0001416594 | 0.0005470645 | 0.0002681111 | 0.0006824838 | -8.153084e-06 | 0.0007136367 | 0.0002128668 | 0.0001354163 |
| jpeg_compression_5 | lr:D_minus_C | 6.078654e-05 | 9.285115e-06 | 1.443971e-05 | -3.882232e-05 | -3.14311e-05 | 4.446385e-06 | 8.986085e-06 | -2.05657e-05 | 7.785121e-06 | 1.569279e-05 |
| jpeg_compression_5 | mlp_selected:B_minus_A | -0.001531622 | -0.001956321 | -0.002459213 | -0.002748687 | -0.001257161 | -0.002046472 | -0.00279539 | -0.001699412 | -0.0008124545 | -0.001880811 |
| jpeg_compression_5 | mlp_selected:C_minus_B | -8.126284e-05 | 0.001085081 | -7.967765e-05 | 0.0006596584 | -0.0003925294 | 0.0002650201 | 8.491168e-05 | 0.0002746243 | 0.0002416185 | 0.001122008 |
| jpeg_compression_5 | mlp_selected:D_minus_C | 0.0001064162 | -0.0009466251 | 3.777002e-05 | -4.773628e-05 | 4.730586e-05 | -5.653938e-05 | 9.701613e-05 | -0.0002112135 | -6.225074e-05 | -0.000969984 |
| pooled_source_clustered | lr:B_minus_A | -0.0003725158 | -0.0006813869 | 0.005333635 | -0.005032062 | -0.002040348 | 0.001329129 | -0.0001363397 | 0.003457695 | 0.002897384 | 0.001273486 |
| pooled_source_clustered | lr:C_minus_B | 0.0005608405 | 0.000126332 | -0.0002382007 | 0.0009022004 | 0.000368198 | 0.0001798702 | 1.052896e-05 | -0.001247858 | 0.0002114678 | 0.0002580544 |
| pooled_source_clustered | lr:D_minus_C | 0.0001034022 | 0.0001483772 | 3.745604e-05 | -8.833216e-06 | -9.480957e-06 | 2.388882e-05 | 2.721796e-06 | -3.739254e-05 | -5.804165e-06 | 0.000135308 |
| pooled_source_clustered | mlp_selected:B_minus_A | -0.0009035347 | -0.001887043 | 0.002575873 | -0.00349587 | -0.001169491 | 0.0004580341 | -0.0005951237 | 0.001135607 | 0.001522801 | 0.0001732319 |
| pooled_source_clustered | mlp_selected:C_minus_B | -0.0001587967 | 0.000423843 | -0.0009976385 | 0.0005921536 | -0.0006150366 | -5.225841e-05 | -5.211908e-06 | 0.0005166233 | -0.000440035 | -0.00033754 |
| pooled_source_clustered | mlp_selected:D_minus_C | 0.0001784876 | -6.074774e-05 | -2.417968e-05 | 0.0002290528 | 5.178335e-05 | -0.0001308217 | 5.966014e-05 | -0.0004091251 | 9.631726e-05 | 0.0005531357 |

#### Original operating-point latency

Artifact: `results/final/latency.csv`. Floating-point values are rounded to seven significant digits.

| operation | batch_size | median_ms | p10_ms | p90_ms | median_ms_per_image |
| --- | --- | --- | --- | --- | --- |
| single_network | 1 | 1.949525 | 1.937217 | 1.961245 | 1.949525 |
| ensemble_logits | 1 | 5.825538 | 5.804673 | 5.873634 | 5.825538 |
| ensemble_logits_and_features | 1 | 5.797814 | 5.769799 | 5.865066 | 5.797814 |
| novelty_and_output_features | 1 | 0.9835181 | 0.9758836 | 1.005108 | 0.9835181 |
| all_16_detectors | 1 | 7.90197 | 7.830162 | 7.988689 | 7.90197 |
| ensemble_features_all_detectors | 1 | 15.13101 | 15.07274 | 15.29429 | 15.13101 |
| ensemble_features_C_mlp | 1 | 7.453178 | 7.356556 | 7.529819 | 7.453178 |
| C_lr_detector | 1 | 0.9395326 | 0.93129 | 0.9504361 | 0.9395326 |
| C_mlp_selected_detector | 1 | 0.324951 | 0.3155646 | 0.3344543 | 0.324951 |
| single_network | 128 | 10.08873 | 9.999483 | 10.46451 | 0.07881818 |
| ensemble_logits | 128 | 30.08852 | 30.00171 | 30.23836 | 0.2350666 |
| ensemble_logits_and_features | 128 | 30.13564 | 30.07272 | 30.33865 | 0.2354347 |
| novelty_and_output_features | 128 | 1.220349 | 1.213009 | 1.25206 | 0.009533978 |
| all_16_detectors | 128 | 7.621394 | 7.567959 | 7.842638 | 0.05954214 |
| ensemble_features_all_detectors | 128 | 39.23621 | 38.96506 | 39.60337 | 0.3065329 |
| ensemble_features_C_mlp | 128 | 31.96151 | 31.81423 | 32.21813 | 0.2496993 |
| C_lr_detector | 128 | 0.9315079 | 0.9272298 | 0.9489661 | 0.007277406 |
| C_mlp_selected_detector | 128 | 0.345856 | 0.3373092 | 0.366351 | 0.002702 |

#### Exploratory member-swap contrasts

Artifact: `results/member_swap/summary.csv`. Floating-point values are rounded to seven significant digits.

| subset | model | reference | delta_aurc | delta_aurc_lo | delta_aurc_hi | delta_aurc_wins | delta_errors90 | delta_errors90_lo | delta_errors90_hi | delta_errors90_wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | mean | margin | -0.0001221824 | -0.0002342056 | -2.325928e-05 | 6 | -8.9 | -12.7 | -5.2 | 10 |
| all | mean | outputs | -0.0001582851 | -0.0002814932 | -4.59076e-05 | 8 | -6.8 | -9.9 | -3.9 | 9 |
| all | mean | single | -0.0002550335 | -0.0003416475 | -0.0001668642 | 10 | -6.9 | -9.7 | -4.3 | 10 |
| all | outputs | margin | 3.610273e-05 | 1.322474e-05 | 5.977191e-05 | 3 | -2.1 | -5.7 | 2.4 | 8 |
| all | single | margin | 0.0001328511 | 1.995232e-05 | 0.000251276 | 3 | -2 | -4.8 | 0.5 | 5 |
| all | single | outputs | 9.674835e-05 | -1.719559e-05 | 0.0002199649 | 5 | 0.1 | -3 | 2.7 | 4 |
| confident_unanimous | mean | margin | -5.641836e-05 | -0.0001818789 | 5.395184e-05 | 6 | -1.5 | -2.5 | -0.2 | 8 |
| confident_unanimous | mean | outputs | -0.0001257589 | -0.0002626974 | -2.248638e-06 | 6 | -1.2 | -2.5 | 0.2 | 8 |
| confident_unanimous | mean | single | -0.000239881 | -0.0003370912 | -0.0001451662 | 10 | -1.2 | -2.7 | 0.4 | 6 |
| confident_unanimous | outputs | margin | 6.93405e-05 | 5.184493e-05 | 9.069412e-05 | 0 | -0.3 | -1.2 | 0.6 | 5 |
| confident_unanimous | single | margin | 0.0001834627 | 5.52343e-05 | 0.0003172704 | 2 | -0.3 | -2 | 1.2 | 4 |
| confident_unanimous | single | outputs | 0.0001141222 | -2.415891e-05 | 0.0002583626 | 4 | 0 | -1.6 | 1.6 | 5 |

#### Ten-ensemble mean absolute performance across conditions

Artifact: `results/replication_analysis/metric_summary.csv`.

| condition | detector | metric | mean | std |
| --- | --- | --- | --- | --- |
| clean | A_lr | aurc | 0.005364635 | 0.0002962418 |
| clean | A_lr | auroc | 0.9354567 | 0.003706341 |
| clean | A_mlp_11 | aurc | 0.005329632 | 0.0003002662 |
| clean | A_mlp_11 | auroc | 0.9360792 | 0.004004188 |
| clean | A_mlp_22 | aurc | 0.005337345 | 0.0003003803 |
| clean | A_mlp_22 | auroc | 0.9360047 | 0.003892166 |
| clean | A_mlp_33 | aurc | 0.005340989 | 0.0002995039 |
| clean | A_mlp_33 | auroc | 0.9359238 | 0.003934234 |
| clean | A_mlp_selected | aurc | 0.005339059 | 0.0003029998 |
| clean | A_mlp_selected | auroc | 0.9359809 | 0.00390808 |
| clean | B_lr | aurc | 0.005255536 | 0.0002057465 |
| clean | B_lr | auroc | 0.9365233 | 0.003698612 |
| clean | B_mlp_11 | aurc | 0.005173094 | 0.0002030193 |
| clean | B_mlp_11 | auroc | 0.9378528 | 0.003884034 |
| clean | B_mlp_22 | aurc | 0.005189952 | 0.0002049289 |
| clean | B_mlp_22 | auroc | 0.9375587 | 0.004042052 |
| clean | B_mlp_33 | aurc | 0.005181617 | 0.0002052948 |
| clean | B_mlp_33 | auroc | 0.9377229 | 0.003893833 |
| clean | B_mlp_selected | aurc | 0.005177873 | 0.0002023306 |
| clean | B_mlp_selected | auroc | 0.9377849 | 0.003867 |
| clean | C_lr | aurc | 0.005266779 | 0.0002060822 |
| clean | C_lr | auroc | 0.9363723 | 0.003706247 |
| clean | C_mlp_11 | aurc | 0.005252715 | 0.0002208151 |
| clean | C_mlp_11 | auroc | 0.9366668 | 0.003356376 |
| clean | C_mlp_22 | aurc | 0.005221611 | 0.000197688 |
| clean | C_mlp_22 | auroc | 0.937194 | 0.003602498 |
| clean | C_mlp_33 | aurc | 0.005224031 | 0.0001911339 |
| clean | C_mlp_33 | auroc | 0.9369206 | 0.003557765 |
| clean | C_mlp_selected | aurc | 0.005215074 | 0.0002020498 |
| clean | C_mlp_selected | auroc | 0.9370984 | 0.003695578 |
| clean | D_lr | aurc | 0.005268954 | 0.0002068151 |
| clean | D_lr | auroc | 0.9363488 | 0.003665803 |
| clean | D_mlp_11 | aurc | 0.005230514 | 0.0002032717 |
| clean | D_mlp_11 | auroc | 0.9371552 | 0.003601065 |
| clean | D_mlp_22 | aurc | 0.005248296 | 0.0002810611 |
| clean | D_mlp_22 | auroc | 0.936916 | 0.003862089 |
| clean | D_mlp_33 | aurc | 0.005239485 | 0.0002219334 |
| clean | D_mlp_33 | auroc | 0.9368607 | 0.003652249 |
| clean | D_mlp_selected | aurc | 0.005214559 | 0.0002142949 |
| clean | D_mlp_selected | auroc | 0.9373927 | 0.003788527 |
| clean | confidence | aurc | 0.005324923 | 0.000304069 |
| clean | confidence | auroc | 0.9361451 | 0.003870153 |
| clean | entropy | aurc | 0.005425789 | 0.000303514 |
| clean | entropy | auroc | 0.9344586 | 0.003595249 |
| clean | margin | aurc | 0.005299962 | 0.0002864386 |
| clean | margin | auroc | 0.9361431 | 0.003842866 |
| clean | mutual_information | aurc | 0.00583107 | 0.0003891427 |
| clean | mutual_information | auroc | 0.9267668 | 0.004273282 |
| clean | temperature_confidence | aurc | 0.005369334 | 0.0003112147 |
| clean | temperature_confidence | auroc | 0.9359927 | 0.003916288 |
| gaussian_noise_1 | A_lr | aurc | 0.0513574 | 0.003219147 |
| gaussian_noise_1 | A_lr | auroc | 0.858988 | 0.005691296 |
| gaussian_noise_1 | A_mlp_11 | aurc | 0.05117011 | 0.003165452 |
| gaussian_noise_1 | A_mlp_11 | auroc | 0.860022 | 0.005573605 |
| gaussian_noise_1 | A_mlp_22 | aurc | 0.05120237 | 0.003254464 |
| gaussian_noise_1 | A_mlp_22 | auroc | 0.8599609 | 0.005712208 |
| gaussian_noise_1 | A_mlp_33 | aurc | 0.05117908 | 0.003177519 |
| gaussian_noise_1 | A_mlp_33 | auroc | 0.8599825 | 0.005513656 |
| gaussian_noise_1 | A_mlp_selected | aurc | 0.05113828 | 0.003220337 |
| gaussian_noise_1 | A_mlp_selected | auroc | 0.8602232 | 0.005678554 |
| gaussian_noise_1 | B_lr | aurc | 0.05277064 | 0.002929269 |
| gaussian_noise_1 | B_lr | auroc | 0.8544916 | 0.006073838 |
| gaussian_noise_1 | B_mlp_11 | aurc | 0.0516562 | 0.002994543 |
| gaussian_noise_1 | B_mlp_11 | auroc | 0.85916 | 0.005235618 |
| gaussian_noise_1 | B_mlp_22 | aurc | 0.05168147 | 0.00293228 |
| gaussian_noise_1 | B_mlp_22 | auroc | 0.8591487 | 0.005078354 |
| gaussian_noise_1 | B_mlp_33 | aurc | 0.05166255 | 0.003001798 |
| gaussian_noise_1 | B_mlp_33 | auroc | 0.8592778 | 0.005207153 |
| gaussian_noise_1 | B_mlp_selected | aurc | 0.05166775 | 0.003006896 |
| gaussian_noise_1 | B_mlp_selected | auroc | 0.85919 | 0.005162363 |
| gaussian_noise_1 | C_lr | aurc | 0.05273393 | 0.002793843 |
| gaussian_noise_1 | C_lr | auroc | 0.8542553 | 0.005534097 |
| gaussian_noise_1 | C_mlp_11 | aurc | 0.05146916 | 0.003055207 |
| gaussian_noise_1 | C_mlp_11 | auroc | 0.859569 | 0.005348534 |
| gaussian_noise_1 | C_mlp_22 | aurc | 0.05144556 | 0.003098807 |
| gaussian_noise_1 | C_mlp_22 | auroc | 0.8599252 | 0.005595636 |
| gaussian_noise_1 | C_mlp_33 | aurc | 0.05147283 | 0.003111122 |
| gaussian_noise_1 | C_mlp_33 | auroc | 0.8598257 | 0.005548534 |
| gaussian_noise_1 | C_mlp_selected | aurc | 0.05142865 | 0.003080731 |
| gaussian_noise_1 | C_mlp_selected | auroc | 0.8599796 | 0.005491388 |
| gaussian_noise_1 | D_lr | aurc | 0.05274513 | 0.00278395 |
| gaussian_noise_1 | D_lr | auroc | 0.8542476 | 0.005539472 |
| gaussian_noise_1 | D_mlp_11 | aurc | 0.05137566 | 0.003022513 |
| gaussian_noise_1 | D_mlp_11 | auroc | 0.8602591 | 0.005327033 |
| gaussian_noise_1 | D_mlp_22 | aurc | 0.05152437 | 0.002970873 |
| gaussian_noise_1 | D_mlp_22 | auroc | 0.8595601 | 0.005068142 |
| gaussian_noise_1 | D_mlp_33 | aurc | 0.05150406 | 0.002954 |
| gaussian_noise_1 | D_mlp_33 | auroc | 0.8595001 | 0.005092655 |
| gaussian_noise_1 | D_mlp_selected | aurc | 0.0514114 | 0.002972718 |
| gaussian_noise_1 | D_mlp_selected | auroc | 0.8601416 | 0.005210033 |
| gaussian_noise_3 | A_lr | aurc | 0.4498511 | 0.03077018 |
| gaussian_noise_3 | A_lr | auroc | 0.6723216 | 0.0202542 |
| gaussian_noise_3 | A_mlp_11 | aurc | 0.4497444 | 0.03131742 |
| gaussian_noise_3 | A_mlp_11 | auroc | 0.6730877 | 0.0216332 |
| gaussian_noise_3 | A_mlp_22 | aurc | 0.44974 | 0.03110264 |
| gaussian_noise_3 | A_mlp_22 | auroc | 0.6730806 | 0.02100695 |
| gaussian_noise_3 | A_mlp_33 | aurc | 0.4494648 | 0.0311405 |
| gaussian_noise_3 | A_mlp_33 | auroc | 0.6734996 | 0.02163909 |
| gaussian_noise_3 | A_mlp_selected | aurc | 0.4494235 | 0.03120458 |
| gaussian_noise_3 | A_mlp_selected | auroc | 0.6735989 | 0.02160549 |
| gaussian_noise_3 | B_lr | aurc | 0.4594677 | 0.03112872 |
| gaussian_noise_3 | B_lr | auroc | 0.6618275 | 0.02477593 |
| gaussian_noise_3 | B_mlp_11 | aurc | 0.4551568 | 0.03103704 |
| gaussian_noise_3 | B_mlp_11 | auroc | 0.6688599 | 0.02338303 |
| gaussian_noise_3 | B_mlp_22 | aurc | 0.4555705 | 0.03086347 |
| gaussian_noise_3 | B_mlp_22 | auroc | 0.6684093 | 0.02274154 |
| gaussian_noise_3 | B_mlp_33 | aurc | 0.4552377 | 0.03105373 |
| gaussian_noise_3 | B_mlp_33 | auroc | 0.6690412 | 0.02308029 |
| gaussian_noise_3 | B_mlp_selected | aurc | 0.455168 | 0.03107843 |
| gaussian_noise_3 | B_mlp_selected | auroc | 0.6690032 | 0.02307815 |
| gaussian_noise_3 | C_lr | aurc | 0.4591289 | 0.03027019 |
| gaussian_noise_3 | C_lr | auroc | 0.6617521 | 0.02347534 |
| gaussian_noise_3 | C_mlp_11 | aurc | 0.4543118 | 0.03176268 |
| gaussian_noise_3 | C_mlp_11 | auroc | 0.6707489 | 0.02283481 |
| gaussian_noise_3 | C_mlp_22 | aurc | 0.4547422 | 0.03152054 |
| gaussian_noise_3 | C_mlp_22 | auroc | 0.6703002 | 0.02313928 |
| gaussian_noise_3 | C_mlp_33 | aurc | 0.4538914 | 0.03174466 |
| gaussian_noise_3 | C_mlp_33 | auroc | 0.6716504 | 0.02336406 |
| gaussian_noise_3 | C_mlp_selected | aurc | 0.4540714 | 0.03167694 |
| gaussian_noise_3 | C_mlp_selected | auroc | 0.6710212 | 0.02299092 |
| gaussian_noise_3 | D_lr | aurc | 0.4592222 | 0.03025028 |
| gaussian_noise_3 | D_lr | auroc | 0.661691 | 0.0234078 |
| gaussian_noise_3 | D_mlp_11 | aurc | 0.4547262 | 0.03175546 |
| gaussian_noise_3 | D_mlp_11 | auroc | 0.6700381 | 0.02305962 |
| gaussian_noise_3 | D_mlp_22 | aurc | 0.4543333 | 0.03163275 |
| gaussian_noise_3 | D_mlp_22 | auroc | 0.6707549 | 0.02266115 |
| gaussian_noise_3 | D_mlp_33 | aurc | 0.4542204 | 0.03165047 |
| gaussian_noise_3 | D_mlp_33 | auroc | 0.67059 | 0.02311808 |
| gaussian_noise_3 | D_mlp_selected | aurc | 0.4547525 | 0.031247 |
| gaussian_noise_3 | D_mlp_selected | auroc | 0.6698781 | 0.02273842 |
| gaussian_noise_5 | A_lr | aurc | 0.6103736 | 0.02775373 |
| gaussian_noise_5 | A_lr | auroc | 0.6524223 | 0.02365561 |
| gaussian_noise_5 | A_mlp_11 | aurc | 0.6107599 | 0.02821104 |
| gaussian_noise_5 | A_mlp_11 | auroc | 0.6519622 | 0.02368952 |
| gaussian_noise_5 | A_mlp_22 | aurc | 0.6109112 | 0.02808846 |
| gaussian_noise_5 | A_mlp_22 | auroc | 0.6513599 | 0.02314064 |
| gaussian_noise_5 | A_mlp_33 | aurc | 0.6105709 | 0.02827383 |
| gaussian_noise_5 | A_mlp_33 | auroc | 0.6517227 | 0.02362106 |
| gaussian_noise_5 | A_mlp_selected | aurc | 0.6104437 | 0.02829856 |
| gaussian_noise_5 | A_mlp_selected | auroc | 0.6518513 | 0.02364412 |
| gaussian_noise_5 | B_lr | aurc | 0.6159887 | 0.02829583 |
| gaussian_noise_5 | B_lr | auroc | 0.6451625 | 0.02658269 |
| gaussian_noise_5 | B_mlp_11 | aurc | 0.6135559 | 0.02816058 |
| gaussian_noise_5 | B_mlp_11 | auroc | 0.6499683 | 0.0250648 |
| gaussian_noise_5 | B_mlp_22 | aurc | 0.6138183 | 0.02803631 |
| gaussian_noise_5 | B_mlp_22 | auroc | 0.6499281 | 0.0242949 |
| gaussian_noise_5 | B_mlp_33 | aurc | 0.6135405 | 0.02817962 |
| gaussian_noise_5 | B_mlp_33 | auroc | 0.6502057 | 0.02435449 |
| gaussian_noise_5 | B_mlp_selected | aurc | 0.6135408 | 0.02814336 |
| gaussian_noise_5 | B_mlp_selected | auroc | 0.6500377 | 0.02433115 |
| gaussian_noise_5 | C_lr | aurc | 0.6161585 | 0.02768184 |
| gaussian_noise_5 | C_lr | auroc | 0.6445529 | 0.02638422 |
| gaussian_noise_5 | C_mlp_11 | aurc | 0.6132113 | 0.02816334 |
| gaussian_noise_5 | C_mlp_11 | auroc | 0.652043 | 0.02289824 |
| gaussian_noise_5 | C_mlp_22 | aurc | 0.6133451 | 0.02795623 |
| gaussian_noise_5 | C_mlp_22 | auroc | 0.6518461 | 0.02433709 |
| gaussian_noise_5 | C_mlp_33 | aurc | 0.612652 | 0.02821323 |
| gaussian_noise_5 | C_mlp_33 | auroc | 0.6530477 | 0.02404504 |
| gaussian_noise_5 | C_mlp_selected | aurc | 0.6128246 | 0.02809403 |
| gaussian_noise_5 | C_mlp_selected | auroc | 0.652359 | 0.02372221 |
| gaussian_noise_5 | D_lr | aurc | 0.6162446 | 0.02769466 |
| gaussian_noise_5 | D_lr | auroc | 0.6445367 | 0.02623574 |
| gaussian_noise_5 | D_mlp_11 | aurc | 0.6136181 | 0.02804397 |
| gaussian_noise_5 | D_mlp_11 | auroc | 0.6511527 | 0.02352664 |
| gaussian_noise_5 | D_mlp_22 | aurc | 0.6130245 | 0.02802681 |
| gaussian_noise_5 | D_mlp_22 | auroc | 0.6521571 | 0.02323338 |
| gaussian_noise_5 | D_mlp_33 | aurc | 0.6131923 | 0.02813792 |
| gaussian_noise_5 | D_mlp_33 | auroc | 0.6516606 | 0.02346505 |
| gaussian_noise_5 | D_mlp_selected | aurc | 0.6135062 | 0.02790265 |
| gaussian_noise_5 | D_mlp_selected | auroc | 0.6507308 | 0.02378518 |
| jpeg_compression_1 | A_lr | aurc | 0.02536185 | 0.0007445135 |
| jpeg_compression_1 | A_lr | auroc | 0.8851167 | 0.004003417 |
| jpeg_compression_1 | A_mlp_11 | aurc | 0.02522693 | 0.0007301119 |
| jpeg_compression_1 | A_mlp_11 | auroc | 0.886176 | 0.003993515 |
| jpeg_compression_1 | A_mlp_22 | aurc | 0.02525126 | 0.0007068752 |
| jpeg_compression_1 | A_mlp_22 | auroc | 0.8860451 | 0.0037806 |
| jpeg_compression_1 | A_mlp_33 | aurc | 0.02526065 | 0.0007308369 |
| jpeg_compression_1 | A_mlp_33 | auroc | 0.8859682 | 0.004002227 |
| jpeg_compression_1 | A_mlp_selected | aurc | 0.02524221 | 0.0007480147 |
| jpeg_compression_1 | A_mlp_selected | auroc | 0.8861455 | 0.004000375 |
| jpeg_compression_1 | B_lr | aurc | 0.02409261 | 0.0004260407 |
| jpeg_compression_1 | B_lr | auroc | 0.8884103 | 0.003157403 |
| jpeg_compression_1 | B_mlp_11 | aurc | 0.02389505 | 0.0004095762 |
| jpeg_compression_1 | B_mlp_11 | auroc | 0.889809 | 0.003168923 |
| jpeg_compression_1 | B_mlp_22 | aurc | 0.02393409 | 0.0004215171 |
| jpeg_compression_1 | B_mlp_22 | auroc | 0.8895281 | 0.003095367 |
| jpeg_compression_1 | B_mlp_33 | aurc | 0.02388987 | 0.0004016934 |
| jpeg_compression_1 | B_mlp_33 | auroc | 0.8898494 | 0.003081896 |
| jpeg_compression_1 | B_mlp_selected | aurc | 0.02388883 | 0.000404286 |
| jpeg_compression_1 | B_mlp_selected | auroc | 0.8898529 | 0.003139966 |
| jpeg_compression_1 | C_lr | aurc | 0.02417457 | 0.0004312175 |
| jpeg_compression_1 | C_lr | auroc | 0.8876983 | 0.00349771 |
| jpeg_compression_1 | C_mlp_11 | aurc | 0.02400912 | 0.0004418445 |
| jpeg_compression_1 | C_mlp_11 | auroc | 0.8889076 | 0.003336764 |
| jpeg_compression_1 | C_mlp_22 | aurc | 0.02397334 | 0.0004288301 |
| jpeg_compression_1 | C_mlp_22 | auroc | 0.889248 | 0.003442045 |
| jpeg_compression_1 | C_mlp_33 | aurc | 0.02395642 | 0.0004367681 |
| jpeg_compression_1 | C_mlp_33 | auroc | 0.8892217 | 0.002713683 |
| jpeg_compression_1 | C_mlp_selected | aurc | 0.02393551 | 0.0004318938 |
| jpeg_compression_1 | C_mlp_selected | auroc | 0.8894364 | 0.002857594 |
| jpeg_compression_1 | D_lr | aurc | 0.02418447 | 0.0004356906 |
| jpeg_compression_1 | D_lr | auroc | 0.887616 | 0.003510574 |
| jpeg_compression_1 | D_mlp_11 | aurc | 0.02399261 | 0.0004671346 |
| jpeg_compression_1 | D_mlp_11 | auroc | 0.8891702 | 0.00330594 |
| jpeg_compression_1 | D_mlp_22 | aurc | 0.02404421 | 0.0002400635 |
| jpeg_compression_1 | D_mlp_22 | auroc | 0.8886771 | 0.002997064 |
| jpeg_compression_1 | D_mlp_33 | aurc | 0.02401953 | 0.0004717223 |
| jpeg_compression_1 | D_mlp_33 | auroc | 0.8887911 | 0.003238078 |
| jpeg_compression_1 | D_mlp_selected | aurc | 0.02395139 | 0.0004268387 |
| jpeg_compression_1 | D_mlp_selected | auroc | 0.8893374 | 0.003091816 |
| jpeg_compression_3 | A_lr | aurc | 0.05356905 | 0.001292396 |
| jpeg_compression_3 | A_lr | auroc | 0.847488 | 0.003391398 |
| jpeg_compression_3 | A_mlp_11 | aurc | 0.05337547 | 0.00141365 |
| jpeg_compression_3 | A_mlp_11 | auroc | 0.84858 | 0.003734893 |
| jpeg_compression_3 | A_mlp_22 | aurc | 0.05337808 | 0.001421212 |
| jpeg_compression_3 | A_mlp_22 | auroc | 0.8486569 | 0.003778061 |
| jpeg_compression_3 | A_mlp_33 | aurc | 0.05342827 | 0.00119508 |
| jpeg_compression_3 | A_mlp_33 | auroc | 0.8483082 | 0.003164286 |
| jpeg_compression_3 | A_mlp_selected | aurc | 0.05336616 | 0.001410068 |
| jpeg_compression_3 | A_mlp_selected | auroc | 0.8486513 | 0.003750223 |
| jpeg_compression_3 | B_lr | aurc | 0.05260026 | 0.001055374 |
| jpeg_compression_3 | B_lr | auroc | 0.8510966 | 0.002819267 |
| jpeg_compression_3 | B_mlp_11 | aurc | 0.0524209 | 0.001126622 |
| jpeg_compression_3 | B_mlp_11 | auroc | 0.8517516 | 0.003334489 |
| jpeg_compression_3 | B_mlp_22 | aurc | 0.05250592 | 0.001133804 |
| jpeg_compression_3 | B_mlp_22 | auroc | 0.8513776 | 0.00305543 |
| jpeg_compression_3 | B_mlp_33 | aurc | 0.05241754 | 0.001111267 |
| jpeg_compression_3 | B_mlp_33 | auroc | 0.8518058 | 0.003358781 |
| jpeg_compression_3 | B_mlp_selected | aurc | 0.05240543 | 0.001111264 |
| jpeg_compression_3 | B_mlp_selected | auroc | 0.8518444 | 0.003329764 |
| jpeg_compression_3 | C_lr | aurc | 0.05280821 | 0.0009752098 |
| jpeg_compression_3 | C_lr | auroc | 0.8501044 | 0.002838056 |
| jpeg_compression_3 | C_mlp_11 | aurc | 0.05275522 | 0.001221994 |
| jpeg_compression_3 | C_mlp_11 | auroc | 0.8498939 | 0.003944889 |
| jpeg_compression_3 | C_mlp_22 | aurc | 0.05255178 | 0.001198469 |
| jpeg_compression_3 | C_mlp_22 | auroc | 0.851124 | 0.003664239 |
| jpeg_compression_3 | C_mlp_33 | aurc | 0.05263834 | 0.001237652 |
| jpeg_compression_3 | C_mlp_33 | auroc | 0.8503735 | 0.003428844 |
| jpeg_compression_3 | C_mlp_selected | aurc | 0.05256539 | 0.001235449 |
| jpeg_compression_3 | C_mlp_selected | auroc | 0.8507127 | 0.003432874 |
| jpeg_compression_3 | D_lr | aurc | 0.05282187 | 0.0009658303 |
| jpeg_compression_3 | D_lr | auroc | 0.8500702 | 0.002758354 |
| jpeg_compression_3 | D_mlp_11 | aurc | 0.05254527 | 0.001222881 |
| jpeg_compression_3 | D_mlp_11 | auroc | 0.8512062 | 0.003645986 |
| jpeg_compression_3 | D_mlp_22 | aurc | 0.05263837 | 0.001151968 |
| jpeg_compression_3 | D_mlp_22 | auroc | 0.8505645 | 0.003778766 |
| jpeg_compression_3 | D_mlp_33 | aurc | 0.05267934 | 0.001303462 |
| jpeg_compression_3 | D_mlp_33 | auroc | 0.8502568 | 0.004088254 |
| jpeg_compression_3 | D_mlp_selected | aurc | 0.05248808 | 0.001241454 |
| jpeg_compression_3 | D_mlp_selected | auroc | 0.8514091 | 0.003522847 |
| jpeg_compression_5 | A_lr | aurc | 0.08950412 | 0.002710077 |
| jpeg_compression_5 | A_lr | auroc | 0.8161455 | 0.001991216 |
| jpeg_compression_5 | A_mlp_11 | aurc | 0.08917443 | 0.002745572 |
| jpeg_compression_5 | A_mlp_11 | auroc | 0.8176766 | 0.003011058 |
| jpeg_compression_5 | A_mlp_22 | aurc | 0.08920482 | 0.002811726 |
| jpeg_compression_5 | A_mlp_22 | auroc | 0.817693 | 0.002959039 |
| jpeg_compression_5 | A_mlp_33 | aurc | 0.08918406 | 0.002651959 |
| jpeg_compression_5 | A_mlp_33 | auroc | 0.8175823 | 0.002678528 |
| jpeg_compression_5 | A_mlp_selected | aurc | 0.0891286 | 0.002762051 |
| jpeg_compression_5 | A_mlp_selected | auroc | 0.8178708 | 0.002880433 |
| jpeg_compression_5 | B_lr | aurc | 0.08730583 | 0.002649635 |
| jpeg_compression_5 | B_lr | auroc | 0.8214937 | 0.002826216 |
| jpeg_compression_5 | B_mlp_11 | aurc | 0.08716495 | 0.002702982 |
| jpeg_compression_5 | B_mlp_11 | auroc | 0.8216006 | 0.003351346 |
| jpeg_compression_5 | B_mlp_22 | aurc | 0.08731328 | 0.00272174 |
| jpeg_compression_5 | B_mlp_22 | auroc | 0.821109 | 0.003268074 |
| jpeg_compression_5 | B_mlp_33 | aurc | 0.08722377 | 0.002717762 |
| jpeg_compression_5 | B_mlp_33 | auroc | 0.8214225 | 0.003107092 |
| jpeg_compression_5 | B_mlp_selected | aurc | 0.08720985 | 0.002730213 |
| jpeg_compression_5 | B_mlp_selected | auroc | 0.8214601 | 0.003180748 |
| jpeg_compression_5 | C_lr | aurc | 0.08764374 | 0.002600832 |
| jpeg_compression_5 | C_lr | auroc | 0.8200861 | 0.002743381 |
| jpeg_compression_5 | C_mlp_11 | aurc | 0.08774972 | 0.002644709 |
| jpeg_compression_5 | C_mlp_11 | auroc | 0.8190892 | 0.003346687 |
| jpeg_compression_5 | C_mlp_22 | aurc | 0.08742446 | 0.002734906 |
| jpeg_compression_5 | C_mlp_22 | auroc | 0.8205158 | 0.003208017 |
| jpeg_compression_5 | C_mlp_33 | aurc | 0.08759535 | 0.002725965 |
| jpeg_compression_5 | C_mlp_33 | auroc | 0.8196213 | 0.002924235 |
| jpeg_compression_5 | C_mlp_selected | aurc | 0.08752779 | 0.002675082 |
| jpeg_compression_5 | C_mlp_selected | auroc | 0.8198946 | 0.002909304 |
| jpeg_compression_5 | D_lr | aurc | 0.0876468 | 0.002596841 |
| jpeg_compression_5 | D_lr | auroc | 0.8200731 | 0.002701718 |
| jpeg_compression_5 | D_mlp_11 | aurc | 0.08742713 | 0.002770198 |
| jpeg_compression_5 | D_mlp_11 | auroc | 0.8205816 | 0.003411605 |
| jpeg_compression_5 | D_mlp_22 | aurc | 0.08761294 | 0.002386294 |
| jpeg_compression_5 | D_mlp_22 | auroc | 0.8197053 | 0.002306469 |
| jpeg_compression_5 | D_mlp_33 | aurc | 0.08761709 | 0.002703301 |
| jpeg_compression_5 | D_mlp_33 | auroc | 0.8196331 | 0.003743818 |
| jpeg_compression_5 | D_mlp_selected | aurc | 0.08732721 | 0.002698747 |
| jpeg_compression_5 | D_mlp_selected | auroc | 0.8208348 | 0.003349093 |
| motion_blur_1 | A_lr | aurc | 0.01538111 | 0.0007981726 |
| motion_blur_1 | A_lr | auroc | 0.9029142 | 0.003968142 |
| motion_blur_1 | A_mlp_11 | aurc | 0.01522347 | 0.0007776787 |
| motion_blur_1 | A_mlp_11 | auroc | 0.9045025 | 0.00351421 |
| motion_blur_1 | A_mlp_22 | aurc | 0.01523772 | 0.0007772297 |
| motion_blur_1 | A_mlp_22 | auroc | 0.9044036 | 0.00366773 |
| motion_blur_1 | A_mlp_33 | aurc | 0.01526794 | 0.0007790829 |
| motion_blur_1 | A_mlp_33 | auroc | 0.9041395 | 0.003989581 |
| motion_blur_1 | A_mlp_selected | aurc | 0.01523263 | 0.0007792841 |
| motion_blur_1 | A_mlp_selected | auroc | 0.904508 | 0.003585112 |
| motion_blur_1 | B_lr | aurc | 0.01423768 | 0.0008360518 |
| motion_blur_1 | B_lr | auroc | 0.9098647 | 0.003826156 |
| motion_blur_1 | B_mlp_11 | aurc | 0.01424775 | 0.0008215397 |
| motion_blur_1 | B_mlp_11 | auroc | 0.9095584 | 0.003305596 |
| motion_blur_1 | B_mlp_22 | aurc | 0.01428507 | 0.000794653 |
| motion_blur_1 | B_mlp_22 | auroc | 0.909184 | 0.003464967 |
| motion_blur_1 | B_mlp_33 | aurc | 0.01428078 | 0.0008113114 |
| motion_blur_1 | B_mlp_33 | auroc | 0.9092571 | 0.0033249 |
| motion_blur_1 | B_mlp_selected | aurc | 0.01426505 | 0.000822265 |
| motion_blur_1 | B_mlp_selected | auroc | 0.9093931 | 0.003385528 |
| motion_blur_1 | C_lr | aurc | 0.01428827 | 0.000833675 |
| motion_blur_1 | C_lr | auroc | 0.9093559 | 0.00385456 |
| motion_blur_1 | C_mlp_11 | aurc | 0.01446222 | 0.0009637811 |
| motion_blur_1 | C_mlp_11 | auroc | 0.9073777 | 0.003951713 |
| motion_blur_1 | C_mlp_22 | aurc | 0.01438759 | 0.0008348175 |
| motion_blur_1 | C_mlp_22 | auroc | 0.9081914 | 0.00343111 |
| motion_blur_1 | C_mlp_33 | aurc | 0.01443053 | 0.000972142 |
| motion_blur_1 | C_mlp_33 | auroc | 0.9076295 | 0.004213103 |
| motion_blur_1 | C_mlp_selected | aurc | 0.01439686 | 0.0009600308 |
| motion_blur_1 | C_mlp_selected | auroc | 0.9079821 | 0.004075525 |
| motion_blur_1 | D_lr | aurc | 0.01429588 | 0.0008322524 |
| motion_blur_1 | D_lr | auroc | 0.9092786 | 0.003848135 |
| motion_blur_1 | D_mlp_11 | aurc | 0.01441132 | 0.0008511291 |
| motion_blur_1 | D_mlp_11 | auroc | 0.9080086 | 0.003599255 |
| motion_blur_1 | D_mlp_22 | aurc | 0.01447019 | 0.0009244012 |
| motion_blur_1 | D_mlp_22 | auroc | 0.9073686 | 0.004811112 |
| motion_blur_1 | D_mlp_33 | aurc | 0.01441807 | 0.001026798 |
| motion_blur_1 | D_mlp_33 | auroc | 0.907879 | 0.004207965 |
| motion_blur_1 | D_mlp_selected | aurc | 0.01434897 | 0.0008656275 |
| motion_blur_1 | D_mlp_selected | auroc | 0.9085836 | 0.003345619 |
| motion_blur_3 | A_lr | aurc | 0.09234814 | 0.008713211 |
| motion_blur_3 | A_lr | auroc | 0.8112897 | 0.008027523 |
| motion_blur_3 | A_mlp_11 | aurc | 0.09203953 | 0.008783555 |
| motion_blur_3 | A_mlp_11 | auroc | 0.8124208 | 0.008332789 |
| motion_blur_3 | A_mlp_22 | aurc | 0.09208689 | 0.008705841 |
| motion_blur_3 | A_mlp_22 | auroc | 0.8123952 | 0.008114941 |
| motion_blur_3 | A_mlp_33 | aurc | 0.09202791 | 0.008748485 |
| motion_blur_3 | A_mlp_33 | auroc | 0.8125993 | 0.008229145 |
| motion_blur_3 | A_mlp_selected | aurc | 0.09200079 | 0.008793938 |
| motion_blur_3 | A_mlp_selected | auroc | 0.8127462 | 0.008346136 |
| motion_blur_3 | B_lr | aurc | 0.08655168 | 0.007970383 |
| motion_blur_3 | B_lr | auroc | 0.8234626 | 0.007605866 |
| motion_blur_3 | B_mlp_11 | aurc | 0.08747327 | 0.008147866 |
| motion_blur_3 | B_mlp_11 | auroc | 0.8203716 | 0.007806682 |
| motion_blur_3 | B_mlp_22 | aurc | 0.08764878 | 0.008121883 |
| motion_blur_3 | B_mlp_22 | auroc | 0.8196547 | 0.007711868 |
| motion_blur_3 | B_mlp_33 | aurc | 0.08748394 | 0.008091786 |
| motion_blur_3 | B_mlp_33 | auroc | 0.820259 | 0.00766063 |
| motion_blur_3 | B_mlp_selected | aurc | 0.08745968 | 0.008083135 |
| motion_blur_3 | B_mlp_selected | auroc | 0.8203757 | 0.007594083 |
| motion_blur_3 | C_lr | aurc | 0.08713745 | 0.0078978 |
| motion_blur_3 | C_lr | auroc | 0.8215925 | 0.007287968 |
| motion_blur_3 | C_mlp_11 | aurc | 0.08833654 | 0.008467451 |
| motion_blur_3 | C_mlp_11 | auroc | 0.8174193 | 0.009041377 |
| motion_blur_3 | C_mlp_22 | aurc | 0.0878526 | 0.008033753 |
| motion_blur_3 | C_mlp_22 | auroc | 0.8191608 | 0.007589487 |
| motion_blur_3 | C_mlp_33 | aurc | 0.08797755 | 0.008405786 |
| motion_blur_3 | C_mlp_33 | auroc | 0.818415 | 0.008709022 |
| motion_blur_3 | C_mlp_selected | aurc | 0.08792112 | 0.008376703 |
| motion_blur_3 | C_mlp_selected | auroc | 0.8186826 | 0.008680809 |
| motion_blur_3 | D_lr | aurc | 0.08720765 | 0.007894842 |
| motion_blur_3 | D_lr | auroc | 0.8213821 | 0.007230558 |
| motion_blur_3 | D_mlp_11 | aurc | 0.088082 | 0.008148923 |
| motion_blur_3 | D_mlp_11 | auroc | 0.8186557 | 0.008049497 |
| motion_blur_3 | D_mlp_22 | aurc | 0.08834316 | 0.007852339 |
| motion_blur_3 | D_mlp_22 | auroc | 0.8176213 | 0.007255409 |
| motion_blur_3 | D_mlp_33 | aurc | 0.08816027 | 0.008660619 |
| motion_blur_3 | D_mlp_33 | auroc | 0.8182225 | 0.009738062 |
| motion_blur_3 | D_mlp_selected | aurc | 0.0879158 | 0.008239266 |
| motion_blur_3 | D_mlp_selected | auroc | 0.819056 | 0.008207877 |
| motion_blur_5 | A_lr | aurc | 0.1593762 | 0.01529221 |
| motion_blur_5 | A_lr | auroc | 0.7706365 | 0.009174349 |
| motion_blur_5 | A_mlp_11 | aurc | 0.1591967 | 0.01531804 |
| motion_blur_5 | A_mlp_11 | auroc | 0.7710693 | 0.009463818 |
| motion_blur_5 | A_mlp_22 | aurc | 0.1592191 | 0.01518675 |
| motion_blur_5 | A_mlp_22 | auroc | 0.7711302 | 0.008916978 |
| motion_blur_5 | A_mlp_33 | aurc | 0.1590799 | 0.01520316 |
| motion_blur_5 | A_mlp_33 | auroc | 0.7714972 | 0.008857768 |
| motion_blur_5 | A_mlp_selected | aurc | 0.1591352 | 0.01518237 |
| motion_blur_5 | A_mlp_selected | auroc | 0.7714061 | 0.009067994 |
| motion_blur_5 | B_lr | aurc | 0.1516071 | 0.01456854 |
| motion_blur_5 | B_lr | auroc | 0.7832518 | 0.009077467 |
| motion_blur_5 | B_mlp_11 | aurc | 0.1533371 | 0.01471145 |
| motion_blur_5 | B_mlp_11 | auroc | 0.7791234 | 0.00892546 |
| motion_blur_5 | B_mlp_22 | aurc | 0.153526 | 0.01461306 |
| motion_blur_5 | B_mlp_22 | auroc | 0.7784859 | 0.008844701 |
| motion_blur_5 | B_mlp_33 | aurc | 0.1533794 | 0.01457818 |
| motion_blur_5 | B_mlp_33 | auroc | 0.7788823 | 0.008679107 |
| motion_blur_5 | B_mlp_selected | aurc | 0.1533378 | 0.01458388 |
| motion_blur_5 | B_mlp_selected | auroc | 0.779022 | 0.008676579 |
| motion_blur_5 | C_lr | aurc | 0.1526442 | 0.01446712 |
| motion_blur_5 | C_lr | auroc | 0.7808349 | 0.008729868 |
| motion_blur_5 | C_mlp_11 | aurc | 0.1547235 | 0.0150005 |
| motion_blur_5 | C_mlp_11 | auroc | 0.775673 | 0.009823652 |
| motion_blur_5 | C_mlp_22 | aurc | 0.1540268 | 0.01456292 |
| motion_blur_5 | C_mlp_22 | auroc | 0.7776325 | 0.008745989 |
| motion_blur_5 | C_mlp_33 | aurc | 0.1541916 | 0.01485465 |
| motion_blur_5 | C_mlp_33 | auroc | 0.7766263 | 0.00957839 |
| motion_blur_5 | C_mlp_selected | aurc | 0.1540968 | 0.01484826 |
| motion_blur_5 | C_mlp_selected | auroc | 0.7769661 | 0.009720109 |
| motion_blur_5 | D_lr | aurc | 0.152729 | 0.01442082 |
| motion_blur_5 | D_lr | auroc | 0.780624 | 0.008618248 |
| motion_blur_5 | D_mlp_11 | aurc | 0.1543427 | 0.01459872 |
| motion_blur_5 | D_mlp_11 | auroc | 0.7771738 | 0.008970486 |
| motion_blur_5 | D_mlp_22 | aurc | 0.154797 | 0.01420402 |
| motion_blur_5 | D_mlp_22 | auroc | 0.7757514 | 0.008334426 |
| motion_blur_5 | D_mlp_33 | aurc | 0.1544868 | 0.01537393 |
| motion_blur_5 | D_mlp_33 | auroc | 0.7766229 | 0.01072119 |
| motion_blur_5 | D_mlp_selected | aurc | 0.1541255 | 0.014749 |
| motion_blur_5 | D_mlp_selected | auroc | 0.7774664 | 0.009237317 |

#### Original frozen-threshold behavior across conditions

Artifact: `results/adaptation/threshold_metrics.csv`.

| condition | detector | validation_coverage | actual_coverage | accepted_errors | risk |
| --- | --- | --- | --- | --- | --- |
| clean | original_A_lr | 0.8 | 0.8022 | 50 | 0.00623286 |
| clean | original_A_lr | 0.9 | 0.9059 | 163 | 0.01799316 |
| clean | original_A_mlp_selected | 0.8 | 0.803 | 50 | 0.00622665 |
| clean | original_A_mlp_selected | 0.9 | 0.9044 | 155 | 0.01713843 |
| clean | original_B_lr | 0.8 | 0.7973 | 45 | 0.005644049 |
| clean | original_B_lr | 0.9 | 0.904 | 151 | 0.01670354 |
| clean | original_B_mlp_selected | 0.8 | 0.7998 | 47 | 0.005876469 |
| clean | original_B_mlp_selected | 0.9 | 0.9047 | 144 | 0.01591688 |
| clean | adapted_A_lr | 0.8 | 0.8025 | 50 | 0.00623053 |
| clean | adapted_A_lr | 0.9 | 0.9049 | 171 | 0.01889712 |
| clean | adapted_A_mlp_selected | 0.8 | 0.8002 | 53 | 0.006623344 |
| clean | adapted_A_mlp_selected | 0.9 | 0.9025 | 158 | 0.01750693 |
| clean | adapted_B_lr | 0.8 | 0.7981 | 42 | 0.005262498 |
| clean | adapted_B_lr | 0.9 | 0.9046 | 157 | 0.01735574 |
| clean | adapted_B_mlp_selected | 0.8 | 0.8004 | 69 | 0.00862069 |
| clean | adapted_B_mlp_selected | 0.9 | 0.9019 | 191 | 0.02117751 |
| gaussian_noise_1 | original_A_lr | 0.8 | 0.5062 | 121 | 0.0239036 |
| gaussian_noise_1 | original_A_lr | 0.9 | 0.6982 | 477 | 0.06831853 |
| gaussian_noise_1 | original_A_mlp_selected | 0.8 | 0.5068 | 123 | 0.02426993 |
| gaussian_noise_1 | original_A_mlp_selected | 0.9 | 0.6985 | 484 | 0.06929134 |
| gaussian_noise_1 | original_B_lr | 0.8 | 0.5156 | 155 | 0.03006206 |
| gaussian_noise_1 | original_B_lr | 0.9 | 0.6964 | 473 | 0.06792074 |
| gaussian_noise_1 | original_B_mlp_selected | 0.8 | 0.5075 | 130 | 0.02561576 |
| gaussian_noise_1 | original_B_mlp_selected | 0.9 | 0.6998 | 467 | 0.06673335 |
| gaussian_noise_1 | adapted_A_lr | 0.8 | 0.5063 | 124 | 0.02449141 |
| gaussian_noise_1 | adapted_A_lr | 0.9 | 0.6999 | 545 | 0.07786827 |
| gaussian_noise_1 | adapted_A_mlp_selected | 0.8 | 0.5026 | 112 | 0.02228412 |
| gaussian_noise_1 | adapted_A_mlp_selected | 0.9 | 0.6888 | 443 | 0.06431475 |
| gaussian_noise_1 | adapted_B_lr | 0.8 | 0.5107 | 143 | 0.02800078 |
| gaussian_noise_1 | adapted_B_lr | 0.9 | 0.6977 | 518 | 0.07424394 |
| gaussian_noise_1 | adapted_B_mlp_selected | 0.8 | 0.5029 | 142 | 0.02823623 |
| gaussian_noise_1 | adapted_B_mlp_selected | 0.9 | 0.6923 | 493 | 0.0712119 |
| gaussian_noise_3 | original_A_lr | 0.8 | 0.2153 | 777 | 0.3608918 |
| gaussian_noise_3 | original_A_lr | 0.9 | 0.4816 | 2531 | 0.5255399 |
| gaussian_noise_3 | original_A_mlp_selected | 0.8 | 0.2167 | 787 | 0.3631749 |
| gaussian_noise_3 | original_A_mlp_selected | 0.9 | 0.4798 | 2521 | 0.5254273 |
| gaussian_noise_3 | original_B_lr | 0.8 | 0.2587 | 1085 | 0.4194047 |
| gaussian_noise_3 | original_B_lr | 0.9 | 0.499 | 2700 | 0.5410822 |
| gaussian_noise_3 | original_B_mlp_selected | 0.8 | 0.2341 | 919 | 0.3925673 |
| gaussian_noise_3 | original_B_mlp_selected | 0.9 | 0.4892 | 2608 | 0.5331153 |
| gaussian_noise_3 | adapted_A_lr | 0.8 | 0.2152 | 775 | 0.3601301 |
| gaussian_noise_3 | adapted_A_lr | 0.9 | 0.4815 | 2536 | 0.5266874 |
| gaussian_noise_3 | adapted_A_mlp_selected | 0.8 | 0.2064 | 702 | 0.3401163 |
| gaussian_noise_3 | adapted_A_mlp_selected | 0.9 | 0.4585 | 2350 | 0.5125409 |
| gaussian_noise_3 | adapted_B_lr | 0.8 | 0.2492 | 1016 | 0.4077047 |
| gaussian_noise_3 | adapted_B_lr | 0.9 | 0.503 | 2732 | 0.5431412 |
| gaussian_noise_3 | adapted_B_mlp_selected | 0.8 | 0.1919 | 584 | 0.3043252 |
| gaussian_noise_3 | adapted_B_mlp_selected | 0.9 | 0.4041 | 1879 | 0.4649839 |
| gaussian_noise_5 | original_A_lr | 0.8 | 0.1651 | 830 | 0.5027256 |
| gaussian_noise_5 | original_A_lr | 0.9 | 0.4639 | 3180 | 0.6854926 |
| gaussian_noise_5 | original_A_mlp_selected | 0.8 | 0.1682 | 850 | 0.5053508 |
| gaussian_noise_5 | original_A_mlp_selected | 0.9 | 0.4558 | 3114 | 0.6831944 |
| gaussian_noise_5 | original_B_lr | 0.8 | 0.2236 | 1288 | 0.5760286 |
| gaussian_noise_5 | original_B_lr | 0.9 | 0.4918 | 3441 | 0.6996747 |
| gaussian_noise_5 | original_B_mlp_selected | 0.8 | 0.1898 | 1021 | 0.5379347 |
| gaussian_noise_5 | original_B_mlp_selected | 0.9 | 0.466 | 3206 | 0.6879828 |
| gaussian_noise_5 | adapted_A_lr | 0.8 | 0.1659 | 836 | 0.503918 |
| gaussian_noise_5 | adapted_A_lr | 0.9 | 0.4613 | 3148 | 0.6824192 |
| gaussian_noise_5 | adapted_A_mlp_selected | 0.8 | 0.1559 | 761 | 0.4881334 |
| gaussian_noise_5 | adapted_A_mlp_selected | 0.9 | 0.4311 | 2865 | 0.664579 |
| gaussian_noise_5 | adapted_B_lr | 0.8 | 0.2121 | 1194 | 0.562942 |
| gaussian_noise_5 | adapted_B_lr | 0.9 | 0.5041 | 3532 | 0.7006546 |
| gaussian_noise_5 | adapted_B_mlp_selected | 0.8 | 0.1326 | 580 | 0.4374057 |
| gaussian_noise_5 | adapted_B_mlp_selected | 0.9 | 0.348 | 2165 | 0.6221264 |
| motion_blur_1 | original_A_lr | 0.8 | 0.6855 | 71 | 0.0103574 |
| motion_blur_1 | original_A_lr | 0.9 | 0.8327 | 278 | 0.03338537 |
| motion_blur_1 | original_A_mlp_selected | 0.8 | 0.6856 | 73 | 0.01064761 |
| motion_blur_1 | original_A_mlp_selected | 0.9 | 0.8307 | 268 | 0.03226195 |
| motion_blur_1 | original_B_lr | 0.8 | 0.6887 | 77 | 0.01118048 |
| motion_blur_1 | original_B_lr | 0.9 | 0.8333 | 261 | 0.03132125 |
| motion_blur_1 | original_B_mlp_selected | 0.8 | 0.6867 | 64 | 0.009319936 |
| motion_blur_1 | original_B_mlp_selected | 0.9 | 0.8334 | 261 | 0.03131749 |
| motion_blur_1 | adapted_A_lr | 0.8 | 0.6847 | 71 | 0.0103695 |
| motion_blur_1 | adapted_A_lr | 0.9 | 0.8338 | 307 | 0.03681938 |
| motion_blur_1 | adapted_A_mlp_selected | 0.8 | 0.6849 | 69 | 0.01007446 |
| motion_blur_1 | adapted_A_mlp_selected | 0.9 | 0.8343 | 274 | 0.0328419 |
| motion_blur_1 | adapted_B_lr | 0.8 | 0.6875 | 70 | 0.01018182 |
| motion_blur_1 | adapted_B_lr | 0.9 | 0.8355 | 292 | 0.03494913 |
| motion_blur_1 | adapted_B_mlp_selected | 0.8 | 0.6878 | 107 | 0.01555685 |
| motion_blur_1 | adapted_B_mlp_selected | 0.9 | 0.8336 | 331 | 0.03970729 |
| motion_blur_3 | original_A_lr | 0.8 | 0.4264 | 218 | 0.0511257 |
| motion_blur_3 | original_A_lr | 0.9 | 0.6484 | 737 | 0.1136644 |
| motion_blur_3 | original_A_mlp_selected | 0.8 | 0.4274 | 223 | 0.05217595 |
| motion_blur_3 | original_A_mlp_selected | 0.9 | 0.6478 | 731 | 0.1128435 |
| motion_blur_3 | original_B_lr | 0.8 | 0.435 | 212 | 0.04873563 |
| motion_blur_3 | original_B_lr | 0.9 | 0.6452 | 696 | 0.1078735 |
| motion_blur_3 | original_B_mlp_selected | 0.8 | 0.4287 | 204 | 0.04758572 |
| motion_blur_3 | original_B_mlp_selected | 0.9 | 0.6493 | 717 | 0.1104266 |
| motion_blur_3 | adapted_A_lr | 0.8 | 0.4261 | 217 | 0.05092701 |
| motion_blur_3 | adapted_A_lr | 0.9 | 0.6495 | 778 | 0.1197844 |
| motion_blur_3 | adapted_A_mlp_selected | 0.8 | 0.425 | 211 | 0.04964706 |
| motion_blur_3 | adapted_A_mlp_selected | 0.9 | 0.6454 | 740 | 0.1146576 |
| motion_blur_3 | adapted_B_lr | 0.8 | 0.4324 | 209 | 0.04833488 |
| motion_blur_3 | adapted_B_lr | 0.9 | 0.6496 | 744 | 0.114532 |
| motion_blur_3 | adapted_B_mlp_selected | 0.8 | 0.437 | 306 | 0.07002288 |
| motion_blur_3 | adapted_B_mlp_selected | 0.9 | 0.6507 | 859 | 0.1320117 |
| motion_blur_5 | original_A_lr | 0.8 | 0.3381 | 328 | 0.09701272 |
| motion_blur_5 | original_A_lr | 0.9 | 0.5693 | 1051 | 0.1846127 |
| motion_blur_5 | original_A_mlp_selected | 0.8 | 0.3391 | 329 | 0.09702153 |
| motion_blur_5 | original_A_mlp_selected | 0.9 | 0.5681 | 1037 | 0.1825383 |
| motion_blur_5 | original_B_lr | 0.8 | 0.3436 | 307 | 0.08934808 |
| motion_blur_5 | original_B_lr | 0.9 | 0.5668 | 996 | 0.1757234 |
| motion_blur_5 | original_B_mlp_selected | 0.8 | 0.3385 | 312 | 0.09217134 |
| motion_blur_5 | original_B_mlp_selected | 0.9 | 0.5712 | 1028 | 0.179972 |
| motion_blur_5 | adapted_A_lr | 0.8 | 0.3384 | 331 | 0.09781324 |
| motion_blur_5 | adapted_A_lr | 0.9 | 0.5755 | 1136 | 0.1973936 |
| motion_blur_5 | adapted_A_mlp_selected | 0.8 | 0.3327 | 313 | 0.09407875 |
| motion_blur_5 | adapted_A_mlp_selected | 0.9 | 0.569 | 1045 | 0.1836555 |
| motion_blur_5 | adapted_B_lr | 0.8 | 0.3416 | 309 | 0.09045667 |
| motion_blur_5 | adapted_B_lr | 0.9 | 0.5714 | 1052 | 0.1841092 |
| motion_blur_5 | adapted_B_mlp_selected | 0.8 | 0.35 | 454 | 0.1297143 |
| motion_blur_5 | adapted_B_mlp_selected | 0.9 | 0.5728 | 1183 | 0.2065293 |
| jpeg_compression_1 | original_A_lr | 0.8 | 0.6256 | 95 | 0.01518542 |
| jpeg_compression_1 | original_A_lr | 0.9 | 0.7931 | 315 | 0.03971756 |
| jpeg_compression_1 | original_A_mlp_selected | 0.8 | 0.6269 | 96 | 0.01531345 |
| jpeg_compression_1 | original_A_mlp_selected | 0.9 | 0.7917 | 307 | 0.03877731 |
| jpeg_compression_1 | original_B_lr | 0.8 | 0.6406 | 107 | 0.01670309 |
| jpeg_compression_1 | original_B_lr | 0.9 | 0.7935 | 306 | 0.03856333 |
| jpeg_compression_1 | original_B_mlp_selected | 0.8 | 0.6322 | 102 | 0.01613413 |
| jpeg_compression_1 | original_B_mlp_selected | 0.9 | 0.7933 | 309 | 0.03895122 |
| jpeg_compression_1 | adapted_A_lr | 0.8 | 0.6252 | 96 | 0.01535509 |
| jpeg_compression_1 | adapted_A_lr | 0.9 | 0.7918 | 334 | 0.04218237 |
| jpeg_compression_1 | adapted_A_mlp_selected | 0.8 | 0.622 | 93 | 0.01495177 |
| jpeg_compression_1 | adapted_A_mlp_selected | 0.9 | 0.7889 | 307 | 0.03891494 |
| jpeg_compression_1 | adapted_B_lr | 0.8 | 0.6378 | 105 | 0.01646284 |
| jpeg_compression_1 | adapted_B_lr | 0.9 | 0.7949 | 339 | 0.04264687 |
| jpeg_compression_1 | adapted_B_mlp_selected | 0.8 | 0.6172 | 112 | 0.01814647 |
| jpeg_compression_1 | adapted_B_mlp_selected | 0.9 | 0.7818 | 350 | 0.04476848 |
| jpeg_compression_3 | original_A_lr | 0.8 | 0.4862 | 129 | 0.02653229 |
| jpeg_compression_3 | original_A_lr | 0.9 | 0.6961 | 488 | 0.07010487 |
| jpeg_compression_3 | original_A_mlp_selected | 0.8 | 0.4863 | 131 | 0.0269381 |
| jpeg_compression_3 | original_A_mlp_selected | 0.9 | 0.6955 | 480 | 0.0690151 |
| jpeg_compression_3 | original_B_lr | 0.8 | 0.5082 | 146 | 0.02872885 |
| jpeg_compression_3 | original_B_lr | 0.9 | 0.697 | 481 | 0.06901004 |
| jpeg_compression_3 | original_B_mlp_selected | 0.8 | 0.4945 | 131 | 0.02649141 |
| jpeg_compression_3 | original_B_mlp_selected | 0.9 | 0.6968 | 484 | 0.06946039 |
| jpeg_compression_3 | adapted_A_lr | 0.8 | 0.4858 | 130 | 0.02675998 |
| jpeg_compression_3 | adapted_A_lr | 0.9 | 0.6949 | 522 | 0.07511872 |
| jpeg_compression_3 | adapted_A_mlp_selected | 0.8 | 0.4829 | 119 | 0.02464278 |
| jpeg_compression_3 | adapted_A_mlp_selected | 0.9 | 0.6859 | 484 | 0.07056422 |
| jpeg_compression_3 | adapted_B_lr | 0.8 | 0.5027 | 138 | 0.02745176 |
| jpeg_compression_3 | adapted_B_lr | 0.9 | 0.7005 | 521 | 0.07437545 |
| jpeg_compression_3 | adapted_B_mlp_selected | 0.8 | 0.4781 | 147 | 0.03074671 |
| jpeg_compression_3 | adapted_B_mlp_selected | 0.9 | 0.6771 | 509 | 0.07517353 |
| jpeg_compression_5 | original_A_lr | 0.8 | 0.395 | 169 | 0.04278481 |
| jpeg_compression_5 | original_A_lr | 0.9 | 0.6199 | 611 | 0.09856428 |
| jpeg_compression_5 | original_A_mlp_selected | 0.8 | 0.3952 | 167 | 0.04225709 |
| jpeg_compression_5 | original_A_mlp_selected | 0.9 | 0.6204 | 604 | 0.09735654 |
| jpeg_compression_5 | original_B_lr | 0.8 | 0.415 | 192 | 0.04626506 |
| jpeg_compression_5 | original_B_lr | 0.9 | 0.6246 | 618 | 0.09894332 |
| jpeg_compression_5 | original_B_mlp_selected | 0.8 | 0.4017 | 168 | 0.04182226 |
| jpeg_compression_5 | original_B_mlp_selected | 0.9 | 0.6246 | 606 | 0.09702209 |
| jpeg_compression_5 | adapted_A_lr | 0.8 | 0.3952 | 171 | 0.04326923 |
| jpeg_compression_5 | adapted_A_lr | 0.9 | 0.6192 | 675 | 0.1090116 |
| jpeg_compression_5 | adapted_A_mlp_selected | 0.8 | 0.388 | 160 | 0.04123711 |
| jpeg_compression_5 | adapted_A_mlp_selected | 0.9 | 0.6145 | 587 | 0.09552482 |
| jpeg_compression_5 | adapted_B_lr | 0.8 | 0.4108 | 182 | 0.0443038 |
| jpeg_compression_5 | adapted_B_lr | 0.9 | 0.6263 | 668 | 0.1066582 |
| jpeg_compression_5 | adapted_B_mlp_selected | 0.8 | 0.3864 | 181 | 0.04684265 |
| jpeg_compression_5 | adapted_B_mlp_selected | 0.9 | 0.6027 | 643 | 0.1066866 |

## Statistical analysis


- Original fitted-system contrasts use paired image resampling, 2,000 draws, seed 20261103, and 2.5th/97.5th percentile bounds. Paired scores and error targets share each draw. Pooled original corruption contrasts cluster by source image ID.
- H1 compares validation-selected C and B MLPs on clean test. A negative difference and an interval wholly below zero are required. Report detector seeds 11/22/33 separately as a sensitivity check.
- The ten-ensemble analysis resamples paired ensemble effects with replacement, 20,000 draws (summary seed 20261109), and reports pointwise percentile intervals. Figures using the forest helper use seed 42. Tables also retain mean, sample SD, median, negative-count frequency, Student-t intervals and exact sign-test p-values.
- Adaptation reports original B−A, adapted B−A, and Gamma using shared paired draws across all four scores. Member swap, margin and logit studies use 10,000 ensemble bootstrap draws.
- Shared CIFAR-10 splits and test images constrain inference to variation across trained ensembles conditional on this dataset and architecture. Secondary comparisons are numerous and unadjusted.

The ten new ensembles each trained three fresh CNNs and fit their own geometry, normalization, and detectors on the same fixed data partitions. The table shows mean selected-MLP AURC differences and pointwise 95% percentile intervals from 20,000 ensemble resamples. Negative differences favor the added feature.

| Condition and comparison | Mean ΔAURC | 95% interval | Negative effects |
| --- | ---: | ---: | ---: |
| Clean, B−A | −0.000161 | [−0.000277, −0.000053] | 8/10 |
| Clean, C−B (H1) | +0.000037 | [+0.000001, +0.000076] | 2/10 |
| Clean, D−C | −0.000001 | [−0.000013, +0.000012] | 5/10 |
| Clean, confident unanimous, B−A | −0.000130 | [−0.000270, +0.000002] | 6/10 |
| Noise 3, clean-trained B−A | +0.005745 | [+0.003255, +0.008294] | 0/10 |
| Noise 3, adapted B−A | −0.005184 | [−0.008207, −0.002747] | 10/10 |
| Noise 5, clean-trained B−A | +0.003097 | [+0.000958, +0.005270] | 3/10 |
| Noise 5, adapted B−A | −0.003661 | [−0.005134, −0.002385] | 10/10 |

Clean C−B provides no support for H1. Its small positive bootstrap interval is sensitive to interval method. The Student-t interval includes zero (approximately [−0.000009, +0.000083]). The clean B−A benefit survives both interval methods on all examples. Evidence for that benefit among confident unanimous examples is less conclusive. Effect summary (`results/replication_analysis/effect_summary.csv`), per-ensemble effects (`results/replication_analysis/per_ensemble_effects.csv`).

Clean-trained MLP B improved on A in all ten ensembles at every tested blur/JPEG severity. Noise adaptation weakened the mean B−A effect on clean and every blur/JPEG condition, with positive Gamma intervals. The adapted B−A intervals for those conditions span zero. Mild noise offers no clear MLP recovery, and adapted LR has positive mean B−A with intervals above zero at all three noise severities. For clean B, Mahalanobis novelty and stage-1/stage-2 Euclidean novelty each gave higher AURC than stage-4 Euclidean novelty in all ten ensembles. Shift figure (`results/replication_analysis/04_shift.png`), adaptation figure (`results/replication_analysis/05_adaptation.png`), geometry and depth figure (`results/replication_analysis/08_geometry_depth.png`).

`results/final/clean_bootstrap.csv`, `results/final/seed_sensitivity.csv`, `results/adaptation/bootstrap.csv`, `results/replication_analysis/effect_summary.csv`, `results/replication_analysis/per_ensemble_effects.csv`, `src/analyze_replication.py`

### Documented sensitivity and gaps

The original LR clean B−A estimate is identical in the final and adaptation comparisons. The final 95% interval just excludes zero (upper bound −0.000005708), while the adaptation analysis using a different bootstrap seed includes zero (upper bound +0.000005551). Describe this as sensitivity near zero. For the ten fresh ensembles, the clean selected-MLP C−B percentile interval has a small positive lower endpoint, while its Student-t sensitivity interval crosses zero. Neither supports H1.

The copied publication plots show the exported ensemble summaries. Some figure confidence bounds use a different fixed resampling seed from the effect CSV, as detailed above. No second-dataset transfer run, independent-data confirmation, or measured end-to-end memory benchmark is documented in the reviewed artifacts.

### Contrast definitions and directions

For any fitted detector, $U$ denotes AURC and $E_q$ denotes accepted errors at the matched coverage target $q$. The primary difference is $U_C-U_B$. The adaptation interaction is $\Gamma=(U_{B,\mathrm{adapted}}-U_{A,\mathrm{adapted}})-(U_{B,\mathrm{original}}-U_{A,\mathrm{original}})$. All four scores use the same resampled image indices. A negative $\Gamma$ measures a favorable change in the incremental AURC contrast, and recovery additionally requires the adapted B−A interval to lie below zero.

The adaptation's additional-errors-caught field is $E_q(A)-E_q(B)$, so positive favors B. The member-swap, margin and logit follow-up signed error-count contrasts instead use $E_{0.9}(\mathrm{model})-E_{0.9}(\mathrm{reference})$, so negative favors the model. Replication matched-coverage plots labeled additional errors rejected use the reference-minus-model convention.

The permutation diagnostic recomputes $U_C^{\pi}-U_C$ after shuffling only the novelty-variation column across clean test rows, with predictions, targets, and all fitted transforms fixed. The original evaluation uses 100 permutations and seed 20261104, then reports the average increase. It measures detector reliance under the permutation intervention.

Source provenance: `src/final_evaluation.py`, `src/adaptation.py`, `src/analyze_replication.py`, `src/member_swap.py`, `src/margin_followup.py`, `src/logit_ablation.py`.

## Discussion and limitations evidence

Mean representation novelty gives a modest clean MLP benefit on CIFAR-10. Cross-model novelty variation does not improve the primary clean comparison. The value of mean novelty depends on corruption and detector training. Gaussian-noise adaptation recovers an incremental MLP benefit at noise severities 3/5 while eroding gains elsewhere. The cached-results explorer (`demo/README.md`) illustrates both gains and regressions at matched coverage.

The replication unit is one three-CNN ensemble. The ten fresh training runs share the dataset, split, test images, and architecture. Their intervals address training-seed variability conditional on these choices. The original ensemble’s paired image intervals quantify a different source of uncertainty conditional on that fitted system. Secondary comparisons are numerous and unadjusted. Geometry, depth, confidence diagnostics, and adaptation remain exploratory. Depth changes dimension and pooling, and adaptation changes sample exposure, scaler fitting, and model selection. The results support a controlled empirical audit of established representation-distance methods. Causal mechanisms and generalization to new images or architectures remain open.

### Evidence to keep distinct

- A/B/C/D identify incremental effects. The clean C−B primary result and the secondary B−A result support different claims. MLP superiority on clean data is inconclusive.
- Confident-unanimous results show favorable operating points alongside regressions. The full-clean mean-vs-single novelty swap favors mean aggregation within the ensemble-output setting. A source-level transfer evaluation and whether a single CNN pipeline suffices remain open.
- Corruption ranking can improve while clean-validation thresholds lose coverage. Adaptation under moderate/severe Gaussian noise helps selected MLP B relative to adapted A, while its clean and held-out-corruption tradeoffs matter.
- The measured batch-1 cost is 1.95 ms for one CNN versus 7.45 ms for ensemble features and selected C MLP on RTX A4500. Penultimate novelty uses features from the same forward passes. The packet has no verified end-to-end memory benchmark.
- Geometry, dimension, pooling, feature collinearity, detector capacity, and corruption sensitivity are possible contributors. Confidence-bin diagnostics and feature permutation are descriptive probes.
- Future checks mentioned in project sources include an independent dataset or architecture, a crossed image/ensemble uncertainty analysis, and a fixed-protocol transfer evaluation.

Experiment log (`paper/notes/04_experimental_results.md`), protocol (`AGENTS.md`), one-member comparison (`MEMBER_SWAP.md`)

## Figure and table manifest

| Item | Asset and source | Generator | Axes, units, and intended caption |
|---|---|---|---|
| Fig. 1 Method pipeline | Planned schematic. Use method definitions (`paper/notes/02_methodology.md`). | Pending drawing | No axes. Three CNN outputs feed fixed ensemble predictions and per-network predicted-class novelty. Output and novelty features feed risk scoring and acceptance. |
| Fig. 2 Risk–coverage | Replication baseline figure (`results/replication_analysis/02_clean_baselines.pdf`), baseline metrics (`results/replication_analysis/baseline_metrics.csv`), original curve (`results/final/clean_risk_coverage.png`). Replication curves use cached clean risk scores. | Replication (`src/analyze_replication.py`), original (`src/final_report.py`) | Coverage and selective risk are fractions. Replication line is the ensemble mean and shading is 10th–90th percentile spread. Companion panel x is AURC ×1,000, y is detector. |
| Fig. 3 Replication forest | Primary ablation PDF (`results/replication_analysis/01_primary_ablation.pdf`), paired effects (`results/replication_analysis/per_ensemble_effects.csv`) | Replication (`src/analyze_replication.py`) | x ΔAURC ×1,000, y feature contrast, LR and MLP panels. Dots are ensembles, diamond is mean, line is paired ensemble bootstrap interval. |
| Fig. 4 Corruption robustness | Shift PDF (`results/replication_analysis/04_shift.pdf`), paired effects (`results/replication_analysis/per_ensemble_effects.csv`) | Replication (`src/analyze_replication.py`) | x ΔAURC ×1,000, y condition including severity. Compare B−A and C−B for frozen LR and MLP. |
| Fig. 5 Adaptation | Adaptation PDF (`results/replication_analysis/05_adaptation.pdf`), effect summary (`results/replication_analysis/effect_summary.csv`) | Replication (`src/analyze_replication.py`) | x ΔAURC ×1,000, y condition. Original B−A, adapted B−A and Gamma with paired ensemble intervals. |
| Fig. 6 Operating points | Accepted-errors PDF (`results/replication_analysis/06_accepted_errors.pdf`), adaptation scores summarized by condition (`results/replication_analysis/adaptation_metrics.csv`) | Replication (`src/analyze_replication.py`) | x additional errors rejected by B relative to A, y condition, panels at 80% and 90% coverage. Dots show original and adapted paired ensemble counts. |
| Table 1 Main results | Original clean table (`results/final/main_table.csv`), replicate baseline metrics (`results/replication_analysis/baseline_metrics.csv`) | Original and replication scripts above | Report AURC, AUROC, risk at 80%/90%, and strongest raw rankings. |
| Table 2 Unanimous and confident errors | Agreement table (`results/final/agreement_table.csv`), error counts (`results/exploratory/matched_coverage_errors.csv`) | Original script, exploratory analysis (`src/exploratory_analysis.py`) | Report subset size, total errors, score metrics and matched-coverage accepted errors. |
| Table 3 Feature ablations | Original intervals (`results/final/clean_bootstrap.csv`), ensemble intervals (`results/replication_analysis/effect_summary.csv`) | Original and replication scripts above | B−A, C−B and D−C by family with paired intervals and ensemble negative-effect counts. |

### Appendix sources

- All conditions and thresholds. Frozen original (`results/final/shift_table.csv`), replication matched coverage (`results/replication_analysis/matched_coverage.csv`), replication thresholds (`results/replication_analysis/threshold_metrics.csv`), adaptation intervals (`results/adaptation/bootstrap.csv`)
- Sensitivity, architecture probes and costs. Detector seeds (`results/replication_analysis/detector_seed_sensitivity.csv`), geometry (`results/replication_analysis/geometry_metrics.csv`), depth (`results/replication_analysis/depth_metrics.csv`), latency (`results/replication_analysis/latency.csv`)
- Exploratory follow-ups. One-member swap (`results/member_swap/summary.csv`), logit ablation (`results/logit_ablation/summary.csv`), margin comparisons (`results/margin_followup/cached_summary.csv`)

### Staged figure filenames

- `figures/01_primary_ablation.pdf` — Clean paired feature ablation by detector family. Dots show ten fresh ensemble effects, diamonds their means and bars pointwise ensemble bootstrap intervals. Horizontal axis is ΔAURC × 1,000.
- `figures/02_clean_baselines.pdf` — Mean clean risk–coverage curves with 10th–90th percentile ensemble spread, and AURC × 1,000 by detector. The spread describes fitted ensembles.
- `figures/03_agreement.pdf` — Clean paired effects overall, among unanimous examples and among confident-unanimous examples. Horizontal axis is ΔAURC × 1,000.
- `figures/04_shift.pdf` — Within-condition B−A and C−B for frozen clean-trained detectors. Horizontal axis is ΔAURC × 1,000. Rows identify corruption and severity.
- `figures/05_adaptation.pdf` — Original and adapted B−A and Gamma across all ten conditions. Horizontal axis is ΔAURC × 1,000. Bars are paired ensemble bootstrap intervals.
- `figures/06_accepted_errors.pdf` — Additional errors rejected by B versus A at matched 80% and 90% coverage. Dots show paired counts per fresh ensemble and condition.
- `figures/07_frozen_thresholds.pdf` — Coverage and accepted error risk by condition using clean-validation thresholds. Both axes are fractions where shown.
- `figures/08_geometry_depth.pdf` — Geometry and depth comparisons against original stage-4 Euclidean novelty. Horizontal axis is ΔAURC × 1,000.
- `figures/09_diagnostics.pdf` — Novelty discrimination, feature correlations and permutation reliance. Consult the displayed panel axes for the corresponding statistic.
- `figures/10_seed_cost.pdf` — Detector seed sensitivity and synchronized inference timing. Timing is specific to the recorded hardware and batch configuration.
- `figures/clean_risk_coverage.png` — Original ensemble clean risk versus coverage using fixed ensemble predictions. Both axes are fractions.

The vector figures were exported by `src/analyze_replication.py`. The original raster curve was exported by `src/final_report.py`. The method schematic remains proposed.

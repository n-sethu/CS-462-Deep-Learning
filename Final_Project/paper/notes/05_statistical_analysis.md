# Statistical analysis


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

## Documented sensitivity and gaps

The original LR clean B−A estimate is identical in the final and adaptation comparisons. The final 95% interval just excludes zero (upper bound −0.000005708), while the adaptation analysis using a different bootstrap seed includes zero (upper bound +0.000005551). Describe this as sensitivity near zero. For the ten fresh ensembles, the clean selected-MLP C−B percentile interval has a small positive lower endpoint, while its Student-t sensitivity interval crosses zero. Neither supports H1.

The copied publication plots show the exported ensemble summaries. Some figure confidence bounds use a different fixed resampling seed from the effect CSV, as detailed above. No second-dataset transfer run, independent-data confirmation, or measured end-to-end memory benchmark is documented in the reviewed artifacts.

## Contrast definitions and directions

For any fitted detector, $U$ denotes AURC and $E_q$ denotes accepted errors at the matched coverage target $q$. The primary difference is $U_C-U_B$. The adaptation interaction is $\Gamma=(U_{B,\mathrm{adapted}}-U_{A,\mathrm{adapted}})-(U_{B,\mathrm{original}}-U_{A,\mathrm{original}})$. All four scores use the same resampled image indices. A negative $\Gamma$ measures a favorable change in the incremental AURC contrast, and recovery additionally requires the adapted B−A interval to lie below zero.

The adaptation's additional-errors-caught field is $E_q(A)-E_q(B)$, so positive favors B. The member-swap, margin and logit follow-up signed error-count contrasts instead use $E_{0.9}(\mathrm{model})-E_{0.9}(\mathrm{reference})$, so negative favors the model. Replication matched-coverage plots labeled additional errors rejected use the reference-minus-model convention.

The permutation diagnostic recomputes $U_C^{\pi}-U_C$ after shuffling only the novelty-variation column across clean test rows, with predictions, targets, and all fitted transforms fixed. The original evaluation uses 100 permutations and seed 20261104, then reports the average increase. It measures detector reliance under the permutation intervention.

Source provenance: `src/final_evaluation.py`, `src/adaptation.py`, `src/analyze_replication.py`, `src/member_swap.py`, `src/margin_followup.py`, `src/logit_ablation.py`.

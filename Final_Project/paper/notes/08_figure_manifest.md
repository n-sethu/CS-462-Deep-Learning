# Figure and table manifest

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

## Appendix sources

- All conditions and thresholds. Frozen original (`results/final/shift_table.csv`), replication matched coverage (`results/replication_analysis/matched_coverage.csv`), replication thresholds (`results/replication_analysis/threshold_metrics.csv`), adaptation intervals (`results/adaptation/bootstrap.csv`)
- Sensitivity, architecture probes and costs. Detector seeds (`results/replication_analysis/detector_seed_sensitivity.csv`), geometry (`results/replication_analysis/geometry_metrics.csv`), depth (`results/replication_analysis/depth_metrics.csv`), latency (`results/replication_analysis/latency.csv`)
- Exploratory follow-ups. One-member swap (`results/member_swap/summary.csv`), logit ablation (`results/logit_ablation/summary.csv`), margin comparisons (`results/margin_followup/cached_summary.csv`)

## Staged figure filenames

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

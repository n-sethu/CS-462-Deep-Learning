# Discussion and limitations evidence

Mean representation novelty gives a modest clean MLP benefit on CIFAR-10. Cross-model novelty variation does not improve the primary clean comparison. The value of mean novelty depends on corruption and detector training. Gaussian-noise adaptation recovers an incremental MLP benefit at noise severities 3/5 while eroding gains elsewhere. The cached-results explorer (`demo/README.md`) illustrates both gains and regressions at matched coverage.

The replication unit is one three-CNN ensemble. The ten fresh training runs share the dataset, split, test images, and architecture. Their intervals address training-seed variability conditional on these choices. The original ensemble’s paired image intervals quantify a different source of uncertainty conditional on that fitted system. Secondary comparisons are numerous and unadjusted. Geometry, depth, confidence diagnostics, and adaptation remain exploratory. Depth changes dimension and pooling, and adaptation changes sample exposure, scaler fitting, and model selection. The results support a controlled empirical audit of established representation-distance methods. Causal mechanisms and generalization to new images or architectures remain open.

## Evidence to keep distinct

- A/B/C/D identify incremental effects. The clean C−B primary result and the secondary B−A result support different claims. MLP superiority on clean data is inconclusive.
- Confident-unanimous results show favorable operating points alongside regressions. The full-clean mean-vs-single novelty swap favors mean aggregation within the ensemble-output setting. A source-level transfer evaluation and whether a single CNN pipeline suffices remain open.
- Corruption ranking can improve while clean-validation thresholds lose coverage. Adaptation under moderate/severe Gaussian noise helps selected MLP B relative to adapted A, while its clean and held-out-corruption tradeoffs matter.
- The measured batch-1 cost is 1.95 ms for one CNN versus 7.45 ms for ensemble features and selected C MLP on RTX A4500. Penultimate novelty uses features from the same forward passes. The packet has no verified end-to-end memory benchmark.
- Geometry, dimension, pooling, feature collinearity, detector capacity, and corruption sensitivity are possible contributors. Confidence-bin diagnostics and feature permutation are descriptive probes.
- Future checks mentioned in project sources include an independent dataset or architecture, a crossed image/ensemble uncertainty analysis, and a fixed-protocol transfer evaluation.

Experiment log (`paper/notes/04_experimental_results.md`), protocol (`AGENTS.md`), one-member comparison (`MEMBER_SWAP.md`)

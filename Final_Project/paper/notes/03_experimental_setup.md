# Experimental setup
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

## Fit and evaluation boundaries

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


## Additional reproducibility details

- Cross-entropy for CNN fitting. CosineAnnealingLR uses T_max equal to the configured 100 epochs. RGB normalization mean (0.4914, 0.4822, 0.4465) and standard deviation (0.2470, 0.2435, 0.2616).
- The ten replication CNN seed triples are (1011,1012,1013), (1021,1022,1023), (1031,1032,1033), (1041,1042,1043), (1051,1052,1053), (1061,1062,1063), (1071,1072,1073), (1081,1082,1083), (1091,1092,1093), and (1101,1102,1103).
- Adaptation development noise seed is 20261106. Validation selection breaks ties by earliest epoch then lowest seed. The archive realizations are distinct from development-generated noise. The adaptation bootstrap seed is 20261107.
- The seed-1 training log records 100 epochs and minimum validation loss 0.2377 at epoch 96. Final test accuracy is a separate endpoint. Artifact provenance: `cifar10-890604.log`, `cifar10-890616.log`, `cifar10-890617.log`, `adaptation-1047614.log`, `results/final/sealed_protocol.json`, `results/adaptation/frozen.json`.

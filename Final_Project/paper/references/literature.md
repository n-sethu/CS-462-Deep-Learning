# Related work evidence

The 12 entries are based on the supplied PDFs. Publication venues are given where established for the supplied work. Entries labeled arXiv identify the supplied version. Ovadia et al. (2019) is named separately in the project protocol and has no PDF among these 12.

## Predictive uncertainty

### Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles

- **Authors** — Balaji Lakshminarayanan, Alexander Pritzel, Charles Blundell.
- **Year** — 2017.
- **Venue or supplied version** — NeurIPS.
- **arXiv** — 1612.01474v3.
- **Research problem** — Scalable predictive uncertainty for neural networks.
- **Proposed method** — Train independently initialized probabilistic predictors with proper scoring rules and aggregate them.
- **Main findings** — The authors report competitive uncertainty estimates and increased uncertainty under tested distribution shifts.
- **Relevant limitations** — Evidence comes from the tested tasks and ensemble recipes.
- **Similarity to our work** — Independent predictors and probability aggregation.
- **Difference from our work** — Our study keeps the ensemble fixed and adds a class-conditional feature ablation.
- **Claim this reference supports** — Deep ensembles are an established predictive uncertainty baseline.

`paper/references/pdfs/SimpleUncertaintyDeepEnsembles.pdf`

### Uncertainty Estimation by Density Aware Evidential Deep Learning

- **Authors** — Taeseong Yoon, Heeyoung Kim.
- **Year** — 2024.
- **Venue or supplied version** — ICML.
- **arXiv** — 2409.08754v1.
- **Research problem** — Improving evidential learning under distribution shift.
- **Proposed method** — Use feature-space density to modulate Dirichlet evidence.
- **Main findings** — The authors report improvements in OOD detection and classification in their benchmarks.
- **Relevant limitations** — The method depends on the learned density and evaluation setting.
- **Similarity to our work** — Uses internal typicality for uncertainty.
- **Difference from our work** — Changes evidential predictions using a Dirichlet formulation. Our detectors score a fixed ensemble.
- **Claim this reference supports** — Density-aware uncertainty is an established approach distinct from our ensemble ablation.

`paper/references/pdfs/UncertaintyEDL.pdf`

## Calibration and selective classification

### On Calibration of Modern Neural Networks

- **Authors** — Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger.
- **Year** — 2017.
- **Venue or supplied version** — ICML.
- **arXiv** — 1706.04599v2.
- **Research problem** — Whether modern network probabilities correspond to observed correctness.
- **Proposed method** — Measure calibration and compare post-hoc calibrators including scalar temperature scaling.
- **Main findings** — Temperature scaling performed well in most evaluated calibration settings.
- **Relevant limitations** — Calibration results do not measure improvements in selective ranking.
- **Similarity to our work** — Both fit a scalar temperature on validation data.
- **Difference from our work** — Our shared temperature is applied to every member before averaging. We evaluate ranking against fixed predictions.
- **Claim this reference supports** — Temperature scaling is a standard calibration baseline.

`paper/references/pdfs/ConfidenceCalibrationNN.pdf`

### Selective Classification for Deep Neural Networks

- **Authors** — Yonatan Geifman, Ran El-Yaniv.
- **Year** — 2017.
- **Venue or supplied version** — NeurIPS.
- **arXiv** — 1705.08500v2.
- **Research problem** — Reducing classification error by allowing abstention.
- **Proposed method** — Construct selective classifiers using confidence scores and risk-control procedures.
- **Main findings** — The paper demonstrates low selective risk at reduced coverage on its evaluated image tasks.
- **Relevant limitations** — Risk guarantees depend on the original sampling assumptions and threshold procedure.
- **Similarity to our work** — Uses confidence-ranked abstention and the risk–coverage tradeoff.
- **Difference from our work** — Our validation thresholds and AURC comparisons follow a separate empirical protocol.
- **Claim this reference supports** — Selective classification frames rejection as a coverage–risk tradeoff.

`paper/references/pdfs/SelectiveClassificationDNN.pdf`

### How to Fix a Broken Confidence Estimator: Evaluating Post-hoc Methods for Selective Classification with Deep Neural Networks

- **Authors** — Luís Felipe P. Cattelan, Danilo Silva.
- **Year** — 2024.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 2305.15508v4.
- **Research problem** — Which post-hoc confidence scores give strong selective classification rankings.
- **Proposed method** — Compare ranking scores and logit normalization across model settings.
- **Main findings** — The paper reports strong performance from simple confidence scores, including margin-based scores.
- **Relevant limitations** — Rankings remain conditional on the tested models and settings.
- **Similarity to our work** — Motivates raw margin and other strong output-only controls.
- **Difference from our work** — Our comparisons add within-member representation distances to a fixed three-network ensemble.
- **Claim this reference supports** — Raw margin is a meaningful comparator even when learned output scores are available.

`paper/references/pdfs/MethodsForSelClass.pdf`

## Representations and internal uncertainty

### A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks

- **Authors** — Kimin Lee, Kibok Lee, Honglak Lee, Jinwoo Shin.
- **Year** — 2018.
- **Venue or supplied version** — NeurIPS.
- **arXiv** — 1807.03888v2.
- **Research problem** — Detecting distributional and adversarial abnormalities in trained classifiers.
- **Proposed method** — Fit class-conditional Gaussian feature models with tied covariance and use Mahalanobis scores, including multiple feature levels.
- **Main findings** — The authors report gains on benchmark OOD and adversarial detection tasks.
- **Relevant limitations** — The reported endpoints differ from fixed-prediction selective classification error.
- **Similarity to our work** — Class-conditional representation distance and intermediate-layer scoring.
- **Difference from our work** — Our primary distance is Euclidean to the fixed ensemble-predicted class. H7 is a separate exploratory geometry comparison.
- **Claim this reference supports** — Class-conditional feature distance and Mahalanobis confidence are prior art.

`paper/references/pdfs/MahalonobisDistanceDNN.pdf`

### Deep k-Nearest Neighbors: Towards Confident, Interpretable and Robust Deep Learning

- **Authors** — Nicolas Papernot, Patrick McDaniel.
- **Year** — 2018.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 1803.04765v1.
- **Research problem** — Improving confidence and interpretability using training examples.
- **Proposed method** — Retrieve neighbors across hidden layers and use their class support in a conformal prediction framework.
- **Main findings** — The paper demonstrates layerwise neighbor evidence and reports results on confidence and robustness in its tasks.
- **Relevant limitations** — Requires retained training representations and neighbor searches.
- **Similarity to our work** — Uses class evidence in a trained network’s representation space.
- **Difference from our work** — Our method stores centroids, scores fixed predictions, and compares novelty across networks.
- **Claim this reference supports** — Training-set support in hidden layers is an established confidence signal.

`paper/references/pdfs/DeepKNNRobustAI.pdf`

### The Hidden Uncertainty in a Neural Network’s Activations

- **Authors** — Janis Postels, Hermann Blum, Yannick Strümpler, Cesar Cadena, Roland Siegwart, Luc Van Gool, Federico Tombari.
- **Year** — 2021.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 2012.03082v2.
- **Research problem** — Whether latent distributions encode epistemic and aleatoric uncertainty.
- **Proposed method** — Estimate latent surprise from negative log likelihood and study predictive entropy from output-conditional representations across layers.
- **Main findings** — Deeper layers show behavior similar to established uncertainty methods in the authors’ experiments. Additional regularization improved OOD detection with ambiguous near-distribution calibration.
- **Relevant limitations** — Regularization and layer effects are task-dependent.
- **Similarity to our work** — Studies internal uncertainty and compares layer depth.
- **Difference from our work** — Our target is observed classification error and our novelty measure is predicted-class distance.
- **Claim this reference supports** — Layer depth can affect the utility of latent uncertainty scores.

`paper/references/pdfs/HiddenUncertainty.pdf`

### A Framework for Uncertainty Quantification Based on Nearest Neighbors Across Layers

- **Authors** — Miguel N. Font, José L. Jorro-Aragoneses, Carlos M. Alaíz.
- **Year** — 2025.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 2506.19895v1.
- **Research problem** — Identifying classification errors from the evolution of activations across layers.
- **Proposed method** — Retrieve training neighbors at each layer and derive Decision Change and Layer Uncertainty scores.
- **Main findings** — The authors report improvement over softmax confidence in their CIFAR-10 and MNIST experiments.
- **Relevant limitations** — Evidence is tied to the evaluated datasets and neighbor retrieval setup.
- **Similarity to our work** — Compares hidden-layer signals with output confidence for misclassification detection.
- **Difference from our work** — Our feature ablation aggregates one standardized distance per independently trained member.
- **Claim this reference supports** — Comparing layers and output scores for error detection has direct precedent.

`paper/references/pdfs/QuantifyUncertaintyLayers.pdf`

### Auditing Latent-Space Monitors for Autonomous Driving

- **Authors** — Nikhil Kamalkumar Advani, Vishwajeet Shivaji Hogale, Saurav Kumar.
- **Year** — 2026.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 2609.30557v1.
- **Research problem** — Whether latent access adds value for online driving failure monitors.
- **Proposed method** — Compare latent probes, strong non-latent monitors, and combined monitors for LaneSegNet and VAD failure endpoints.
- **Main findings** — Latent vs non-latent AUROC was 0.780 vs 0.825 for high Chamfer error and 0.868 vs 0.924 for VAD mean-ADE failure. Adding latent features to the stronger baselines yielded no statistically resolved improvement.
- **Relevant limitations** — Two evaluated driving systems and endpoint-specific conclusions.
- **Similarity to our work** — Direct comparison against strong observable baselines for incremental value.
- **Difference from our work** — Our setting uses CIFAR-10, predicted-class novelty, and AURC with matched coverage.
- **Claim this reference supports** — Predictive latent features can fail to add measurable value after strong baseline controls.

`paper/references/pdfs/LatentSpaceMonitors.pdf`

## Broader evaluation

### Benchmarking Neural Network Robustness to Common Corruptions and Perturbations

- **Authors** — Dan Hendrycks, Thomas Dietterich.
- **Year** — 2019.
- **Venue or supplied version** — ICLR.
- **arXiv** — 1903.12261v1.
- **Research problem** — Benchmarking common corruption and perturbation robustness.
- **Proposed method** — Define standardized benchmarks with controlled corruptions at multiple severities and assess model robustness.
- **Main findings** — The benchmarks expose robustness differences and support systematic comparison by corruption.
- **Relevant limitations** — Synthetic corruptions represent a specific class of shifts.
- **Similarity to our work** — Provides the corruption benchmark used for our transfer evaluation.
- **Difference from our work** — Our outcome measures detection of fixed classifier errors and detector adaptation.
- **Claim this reference supports** — Corruption severity and type should be defined and reported explicitly.

`paper/references/pdfs/BenchmarkingNN.pdf`

### Intra-Class Probabilistic Embeddings for Uncertainty Estimation in Vision-Language Models

- **Authors** — Zhenxiang Lin, Maryam Haghighat, Will Browne, Dimity Miller.
- **Year** — 2025.
- **Venue or supplied version** — arXiv version supplied.
- **arXiv** — 2511.22019v2.
- **Research problem** — Detecting erroneous predictions in contrastive vision–language models.
- **Proposed method** — Project visual features and fit class-specific multivariate Gaussian embeddings in a post-hoc procedure.
- **Main findings** — The paper reports error detection gains over evaluated VLM baselines across five datasets, plus few-shot and shift results.
- **Relevant limitations** — The results concern contrastive VLMs and their evaluated settings.
- **Similarity to our work** — Uses class-conditioned feature typicality for error detection.
- **Difference from our work** — Our setting uses within-member novelty from supervised CNNs and isolates aggregation and dispersion effects.
- **Claim this reference supports** — Class-conditional feature consistency has prior application to misclassification detection beyond standard CNNs.

`paper/references/pdfs/UncertaintyVLMs.pdf`

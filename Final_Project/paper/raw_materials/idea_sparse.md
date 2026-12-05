# Beyond Ensemble Agreement — research idea and writing brief

## Manuscript instructions

Working title: Beyond Ensemble Agreement — Detecting Confident Neural Network Failures Using Internal Representations.

Write an empirical audit of selective classification on CIFAR-10. Preserve H1 as the original primary hypothesis and report its unfavorable outcome. Present mean novelty as a secondary incremental result. Keep the original fitted ensemble separate from the ten fresh ensembles and keep all previously inspected-test follow-ups exploratory, even when run on fresh fits. Include negative and inconclusive findings and report absolute performance alongside paired changes. Use traceable numbers from the experiment log and specify the comparison sign, detector family, condition, subset, and coverage where applicable. The unit of replication is one three-member ensemble.

Treat distance-based confidence and deep ensembles as prior art. The contribution is the controlled within-architecture comparison of mean, variation and maximum novelty against simple and learned output rankings. Describe the adaptation result with its tradeoff across corruptions. Use the verified literature notes and preserve the scope of each reference. Avoid causal claims, new-dataset claims, and treating fixed-coverage results as frozen-threshold deployment results.

## Research idea

### 1. Problem

Deep networks can be confidently wrong. Deep ensembles improve uncertainty estimates, but disagreement-based measures fail when **all members confidently predict the same incorrect class**. Models that agree on the *label* may still differ in how *typical* they consider the input. This project tests whether that difference is useful for detecting errors.

### 2. Research objective and question

Determine whether **variation in class-conditional representation novelty across independently trained networks** improves error detection beyond (a) output uncertainty and (b) average representation novelty.

Main question: can models that agree on a class prediction still reveal useful differences in how typical they consider an input?

### 3. Notation

- `M = 3` ensemble members. `h_m(x)` = penultimate representation of model `m`. `y_hat(x)` = ensemble prediction.
- `d~_m(x)` = standardized class-conditional novelty of model `m` (defined in Section 7).
- Output features `Z_out = [c, H, M_margin, I]` (confidence, entropy, margin, mutual information).
- `d_bar(x) = (1/M) * sum_m d~_m(x)` (mean novelty)
- `D_novelty(x) = std_m d~_m(x)` (novelty variation across models)
- `d_max(x) = max_m d~_m(x)` (maximum novelty)

### 4. Hypotheses

**H1 (primary): cross-model novelty variation adds value beyond mean novelty.**
`AURC(Z_out, d_bar, D_novelty) < AURC(Z_out, d_bar)`
- **Null (H0):** adding `D_novelty` does not reduce AURC (the difference is zero or positive).
- Supported only if `ΔAURC = AURC(C) - AURC(B) < 0` AND the paired bootstrap CI excludes zero. A negative point estimate with a CI spanning zero is *not* support; report it as inconclusive.

Secondary hypotheses (each with its own null of "no improvement"):
- **H2:** mean novelty improves on output-only. `AURC(B) < AURC(A)`.
- **H3:** maximum novelty adds value beyond mean + variation. `AURC(D) < AURC(C)`.
- **H4 (unanimous agreement):** the representation features help detect errors *within* the subset where all 3 models predict the same class, including the confident subset (`c >= 0.9`).
- **H5 (distribution shift):** representation features remain useful on CIFAR-10-C even though the detector is trained only on clean data. This may fail: distances can rise for both correct and incorrect corrupted images, destroying discriminative power.
- **H6 (nonlinearity):** the MLP detector beats logistic regression on the same features. If not, say so; linear is then sufficient.

Optional hypotheses (only after the primary experiment is done; see Section 9):
- **H7:** covariance-aware (Mahalanobis) novelty beats Euclidean novelty.
- **H8:** representation depth matters: later layers detect decision-related errors better; earlier layers detect low-level corruptions better.

H1 is the primary experiment. All others are extensions and **must not delay H1**.

### Contribution framing

The contribution is a controlled ablation of mean, cross-model variation, and maximum predicted-class novelty on top of strong output baselines, with targeted agreement and distribution-shift evaluations. The distance-based ingredients have prior art. Keep the original hypothesis order even when the secondary mean-novelty result is favorable.

Research protocol (`AGENTS.md`)

## Methodology

### Fixed predictions and output uncertainty

For member logits $f_m(x)$, $p_m(x)=\operatorname{softmax}(f_m(x))$, $\bar p=M^{-1}\sum_m p_m$, $M=3$, and $\hat y=\arg\max_k\bar p_k$. The detector target is $e=\mathbf 1[\hat y\ne y]$. Let $H(q)=-\sum_k q_k\log(\max(q_k,10^{-300}))$ with natural logarithms. Softmax uses float64 logits and subtracts the maximum scaled logit before exponentiation. An argmax tie returns the first maximum in class-index order. Output features are $c=\max_k\bar p_k$, $H(\bar p)$, margin $\bar p_{(1)}-\bar p_{(2)}$, and mutual information $H(\bar p)-M^{-1}\sum_m H(p_m)$. Standalone risk rankings use negative confidence, negative margin, entropy, or mutual information. For shared temperature $T$, define $\bar p^{(T)}(x)=M^{-1}\sum_m\operatorname{softmax}(f_m(x)/T)$. Fit $u=\log T$ by bounded scalar minimization over $[-4,4]$ of
$$
-\frac{1}{|V|}\sum_{i\in V}\log\max\bigl(\bar p^{(e^u)}_{y_i}(x_i),10^{-300}\bigr).
$$
The calibrated baseline risk is $-\max_k\bar p^{(T)}_k$. The uncalibrated ensemble prediction still defines the class used for novelty and the error target. Unanimity uses member softmax argmaxes, and the confident-unanimous mask additionally requires uncalibrated $c\ge 0.9$.

### Representation novelty

Each CIFAR ResNet-18 yields a 512-dimensional globally pooled penultimate feature $h_m(x)$. For CNN-training examples of class $k$, form $\mu_{mk}=|S_k|^{-1}\sum_{i\in S_k}h_m(x_i)$. For any scored input, $d_m(x)=\|h_m(x)-\mu_{m,\hat y(x)}\|_2$. Standardize each member's distances using that member's detector-training predicted-class distance mean and population standard deviation. The exact transformation is $z_m=(d_m-\mu_{d_m})/(\sigma_{d_m}+10^{-8})$. With standardized distances $z_m$, aggregate $\bar d=M^{-1}\sum_m z_m$, $D=\sqrt{M^{-1}\sum_m(z_m-\bar d)^2}$, and $d_{\max}=\max_m z_m$. These operate on scalar distances in each member's own feature space.

H7 replaces Euclidean distance with $\sqrt{v^\top\Sigma_m^{-1}v}$ for $v=h_m-\mu_{m,\hat y}$, where $\Sigma_m$ is one Ledoit–Wolf covariance per member, pooled across CNN-training true-class residuals $h_m(x_i)-\mu_{m,y_i}$ with `assume_centered=True`. The code computes $\|L_m^{-1}v\|_2$ by triangular solve for $L_mL_m^\top=\Sigma_m$. Both extensions fit their own distance normalization on detector-train. H8 uses spatially averaged stage 1, 2, and 4 features of dimension 64, 128, and 512, respectively.

### Detector and acceptance

| Arm | Inputs | Dimension |
|---|---|---:|
| A | Four output features | 4 |
| B | A + mean novelty | 5 |
| C | B + novelty variation | 6 |
| D | C + maximum novelty | 7 |

For selected raw feature vector $a$, detector input $u_j=(a_j-\mu_{a_j})/\mathrm{scale}_j$ uses scikit-learn StandardScaler fit on the detector-training rows. This is a separate transformation from per-member distance normalization. The scaler uses population variance and assigns unit scale to features it treats as constant.

For logistic regression, $\ell=w^\top u+b$ and $s=\operatorname{sigmoid}(\ell)$. The fitted scikit-learn model uses LBFGS, an unpenalized intercept, unweighted binary log loss and L2 regularization with $C=1$ and a 2,000-iteration cap. In summed-loss form the objective is $\sum_i[\operatorname{softplus}(\ell_i)-e_i\ell_i]+\|w\|_2^2/(2C)$. For the MLP, $\ell=w_2^\top\operatorname{ReLU}(W_1u+b_1)+b_2$ with 32 hidden units. Training applies mean BCEWithLogits per minibatch, mathematically $\operatorname{mean}_i[\operatorname{softplus}(\ell_i)-e_i\ell_i]$, and inference applies sigmoid. In the clean protocol, the MLP retains the first epoch attaining the minimum validation AURC and selects the seed by minimum validation AURC, breaking seed ties by lowest seed.

For requested coverage $q$, sort the full clean validation risk scores in ascending order and set $\tau_q=s^{\mathrm{val}}_{(\lceil qN_{\mathrm{val}}\rceil)}$ using one-based indices. Accept an example if $s\le\tau_q$. Validation score ties at the boundary can increase accepted coverage. Unanimous and confident-unanimous evaluation use this same full-validation threshold within their masks. Matched-coverage evaluation instead ranks the examples within each evaluated subset.

### Evaluation

Sort by ascending risk score, breaking ties by original image ID. At prefix size $k$, accepted errors $E_k=\sum_{i=1}^k e_{(i)}$, coverage $k/N$, and selective risk $r_k=E_k/k$. AURC is $N^{-1}\sum_{k=1}^N r_k$. Matched coverage $q$ uses $k=\lceil qN\rceil$, so the realized fraction is $k/N$ when $qN$ is nonintegral. At a frozen threshold, actual coverage is the accepted count divided by $N$ and actual risk is accepted errors divided by the accepted count. Frozen-threshold risk is missing when no examples are accepted. Empty subsets have missing ranking metrics and coverage. AUROC treats errors as positives and equals $P(s_{error}>s_{correct})+\tfrac12P(s_{error}=s_{correct})$. The generic metric computes AUROC when both classes are present. Final and adaptation subset reporting additionally suppresses AUROC when either class has fewer than 20 examples. See the experiment and statistics files for contrasts and uncertainty.

Feature and training code (`src/validation.py`), metric code (`src/metrics.py`), threshold and evaluation code (`src/final_evaluation.py`), extension methods (`src/extension_methods.py`)

### Adaptation and exploratory scoring definitions

- Development noise takes uint8 input $I$, independently samples pixel/channel noise $\epsilon\sim\mathcal N(0,\sigma^2)$, and computes $I'=\lfloor255\,\operatorname{clip}(I/255+\epsilon,0,1)\rfloor$ by conversion back to uint8. The NumPy seed sequence takes the base corruption seed, split code, source ID and severity. Adapted MLP selection minimizes $\tfrac14\sum_c\operatorname{AURC}_c$ on the four development validation conditions. Adapted feature scaling uses the combined detector-training mixture. Per-member distance normalization stays frozen from clean detector-train and score thresholds use only clean validation rows.
- The one-distance swap adds either $\bar d$ or one validation-selected $z_m$ to the four output features. The logit follow-up starts from 30 raw logits in member-major class order and the four output features, then adds $\bar d$, $d_{\max}$, and finally $D$ in that order. Its last step therefore compares 37 versus 36 inputs, while primary H1 compares six versus five.
- For raw margin $g=\bar p_{(1)}-\bar p_{(2)}$, the margin pilot's nonzero-weight score is $-(g-\mu_g)/\sigma_g+\lambda |J|^{-1}\sum_{j\in J}(a_j-\mu_j)/\sigma_j$, where $J$ indexes the chosen novelty columns. Means and population scales use detector-train, with zero scales replaced by one. At $\lambda=0$ the code returns raw $-g$. The validation grid is $\lambda\in\{0,0.01,0.025,0.05,0.1,0.2,0.4,0.8\}$. The full-set fusion uses a single mean-novelty column, and the member pilot uses selected standardized member-novelty columns.

Additional implementation provenance: `src/adaptation.py`, `src/member_swap.py`, `src/logit_ablation.py`, `src/margin_followup.py`.

## Related work evidence

The 12 entries are based on the supplied PDFs. Publication venues are given where established for the supplied work. Entries labeled arXiv identify the supplied version. Ovadia et al. (2019) is named separately in the project protocol and has no PDF among these 12.

### Predictive uncertainty

#### Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles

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

`papers/SimpleUncertaintyDeepEnsembles.pdf`

#### Uncertainty Estimation by Density Aware Evidential Deep Learning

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

`papers/UncertaintyEDL.pdf`

### Calibration and selective classification

#### On Calibration of Modern Neural Networks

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

`papers/ConfidenceCalibrationNN.pdf`

#### Selective Classification for Deep Neural Networks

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

`papers/SelectiveClassificationDNN.pdf`

#### How to Fix a Broken Confidence Estimator: Evaluating Post-hoc Methods for Selective Classification with Deep Neural Networks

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

`papers/MethodsForSelClass.pdf`

### Representations and internal uncertainty

#### A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks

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

`papers/MahalonobisDistanceDNN.pdf`

#### Deep k-Nearest Neighbors: Towards Confident, Interpretable and Robust Deep Learning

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

`papers/DeepKNNRobustAI.pdf`

#### The Hidden Uncertainty in a Neural Network’s Activations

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

`papers/HiddenUncertainty.pdf`

#### A Framework for Uncertainty Quantification Based on Nearest Neighbors Across Layers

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

`papers/QuantifyUncertaintyLayers.pdf`

#### Auditing Latent-Space Monitors for Autonomous Driving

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

`papers/LatentSpaceMonitors.pdf`

### Broader evaluation

#### Benchmarking Neural Network Robustness to Common Corruptions and Perturbations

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

`papers/BenchmarkingNN.pdf`

#### Intra-Class Probabilistic Embeddings for Uncertainty Estimation in Vision-Language Models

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

`papers/UncertaintyVLMs.pdf`

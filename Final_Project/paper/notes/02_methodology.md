# Methodology

## Fixed predictions and output uncertainty

For member logits $f_m(x)$, $p_m(x)=\operatorname{softmax}(f_m(x))$, $\bar p=M^{-1}\sum_m p_m$, $M=3$, and $\hat y=\arg\max_k\bar p_k$. The detector target is $e=\mathbf 1[\hat y\ne y]$. Let $H(q)=-\sum_k q_k\log(\max(q_k,10^{-300}))$ with natural logarithms. Softmax uses float64 logits and subtracts the maximum scaled logit before exponentiation. An argmax tie returns the first maximum in class-index order. Output features are $c=\max_k\bar p_k$, $H(\bar p)$, margin $\bar p_{(1)}-\bar p_{(2)}$, and mutual information $H(\bar p)-M^{-1}\sum_m H(p_m)$. Standalone risk rankings use negative confidence, negative margin, entropy, or mutual information. For shared temperature $T$, define $\bar p^{(T)}(x)=M^{-1}\sum_m\operatorname{softmax}(f_m(x)/T)$. Fit $u=\log T$ by bounded scalar minimization over $[-4,4]$ of
$$
-\frac{1}{|V|}\sum_{i\in V}\log\max\bigl(\bar p^{(e^u)}_{y_i}(x_i),10^{-300}\bigr).
$$
The calibrated baseline risk is $-\max_k\bar p^{(T)}_k$. The uncalibrated ensemble prediction still defines the class used for novelty and the error target. Unanimity uses member softmax argmaxes, and the confident-unanimous mask additionally requires uncalibrated $c\ge 0.9$.

## Representation novelty

Each CIFAR ResNet-18 yields a 512-dimensional globally pooled penultimate feature $h_m(x)$. For CNN-training examples of class $k$, form $\mu_{mk}=|S_k|^{-1}\sum_{i\in S_k}h_m(x_i)$. For any scored input, $d_m(x)=\|h_m(x)-\mu_{m,\hat y(x)}\|_2$. Standardize each member's distances using that member's detector-training predicted-class distance mean and population standard deviation. The exact transformation is $z_m=(d_m-\mu_{d_m})/(\sigma_{d_m}+10^{-8})$. With standardized distances $z_m$, aggregate $\bar d=M^{-1}\sum_m z_m$, $D=\sqrt{M^{-1}\sum_m(z_m-\bar d)^2}$, and $d_{\max}=\max_m z_m$. These operate on scalar distances in each member's own feature space.

H7 replaces Euclidean distance with $\sqrt{v^\top\Sigma_m^{-1}v}$ for $v=h_m-\mu_{m,\hat y}$, where $\Sigma_m$ is one Ledoit–Wolf covariance per member, pooled across CNN-training true-class residuals $h_m(x_i)-\mu_{m,y_i}$ with `assume_centered=True`. The code computes $\|L_m^{-1}v\|_2$ by triangular solve for $L_mL_m^\top=\Sigma_m$. Both extensions fit their own distance normalization on detector-train. H8 uses spatially averaged stage 1, 2, and 4 features of dimension 64, 128, and 512, respectively.

## Detector and acceptance

| Arm | Inputs | Dimension |
|---|---|---:|
| A | Four output features | 4 |
| B | A + mean novelty | 5 |
| C | B + novelty variation | 6 |
| D | C + maximum novelty | 7 |

For selected raw feature vector $a$, detector input $u_j=(a_j-\mu_{a_j})/\mathrm{scale}_j$ uses scikit-learn StandardScaler fit on the detector-training rows. This is a separate transformation from per-member distance normalization. The scaler uses population variance and assigns unit scale to features it treats as constant.

For logistic regression, $\ell=w^\top u+b$ and $s=\operatorname{sigmoid}(\ell)$. The fitted scikit-learn model uses LBFGS, an unpenalized intercept, unweighted binary log loss and L2 regularization with $C=1$ and a 2,000-iteration cap. In summed-loss form the objective is $\sum_i[\operatorname{softplus}(\ell_i)-e_i\ell_i]+\|w\|_2^2/(2C)$. For the MLP, $\ell=w_2^\top\operatorname{ReLU}(W_1u+b_1)+b_2$ with 32 hidden units. Training applies mean BCEWithLogits per minibatch, mathematically $\operatorname{mean}_i[\operatorname{softplus}(\ell_i)-e_i\ell_i]$, and inference applies sigmoid. In the clean protocol, the MLP retains the first epoch attaining the minimum validation AURC and selects the seed by minimum validation AURC, breaking seed ties by lowest seed.

For requested coverage $q$, sort the full clean validation risk scores in ascending order and set $\tau_q=s^{\mathrm{val}}_{(\lceil qN_{\mathrm{val}}\rceil)}$ using one-based indices. Accept an example if $s\le\tau_q$. Validation score ties at the boundary can increase accepted coverage. Unanimous and confident-unanimous evaluation use this same full-validation threshold within their masks. Matched-coverage evaluation instead ranks the examples within each evaluated subset.

## Evaluation

Sort by ascending risk score, breaking ties by original image ID. At prefix size $k$, accepted errors $E_k=\sum_{i=1}^k e_{(i)}$, coverage $k/N$, and selective risk $r_k=E_k/k$. AURC is $N^{-1}\sum_{k=1}^N r_k$. Matched coverage $q$ uses $k=\lceil qN\rceil$, so the realized fraction is $k/N$ when $qN$ is nonintegral. At a frozen threshold, actual coverage is the accepted count divided by $N$ and actual risk is accepted errors divided by the accepted count. Frozen-threshold risk is missing when no examples are accepted. Empty subsets have missing ranking metrics and coverage. AUROC treats errors as positives and equals $P(s_{error}>s_{correct})+\tfrac12P(s_{error}=s_{correct})$. The generic metric computes AUROC when both classes are present. Final and adaptation subset reporting additionally suppresses AUROC when either class has fewer than 20 examples. See the experiment and statistics files for contrasts and uncertainty.

Feature and training code (`src/validation.py`), metric code (`src/metrics.py`), threshold and evaluation code (`src/final_evaluation.py`), extension methods (`src/extension_methods.py`)

## Adaptation and exploratory scoring definitions

- Development noise takes uint8 input $I$, independently samples pixel/channel noise $\epsilon\sim\mathcal N(0,\sigma^2)$, and computes $I'=\lfloor255\,\operatorname{clip}(I/255+\epsilon,0,1)\rfloor$ by conversion back to uint8. The NumPy seed sequence takes the base corruption seed, split code, source ID and severity. Adapted MLP selection minimizes $\tfrac14\sum_c\operatorname{AURC}_c$ on the four development validation conditions. Adapted feature scaling uses the combined detector-training mixture. Per-member distance normalization stays frozen from clean detector-train and score thresholds use only clean validation rows.
- The one-distance swap adds either $\bar d$ or one validation-selected $z_m$ to the four output features. The logit follow-up starts from 30 raw logits in member-major class order and the four output features, then adds $\bar d$, $d_{\max}$, and finally $D$ in that order. Its last step therefore compares 37 versus 36 inputs, while primary H1 compares six versus five.
- For raw margin $g=\bar p_{(1)}-\bar p_{(2)}$, the margin pilot's nonzero-weight score is $-(g-\mu_g)/\sigma_g+\lambda |J|^{-1}\sum_{j\in J}(a_j-\mu_j)/\sigma_j$, where $J$ indexes the chosen novelty columns. Means and population scales use detector-train, with zero scales replaced by one. At $\lambda=0$ the code returns raw $-g$. The validation grid is $\lambda\in\{0,0.01,0.025,0.05,0.1,0.2,0.4,0.8\}$. The full-set fusion uses a single mean-novelty column, and the member pilot uses selected standardized member-novelty columns.

Additional implementation provenance: `src/adaptation.py`, `src/member_swap.py`, `src/logit_ablation.py`, `src/margin_followup.py`.

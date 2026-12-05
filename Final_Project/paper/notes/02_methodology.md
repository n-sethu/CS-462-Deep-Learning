# Methodology

## Fixed predictions and output uncertainty

For member logits $f_m(x)$, $p_m(x)=\operatorname{softmax}(f_m(x))$, $\bar p=M^{-1}\sum_m p_m$, $M=3$, and $\hat y=\arg\max_k\bar p_k$. The detector target is $e=\mathbf 1[\hat y\ne y]$. Let $H(q)=-\sum_kq_k\log q_k$ with natural logarithms. Output features are $c=\max_k\bar p_k$, $H(\bar p)$, margin $\bar p_{(1)}-\bar p_{(2)}$, and mutual information $H(\bar p)-M^{-1}\sum_m H(p_m)$. Standalone risk rankings use negative confidence, negative margin, entropy, or mutual information. Shared temperature $T$ minimizes validation negative log likelihood after averaging $\operatorname{softmax}(f_m/T)$ across members. Calibrated confidence is a ranking score for the fixed uncalibrated predictions.

## Representation novelty

Each CIFAR ResNet-18 yields a 512-dimensional globally pooled penultimate feature $h_m(x)$. For CNN-training examples of class $k$, form $\mu_{mk}=|S_k|^{-1}\sum_{i\in S_k}h_m(x_i)$. For any scored input, $d_m(x)=\|h_m(x)-\mu_{m,\hat y(x)}\|_2$. Standardize each member's distances using that member's detector-training predicted-class distance mean and population standard deviation. The exact transformation is $z_m=(d_m-\mu_{d_m})/(\sigma_{d_m}+10^{-8})$. With standardized distances $z_m$, aggregate $\bar d=M^{-1}\sum_m z_m$, $D=\sqrt{M^{-1}\sum_m(z_m-\bar d)^2}$, and $d_{\max}=\max_m z_m$. These operate on scalar distances in each member's own feature space.

H7 replaces Euclidean distance with $\sqrt{v^\top\Sigma_m^{-1}v}$ for $v=h_m-\mu_{m,\hat y}$, using Cholesky solves and a Ledoit–Wolf covariance fit to CNN-training true-class residuals. H8 uses spatially averaged stage 1, 2, and 4 features of dimension 64, 128, and 512, respectively.

## Detector and acceptance

| Arm | Inputs | Dimension |
|---|---|---:|
| A | Four output features | 4 |
| B | A + mean novelty | 5 |
| C | B + novelty variation | 6 |
| D | C + maximum novelty | 7 |

Scale inputs using statistics from detector-training rows. Logistic regression uses a linear logit and L2 regularization (C=1). The MLP logit is $w_2^\top\operatorname{ReLU}(W_1z+b_1)+b_2$ with 32 hidden units. Both estimate $s=\operatorname{sigmoid}(\ell)$ via binary logistic loss, $-e\log s-(1-e)\log(1-s)$, with the MLP using BCEWithLogits. The detector accepts when its risk score is at or below the validation-frozen threshold, otherwise it abstains.

## Evaluation

Sort by ascending risk score, breaking ties by original image ID. At prefix size $k$, accepted errors $E_k=\sum_{i=1}^k e_{(i)}$, coverage $k/N$, and selective risk $r_k=E_k/k$. AURC is $N^{-1}\sum_{k=1}^N r_k$. Matched coverage $q$ uses $k=\lceil qN\rceil$. At a frozen threshold, actual coverage is the accepted count divided by $N$ and actual risk is accepted errors divided by the accepted count. AUROC treats errors as positives and equals $P(s_{error}>s_{correct})+\tfrac12P(s_{error}=s_{correct})$. Final subset reporting suppresses AUROC when either class has fewer than 20 examples. See the experiment and statistics files for contrasts and uncertainty.

Feature and training code (`src/validation.py`), metric code (`src/metrics.py`), threshold and evaluation code (`src/final_evaluation.py`), extension methods (`src/extension_methods.py`)

# Research idea

## 1. Problem

Deep networks can be confidently wrong. Deep ensembles improve uncertainty estimates, but disagreement-based measures fail when **all members confidently predict the same incorrect class**. Models that agree on the *label* may still differ in how *typical* they consider the input. This project tests whether that difference is useful for detecting errors.

## 2. Research objective and question

Determine whether **variation in class-conditional representation novelty across independently trained networks** improves error detection beyond (a) output uncertainty and (b) average representation novelty.

Main question: can models that agree on a class prediction still reveal useful differences in how typical they consider an input?

## 3. Notation

- `M = 3` ensemble members. `h_m(x)` = penultimate representation of model `m`. `y_hat(x)` = ensemble prediction.
- `d~_m(x)` = standardized class-conditional novelty of model `m` (defined in Section 7).
- Output features `Z_out = [c, H, M_margin, I]` (confidence, entropy, margin, mutual information).
- `d_bar(x) = (1/M) * sum_m d~_m(x)` (mean novelty)
- `D_novelty(x) = std_m d~_m(x)` (novelty variation across models)
- `d_max(x) = max_m d~_m(x)` (maximum novelty)

## 4. Hypotheses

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

## Contribution framing

The contribution is a controlled ablation of mean, cross-model variation, and maximum predicted-class novelty on top of strong output baselines, with targeted agreement and distribution-shift evaluations. The distance-based ingredients have prior art. Keep the original hypothesis order even when the secondary mean-novelty result is favorable.

Research protocol (`AGENTS.md`)

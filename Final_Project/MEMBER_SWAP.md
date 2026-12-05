# One-distance-feature swap

The ten saved CIFAR-10 ensembles each use fixed predictions and disjoint saved
CNN-train, detector-train, and validation splits. The three distance variants
are already cached as predicted-class standardized Euclidean novelty, using
CNN-train centroids and the original per-member normalization from detector-train.
The two novelty MLPs each receive one extra feature. One uses the original
three-member mean, and one uses a single member. The output-only MLP uses the
same four uncertainty summaries and training procedure. Report raw ensemble
margin alongside the fitted models.

Refit each arm with the same 32-unit MLP, Adam recipe, 200-epoch cap, patience
20 and seeds 11/22/33. Fit downstream feature scalers on detector-train.
Choose checkpoints and seeds by clean validation AURC. The single-member arm
searches all three members using the same per-member seed budget, giving it
three member candidates versus the one fixed mean feature. Save choices and
hashes before opening any test input.

The primary contrast is three versus one on the full clean set, measured by
accepted-error difference at matched 90% coverage. Report AURC and the
confident-unanimous subset separately, plus comparisons with output-only and
raw margin. Report paired 95% ensemble bootstrap intervals over 10,000 draws.
These intervals condition on the same images and split. Exact coverage ranks
and accepts the lowest-risk 9,000 test images overall. It measures a fixed
budget rather than the coverage attained by a deployment threshold.
CIFAR-10 results are exploratory because the test images were previously used.

The minimum worthwhile three-member gain is five fewer accepted errors per
10,000 images. For a later separately approved ImageNet transfer evaluation,
carry both arms forward if the full-set upper interval bound for three minus
one is at most −5 and the three-member arm beats margin at the same coverage.
Lead with the single-member detector if it beats margin and the lower bound
for three minus one is above −5. All other cases leave the ensemble-specific
decision unresolved. An ImageNet evaluation would freeze checkpoint identities,
data partitions and the analysis before scoring the final subset. A single
ImageNet ensemble provides a transfer check conditional on its checkpoints.

Run on iLab from the project root. The CPU array requests at most two
concurrent tasks and uses no GPUs. Aggregate after all ten succeed.

```bash
mkdir -p results/member_swap
sbatch scripts/member_swap.slurm
sbatch --dependency=afterok:ARRAY_JOB_ID scripts/member_swap_summary.slurm
```

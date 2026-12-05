# Failure detection beyond ensemble margin

## Hypotheses

**Screening hypothesis.** On fixed clean ensemble predictions, adding mean
predicted-class novelty reduces AURC relative to the validation-selected
output-only reference. The null is zero or worse AURC. Raw ensemble margin
is an explicit comparator throughout. The full clean set is primary.
The confident-unanimous subset (all members predict the same class and
uncalibrated ensemble confidence is at least 0.9) tests where any gain occurs.
Errors accepted at 90% coverage measure operational value in each population.

**Conditional ensemble hypothesis.** With the same ensemble outputs and
predictions, using three frozen members' representations reduces AURC
relative to using the best validation-selected single member's representation.
The null is zero or worse AURC. The two-member result describes how gains
change with the number of feature sources. Prior dispersion experiments
addressed a different feature ablation.

## Run order

1. `cached` pairs the saved four-summary MLP plus mean novelty against raw
   ensemble margin. It reads the clean test cache without fitting a detector.
2. `freeze` chooses an output reference per ensemble by full-set clean
   validation AURC, including raw margin, confidence, entropy, mutual
   information, shared-temperature confidence, and the existing output-only
   LR and selected MLP. It also selects the novelty weight for a sum of
   standardized negative ensemble margin and mean novelty. Fit both scales on
   detector-train only. The fixed weight grid includes zero, which directly
   returns the original margin scores. Ties favor earlier output reference
   order and smaller novelty weights. This stage reads development data only.
3. `screen` compares both feature scores to margin and the frozen output
   reference. Scores and predictions are identical across subset evaluations.
   For each comparison report paired AURC, accepted errors at 90% coverage,
   and counts of newly rejected and newly accepted errors. Rank by risk and
   break ties by image ID. Keep ceil(0.9 × subset size) images.
4. `members` runs a cached centroid pilot only when the screen clears the
   compute criterion. For each feature count, average the individually scaled
   member novelty scores and fit the same margin fusion weight. Choose the
   member or pair on validation. The full member set is fixed. The primary
   pilot contrast is three versus one. The pilot uses the same raw margin
   anchor in all tiers and also compares three members with the selected
   output-only reference. The matched centroid pilot alone cannot establish
   superiority to a stronger single-member feature detector.

Use the ten replications as units and keep the original discovery ensemble
separate. Output includes mean differences, number of ensembles favoring
each contrast and pointwise 95% paired percentile intervals from 10,000
ensemble bootstrap draws. Shared test images, a single split and one CNN
architecture limit the interpretation. The CIFAR-10 test images were
previously inspected, so this is exploratory. The subset and multiple
contrasts do not provide independent confirmation.

## Compute criterion

Advance to the cached member pilot if the **same feature score** beats
both output comparators on a given population, with both 95% upper interval
bounds below zero for AURC and accepted errors, and a mean reduction of at
least five errors overall or three within the confident-unanimous subset.
These absolute thresholds govern compute allocation. A subset-only pass
supports a subset-specific follow-up and leaves the primary full-set
hypothesis unchanged.

If the centroid pilot shows practical benefit, freeze an expanded comparison
before requesting fresh evaluation data. Include a strong single-member
regularized feature probe targeted at ensemble errors and a CANARY-style
predicted-class kNN typicality score. Compare the same feature recipe for
one and multiple members, with the strongest output reference in each
detector. Audit nearest-rival distance as a distinct feature so class ambiguity
and general atypicality can be distinguished. Keep calibration and fixed
coverage ranking separate. These expanded experiments require a separate
feature extraction and evaluation protocol. A new dataset extends the
course project's CIFAR-10 scope.

## Commands

```bash
scripts/run_margin_followup.sh cached
scripts/run_margin_followup.sh freeze
scripts/run_margin_followup.sh screen
scripts/run_margin_followup.sh members
# Or run all four steps in order
scripts/run_margin_followup.sh all
```

The scripts use the saved replication caches from `results/replication`.
Use `--replication PATH` to override the input location and `--output PATH`
for a fresh output directory. Default outputs are under
`results/margin_followup`. The runner records hashes for the development
inputs, frozen source and test tables. No GPU or CNN training is required.

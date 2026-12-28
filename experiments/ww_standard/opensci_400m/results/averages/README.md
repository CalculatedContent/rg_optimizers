# Whole-model α for Open-Sci 400M

[Seven-page report](averages.pdf) · [All models and steps](model_alpha.csv) · [All methods](methods_summary.csv) · [Releases](final_releases.csv) · [Single-matrix checks](deletion_summary.csv) · [Changes](decomposition.csv)

282 checkpoints across 8 training datasets. Each checkpoint has 155 native matrices. Matrix estimates use only successful fits. Each first available numbered checkpoint is omitted from the correlations and plots. The released weights are compared separately by release tag. There are 23 shared post-first numbered steps spanning 4k–72k. Shared saves are 4k, 6k, 8k, 10k, 12k, 14k, 16k, 18k, 20k, 22k, 24k, 26k, 30k, 34k, 38k, 50k, 54k, 58k, 62k, 64k, 66k, 68k, 72k. The late window (62k–72k) covers the final fifth of training, retaining at least three observations on either side. Lines join observations only. No missing step enters the analysis.

![Mean alpha comparison](method_comparison.jpg)

![Released weights](final_releases.jpg)

## Slope-MP

![Slope-MP alpha over time](Slope_MP_averages_by_step.jpg)

![Slope-MP alpha and perplexity](Slope_MP_alpha_vs_PPL.jpg)

## MLE

![MLE alpha over time](MLE_averages_by_step.jpg)

![MLE alpha and perplexity](MLE_alpha_vs_PPL.jpg)

## Sensitivity

![Changes in matched samples and ablations](sensitivity.jpg)

A positive Spearman ρ means smaller α tends to accompany lower test perplexity. The training statistic is the median within-run ρ. Final ρ compares released weights across datasets. These descriptive comparisons do not measure causal effects. Checkpoints from a single training run are dependent.

k is the recorded tail count and N is the larger matrix dimension. The confidence weight k/N measures support for a fitted tail. Only MLE reports the standard error σ. The shifted harmonic mean is one plus the reciprocal of the weighted mean of 1/(α−1). D is the fit distance. The 1−D factor is a heuristic. Effective rank uses entropy of normalized squared singular values. No method fits its weights to test perplexity.

[Included steps](included_steps.csv) · [Within runs](within.csv.gz) · [Across datasets](across.csv.gz) · [All estimates and weights](all_averages.csv.gz) · [Coverage and ablations](sensitivity.csv.gz) · [All single-matrix deletions](drop_one.csv.gz)

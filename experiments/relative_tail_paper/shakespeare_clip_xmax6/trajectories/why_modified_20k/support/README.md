# Separate the upper and lower cutoffs

The fit changes two boundaries. For each of 1,800 matrix spectra, this control reconstructs a Pareto fit under four combinations of the original or proposed lower cutoff and an intact or trimmed upper end. The cutoff rank and the amount removed come from the study's strict-six procedure. For each combination, we re-estimate the exponent and KS distance, count the eigenvalues inside the interval, and recompute the normalized model weights. These counterfactual fits reuse the clip-selected lower cutoff where indicated. Their agreement does not show that an independent procedure would have selected the same cutoff.

| Modified AdamW, 20k | All upper eigenvalues present | Selected upper eigenvalues removed |
|---|---:|---:|
| Original lower cutoff | 2.5201 | 2.5433 |
| Clip-selected lower cutoff | 1.9581 | 1.9769 |

At SGDM's 33k checkpoint, the corresponding rows are 1.9672 / 1.9444 and 1.6633 / 1.6730. At the matched SGDM 20k checkpoint, the original-lower/trimmed-upper control leaves just one observation for a matrix, so one seed lacks an identifiable exponent in that cell. The CSV records the valid seed count explicitly. The principal raw and strict estimates include all five seeds.

The study also reconstructs means as the maximum permitted removal count varies from two to six. The original selection tests cuts in increasing order, accepts the first qualifying slope drop and otherwise retains the raw fit. A smaller cap therefore restores the raw fit wherever the original procedure first accepted a larger removal. The final comparisons combine clipped exponents with uniform weights, the relative fitted fraction alone or the KS factor alone. These are checks on the source of the change, while the primary metric always includes both weight factors.

```sh
python range_controls.py --source ../.. --output /tmp/range_controls
```

The run recomputes the official raw and strict exponent, KS distance and tail count on every original spectrum and checks them against the archived outputs. [Per-seed means](seed_range_controls.csv) · [All reported means, standard errors and valid seed counts](range_controls.csv)

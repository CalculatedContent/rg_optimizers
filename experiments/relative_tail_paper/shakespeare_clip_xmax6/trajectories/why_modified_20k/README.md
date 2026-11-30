# Why Fix-Fingers gives a mean exponent near two for modified AdamW

At 20,000 updates, the modified AdamW Shakespeare model gives 2.520 ± 0.105 with the original layer fits and 1.977 ± 0.021 after Fix-Fingers. SGDM gives 1.967 ± 0.036 and 1.673 ± 0.012 at its 33,000-update minimum. We examined every matrix to find where that difference comes from. The margin around two follows from the fitted ranges, the weights those ranges receive and the particular mix of steep and shallow layers. [Illustrated analysis](why_modified_20k.pdf) · [Read the spectrum plot](figures/empirical_spectra.png)

## The contributions balance differently

We compute one confidence-weighted, relative-tail average per checkpoint. For layer i, the weight equals (kᵢ/Nᵢ)/(Dᵢ + 0.02). Each seed supplies 18 unique matrices. Normalizing these weights to sum to one gives pᵢ. The terms pᵢ(αᵢ − 2) show exactly how the layer raises or lowers the model average relative to two. Means and standard errors treat the five training seeds as the replicates.

| Optimizer and step | Fit | Contribution above 2 | Contribution below 2 | Model average |
|---|---|---:|---:|---:|
| Modified AdamW, 20k | Original | +0.829 | −0.309 | 2.520 |
| Modified AdamW, 20k | Fix-Fingers | +0.388 | −0.411 | 1.977 |
| SGDM, 33k | Original | +0.326 | −0.359 | 1.967 |
| SGDM, 33k | Fix-Fingers | +0.084 | −0.411 | 1.673 |
| SGDM, 20k | Fix-Fingers | +0.051 | −0.412 | 1.639 |
| AdamW, 20k | Fix-Fingers | +0.160 | −0.413 | 1.746 |

Only 2 of 90 modified AdamW layer fits fall between 1.9 and 2.1 after clipping. They carry 1.9% of the normalized weight, and the unweighted median layer exponent is 2.509. [Counts across three neighborhoods of two](support/layers_near_two.csv)

Modified AdamW retains 29.9% of its normalized weight above two after clipping. SGDM at its minimum retains 9.8%. The combined query/key/value matrices make the largest positive family contribution to the modified mean. Omitting those four matrices gives 1.799. Omitting the four MLP outputs gives 2.257. Both checks renormalize the remaining weights inside each seed. Modified AdamW's MLP expansions account for the largest family decrease when we apply the correction. [Layer contributions and all five seeds (PDF)](weights/layer_contributions.pdf) · [Attributions and omission checks](weights/README.md)

## The fitted range explains the correction

Restoring every removed upper eigenvalue while retaining the new lower cutoff gives 1.958 for modified AdamW. Deleting the same eigenvalues while retaining the original lower cutoff gives 2.543. On one representative MLP expansion, seed 1342, the fit moves from α = 5.56 on 11 eigenvalues to α = 1.32 on 126 of 128. Its KS distance rises from 0.090 to 0.136, yet its share of the model average grows from 2.2% to 10.9% because the fitted fraction grows so much. The first MLP expansion undergoes this broadening in all five modified seeds. At the optimum SGDM checkpoint, 4 of 5 seeds show a comparable change in the same matrix. [Actual spectra (PDF)](figures/empirical_spectra.pdf) · [Four cutoff controls and alternative caps](support/README.md)

The fitted fraction matters more for the reconstructed modified model average than the fit-distance weights alone. Using the clipped slopes, weighting by the fitted fraction alone gives 1.959, weighting by 1/(D+0.02) alone gives 2.730 and weighting the matrices equally gives 2.680. For the full rule, caps of three, four, five and six actual removals yield 2.030, 2.014, 1.999 and 1.977. The corresponding SGDM 33k values are 1.702, 1.688, 1.674 and 1.673. [Complete controls](support/range_controls.csv)

## Fit distances and extreme eigenvalues

Modified AdamW's raw KS distances are modestly higher overall than SGDM's. Among the 36 modified fits that changed, the median D was 0.095 and the median fitted count was 13. After clipping, the median D rose to 0.143 and the median count to 50. All 36 distances increased. In the 42 changed SGDM fits at 33k, the medians rose from 0.082 to 0.130 and fitted counts from 14 to 95. Fit distances measured on different ranges answer different questions. We performed an additional simulation that repeated cutoff selection on fitted Pareto tails. None of the 36 changed modified raw fits exceeded its simulated 95% KS level. All 26 raw fits that exceeded their reference level occurred among the 54 matrices left unchanged. These finite-sample reference calculations assume independent Pareto eigenvalues within a tail. [Raw and clipped KS distances (plot)](figures/ks_before_after.png) · [Simulation design, controls and results for all 360 matrix observations](ks/README.md)

The 20k checkpoint also resembles the later modified AdamW checkpoints in fit distance. At 20k the median across all 90 raw fits was 0.102, against 0.101, 0.100, 0.100 and 0.096 at the four subsequent 20k intervals. The number of refitted matrices ranged from 36 to 40 throughout. The 20k mean of 1.977 moves to 2.390 by 100k despite nearly the same distance profile and exactly the same count of changed fits at those two steps. [Distances and counts across every saved snapshot](support/checkpoint_fit_distances.csv)

Some modified AdamW matrices contain a large leading eigenvalue. The clipping boundary usually falls elsewhere. At the 36 accepted cuts, the gap at the selected rank reached a factor of two in zero cases. In 10 of 36 it was larger than SGDM's gap at the identical layer, training seed and rank at 20k. Tiny or large absolute eigenvalues can also result from rescaling the matrix; these gap ratios preserve the comparison under rescaling. The broader shapes recur across seeds. On the top half of each spectrum, a two-slope model learned from four modified AdamW seeds predicts the fifth better than a one-slope fit in all 90 layer–seed comparisons. This pattern also occurs later in modified AdamW and for most SGDM layers. [Rank-matched gaps](gaps/README.md) · [Independent-seed shape check](shape/README.md)

## Where the near-two region occurs

The 20k checkpoint has the lowest five-seed mean test perplexity in the original 20k–100k window. The 20k boundary excludes earlier states. Four original runs reached a better test perplexity at an earlier validation-selected checkpoint, and the fifth selected 20k itself. All five permitted a direct spectral measurement on the original saved validation-best weights. At 21k, the reconstructed mean is closer to two than at 20k even though the mean test perplexity is slightly worse. Across runs, the best individual test step in the 20k–100k window falls between 21k and 25.5k. [Performance windows and original results](ppl_audit/README.md) · [Adjacent checkpoints and validation-selected states](time/README.md) · [Each seed's minimum](personal_steps/README.md)

| Modified AdamW checkpoint | Reconstructed α | Test perplexity |
|---|---:|---:|
| 2k, original weights | 1.664 ± 0.008 | 6.753 ± 0.055 |
| Each seed's best validation checkpoint through 20k | 1.964 ± 0.017 | 5.092 ± 0.015 |
| 20k | 1.977 ± 0.021 | 5.111 ± 0.016 |
| 20.5k | 1.973 ± 0.023 | 5.136 ± 0.013 |
| 21k | 1.992 ± 0.029 | 5.116 ± 0.014 |
| Each seed’s test minimum in 20k–100k | 1.994 ± 0.025 | 5.105 ± 0.015 |
| 40k | 2.060 ± 0.024 | 5.331 ± 0.012 |
| 100k | 2.390 ± 0.023 | 6.520 ± 0.029 |

Replaying each seed at its own lowest test perplexity in the stated window gives a reconstructed mean of 1.994 ± 0.025. The individual means range from 1.950 to 2.089. Three seeds move closer to two than at 20k and two move farther away. This is a retrospective test-set comparison. Validation selection provides the independent stopping check above. [Common checkpoints and per-seed minima (plot)](figures/nearby_checkpoints.png)

Extended training changes both sides of the balance. Between 20k and 100k the modified model’s positive contribution grew from +0.388 to +0.605 and its negative contribution narrowed from −0.411 to −0.215. The final block’s attention output made the largest individual change in the weighted sum (+0.091). [Balance over training](support/checkpoint_contributions.csv) · [All layer contributions over time](support/checkpoint_layer_contributions.csv)

The checks support describing a near-two region in modified AdamW around its best observed performance. They establish which numerical choices give this reconstruction. Distances, spacings and held-out shape scores provide limited evidence for interpreting it as recovery of a unique asymptotic exponent. A same-rule, three-optimizer comparison belongs alongside any optimizer-specific reconstruction. [Earlier mechanism audit](../clipping_mechanism/README.md) · [Original optimizer trajectories](../README.md)

## Reproduce with archived spectra

Run from this directory in a checkout of the results branch. The first commands reproduce the cutoff controls and cross-seed shape test. Each subfolder provides its own input references and commands. The training replays use the frozen float32 CPU program and recorded minibatch, model and optimizer states.

```sh
python -m pip install -r ../requirements.txt
python support/range_controls.py --source .. --output /tmp/shakespeare_ranges
python shape/heldout_shape.py --source .. --output /tmp/shakespeare_shapes
python figures/plot_spectra.py --source .. --output /tmp/shakespeare_figure
```

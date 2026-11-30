# Shakespeare layer averages with WeightWatcher finger clipping

We refit all 18 matrix spectra at each optimizer’s lowest five-seed mean test perplexity on the 20,000–100,000 update grid. The grid contains 161 checkpoints per seed. SGDM reaches its minimum at 33,000 updates. Both AdamW minima occur at 20,000, the first checkpoint in this window. The checkpoints and their perplexities stay fixed throughout this analysis.

## Five-seed means

| Optimizer | Test perplexity | Original mean α | Clipped mean α, strict six | Pairs of seed and layer clipped | Fits with α > 6, original → clipped |
|---|---:|---:|---:|---:|---:|
| SGDM | 5.400 ± 0.030 | 1.967 ± 0.036 | 1.673 ± 0.012 | 42/90 | 4 → 0 |
| Native AdamW | 5.052 ± 0.011 | 2.557 ± 0.102 | 1.746 ± 0.025 | 52/90 | 10 → 1 |
| Modified AdamW | 5.111 ± 0.016 | 2.520 ± 0.105 | 1.977 ± 0.021 | 36/90 | 7 → 2 |

Uncertainty is one standard error over five seeds. We first average fitted matrix exponents within each seed using weights (k/N)/(D + 0.02), where D is the fitted KS distance. The strict-six column counts the eigenvalues in the retained fitted tail above its new lower cutoff. N counts the full original matrix spectrum. Each seed then receives equal weight. Lower perplexity means better prediction.

A second calculation applies exactly the same strict-six refit only when the original matrix exponent exceeds 6. With that trigger, mean α is 1.959 ± 0.033 for SGDM, 2.394 ± 0.069 for native AdamW and 2.445 ± 0.077 for modified AdamW. At the SGDM checkpoint all four original fits above 6 belong to the first block’s attention output. Applying the search to all layers changes 38 additional SGDM fits whose original α was at most 6.

## WeightWatcher settings

All runs use WeightWatcher 0.7.7 and the same built-in power-law estimator as the original Shakespeare experiment. We evaluate clipping on every matrix, including matrices with unadjusted α below 6. A fit is accepted when a candidate reduces the original exponent by more than one. The official procedure can also stop early. Six limits the number of largest eigenvalues eligible for removal. It places no bound on the exponent.

The public wrapper replaces a requested max_fingers value below half the spectrum size with its default of 10. All Shakespeare spectra have at least 64 eigenvalues. The low-level routine tests removal counts from 2 up to, but excluding, its stop value, and reports the accepted slice length minus one. We therefore record three modes.

- **off** runs the original public fitter with finger clipping disabled.
- **public_max6** runs the public fitter with fix_fingers="clip_xmax" and max_fingers=6. This reproduces the spectrum-fitting path of the literal analyze call, which can remove up to nine actual eigenvalues on these inputs.
- **strict_six** uses the same official clipping function with an exclusive stop of 7. Its candidate slices remove two through six actual eigenvalues. An unaccepted correction leaves the original fit in place.

For both clipping modes the outputs include two counts. k_retained counts the fitted tail after any removals. The official num_pl_spikes count, labeled k_public, includes every original eigenvalue at or above the new lower cutoff, even one removed at the upper end. The per-seed and group summaries show the corresponding weighted averages under both conventions.

The [public wrapper](https://github.com/CalculatedContent/WeightWatcher/blob/bed69101e0b9c50a49970b4a4f9ab9bae3796efd/weightwatcher/weightwatcher.py#L4275-L4286) and [clipping routine](https://github.com/CalculatedContent/WeightWatcher/blob/bed69101e0b9c50a49970b4a4f9ab9bae3796efd/weightwatcher/RMT_Util.py#L954-L1052) document the version-specific behavior.

## Reproduce on a CPU

With Python 3.12 run the following from this directory. The script reads all 270 complete spectra, checks the unclipped fit against the archived α, D, N and tail count for each matrix, and writes the individual fits, seed averages, layer summaries and group statistics.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python plot.py
```

The results folder contains six CSV tables and a [before-and-after plot](results/clip_xmax_six.png). The plot uses the strict-six cap and retained tail counts. The raw inputs include 15 NPZ files keyed by the original matrix names, the reference table and source records. Each NPZ holds every eigenvalue for each of the 18 distinct matrices. The token embedding and output head share weights and enter once. Packed query/key/value matrices enter as single matrices.

[Original AdamW and modified AdamW checkpoint provenance](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k) · [SGDM training archive](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k).

All ten AdamW runs use saved 20,000-update model weights. For SGDM we resumed five original 30,000-update states and replayed 3,000 updates. Two reproduced the archived layer fits to export precision. The other three differed slightly across CPU kernels. All 90 SGDM tail counts matched, and the maximum absolute error in an original SGDM layer exponent was 0.0000025. The [replay audit](inputs/sgdm_replay_audit.csv) records the per-seed differences.

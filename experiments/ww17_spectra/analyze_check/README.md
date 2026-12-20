# WeightWatcher verification on 78 K and Q matrices

The [two public API passes](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50670047880) produced byte-identical result tables for both estimators on all 12 checkpoints. The [original benchmark](https://github.com/CalculatedContent/rg_optimizers/tree/30b9bac531aa794e0df87fbb3b8b79438bee72ef/experiments/ww17_spectra) used a Gram eigendecomposition and invoked the fitting routines directly. Its estimates differ from the public API at full precision. Use the `analyze_alpha` column in [comparison.csv](out/comparison.csv) for the public API result.

| Power law exponent | Both fits valid | Identical float64 | Same at three decimals | Same tail count k | Median absolute difference | Largest absolute difference |
|---|---:|---:|---:|---:|---:|---:|
| WWFit MLE | 78 | 3 | 77 | 77 | 7.77 × 10⁻¹⁵ | 0.21510124 |
| Slope MP | 76 | 0 | 75 | 75 | 2.73 × 10⁻⁸ | 0.00029121 |

All 67 comparable language-model estimates agree to three decimal places. All 67 tail counts agree. This is a check on selected projections. It does not establish equality for every matrix in the survey or accuracy against a true exponent.

## What changed

* DINOv2-Large, block 0 key. WWFit moved from α = 1.1929278890478605 with 823 tail values to α = 1.408029129073121 with 91. The old cutoff of 1.60149 × 10⁻⁷ falls below the public WWFit floor. The public cutoff is 0.02277459232931975. For Slope MP, k changed from 549 to 548 and h from 532 to 531.
* DINOv2-Large, block 0 query. The archived Slope MP solver failed to converge. Both API passes converged at α = 1.1780070771779818. This raises the number of eligible pairs from 75 to 76.
* I-JEPA, block 16 key. The largest Slope MP difference was 1.194461471962227 versus 1.1947526784257614. The posterior count stayed at 836. The count above the bulk-free threshold changed from 105 to 104.
* Qwen4-35B-A3B, block 3 key. Both Slope MP paths failed to converge. The block 7 key converged with only five values above the bulk-free threshold, so it contributes to the α comparison but fails the benchmark's ten-value screen.

## Sample and measurement

[run_check.py](run_check.py) checks each original safetensors file against the revision and SHA-256 in its archive manifest. It opens the unmodified file through [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474). A sharded checkpoint contributes the file containing the specified weights. A single-file checkpoint contributes its entire file. The 51 keys and 27 queries selected by [sample.json](sample.json) have separate weight tensors. The selection excludes slices of packed projections. Layer IDs are local to the file, so the script resolves the full module name using `describe()` and checks the ID, name and dimensions on every pass.

```python
watcher = ww.WeightWatcher(model=str(model))
desc = watcher.describe()
# ids are the selected integer layer IDs from desc
mle = watcher.analyze(layers=ids.copy(), pl_package="ww", plot=False)
slope = watcher.analyze(layers=ids.copy(), pl_package="sharp_mp", plot=False)
```

Each job repeated both calls on the same watcher in the same CPU process. The scripts never supplied the archive spectra to these calls. The raw tables, module selection, environment and independently retrieved `get_ESD(layer=i)` outputs appear in each subdirectory of [out](out/).

| Checkpoint | Sample | WWFit max Δα | Slope MP max Δα |
|---|---|---:|---:|
| OpenRaiser 1B Muon | Block 23 K, Q | 2.80e-14 | 2.02e-8 |
| OpenRaiser 1B AdamW | Block 23 K, Q | 9.33e-15 | 2.99e-6 |
| DINOv2-Large | 10 K, Q | 0.2151 | 5.21e-5 |
| V-JEPA 2 ViT-L | 14 K, Q | 3.02e-14 | 1.42e-5 |
| I-JEPA ViT-H | 6 K, Q | 2.25e-13 | 2.91e-4 |
| V-JEPA 2 ViT-g | 14 K, Q | 7.59e-14 | 2.48e-7 |
| Qwen2.5-72B | 2 K | 2.45e-13 | 9.15e-8 |
| Qwen3-32B | 4 K | 1.12e-13 | 3.02e-8 |
| Qwen3-8B | 4 K, Q | 5.64e-14 | 6.16e-8 |
| Qwen3.5-9B | 8 K | 4.80e-14 | 8.45e-8 |
| Qwen4-35B-A3B | 10 K | 1.14e-13 | 1.69e-7 |
| Kimi-Linear-48B-A3B-Base | Block 4 K, Q | 2.22e-14 | 1.03e-7 |

The sample column counts matrices. Δα denotes the absolute difference between valid estimates. V-JEPA includes the encoder and available predictor projections in the selected blocks.

## How to read the records

[compare.py](compare.py) parses decimal representations as binary64, compares the hexadecimal representations before rounding and separately checks formatting at three decimal places. Blank α values mark unsuccessful fits. The raw tables retain the failure sentinel and candidate diagnostics. The archive and API status fields use their original labels.

For WWFit, xmin is the Pareto cutoff and k counts retained eigenvalues. For Slope MP, xmin is the fitted onset t, and k is the posterior count reported by the public API. The script computes u = max(t, μ(1+√q)²) and counts h above or at u using the public spectrum. The same paired screen requires two successful fits, k ≥ 1 and h ≥ 10. Exactly 74 of 76 comparable Slope MP fits agree on h.

## Fixed-spectrum controls

The [separate control job](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50670633877) used WeightWatcher's `fit_powerlaw` method on the saved arrays to isolate the cause of the discrepancies. These controls are separate from the primary estimates, which all came from `analyze(layers=...)`. [controls.csv](out/controls.csv) contains 468 fits. Each matrix contributes the two WWFit floors and one Slope MP fit on each of two spectra.

The original survey computed eigenvalues of the smaller Gram matrix in float64. The public CPU path squared singular values. Across 78 matrices the largest discrepancy between sorted eigenvalues divided by the largest eigenvalue of the corresponding matrix was 9.97 × 10⁻¹⁵. No array was identical at every entry.

WWFit in the survey retained eigenvalues above 10⁻¹² times the largest eigenvalue. The public default retained values above 10⁻⁵. This changed the number of inputs on 50 matrices. Changing the floor on either fixed spectrum changed the selected tail count on only one matrix, DINOv2 block 0 K.

| DINOv2 block 0 K | Relative floor α | k | Public floor α | k |
|---|---:|---:|---:|---:|
| Gram spectrum | 1.1929278890478605 | 823 | 1.4080291290731197 | 91 |
| SVD spectrum | 1.1929278890272188 | 823 | 1.408029129073121 | 91 |

The controls reproduced the archived WWFit estimates and the public WWFit estimates exactly when supplied with their respective spectra and floors. Excluding DINOv2 block 0 K, the largest WWFit difference between the two original paths was approximately 2.45 × 10⁻¹³.

Slope MP uses the same relative floor on both paths. On the separate runner, the DINOv2 block 0 query again failed on the Gram spectrum and converged on the SVD spectrum. For Slope MP the control reproduced all success flags and all successful posterior counts. The control α agreed exactly with 72 of 76 archived values and 75 of 77 public values. The remaining differences were at most 1.94 × 10⁻⁶ and 7.19 × 10⁻⁹ respectively. This limits any claim of exact reproducibility across runners. The two main public passes were identical within each job.

## Reproduce

Run `python compare.py` and `python verify.py` in this directory with NumPy installed to recompute the comparison from the stored outputs. The verification prints any cross-runner discrepancies in the controls. The [checkpoint workflow](../../../.github/workflows/ww-analyze-check.yml) gives the environment and the public API commands. The [control workflow](../../../.github/workflows/ww-analyze-controls.yml) specifies the separate fixed-input refits. These scripts and outputs are confined to the audit branch. The original survey results remain unchanged.

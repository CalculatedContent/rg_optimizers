# Amazon Ergo attention weights and correlation traps

## What the trap result covers

**WeightWatcher detected 26–40 traps per shuffle in block 1, expert 96’s down projection.** The zero counts in the K/Q scan apply only to the separate key and query matrices. [Additional checks on ERGO expert 96, neighboring experts, value projections and routers](expert_audit/README.md) cover different weights. No complete model-wide count is available.

**WeightWatcher detected zero correlation traps across all 64 key and 64 query matrices.** All 392 shuffled spectra yielded a valid randomized bulk fit. The maximum shuffled eigenvalue came closest to its corrected threshold in Q block 43, where it reached 96.95% of the threshold.

[Three figures (PDF)](results/Ergo_Traps.pdf) · [One row per matrix](results/diagnostics.csv) · [All shuffles](results/shuffles.csv) · [Local and global summaries](results/summary.csv) · [Earlier power-law analysis](../ww_ergo/README.md)

![Randomized eigenvalue maxima against the finite-size threshold](results/Ergo_Traps.png)

## Do the low exponents occur in the same layers as traps?

Slope MP gave a power law exponent below two for 17 of the 64 queries, in zero-based blocks 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 18, 55. None of these queries triggered the trap test. All 61 fitted keys had exponents above two. The remaining three keys have valid randomized diagnostics. With every trap count equal to zero, a correlation coefficient between trap count and exponent is undefined.

The 17 lower-exponent queries had a median random distance of 0.2783, compared with 0.2391 for the other 47. Across fitted layers the Spearman correlation between distance and exponent was -0.809 for keys and -0.718 for queries. These associations could reflect depth. Sixteen of the 17 low-exponent queries occur in blocks 0–18.

This check covers the stored K and Q projections of one [Amazon-FMR/Ergo-bf16 checkpoint](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827). It excludes value and output projections, experts, embeddings and other weights. It cannot establish how the model generalizes or how its behavior changed during training.

## Random distance and ERG agreement

The main analysis gives every matrix one observation. The shuffle count includes repeats. Gap columns give medians of absolute rank differences in fitted layers. The final column first divides each new absolute gap by its own retained tail count.

| Role | Matrices | Shuffles | Traps | Median random distance | ERG pairs | Old gap | New gap | New gap / count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K | 64 | 320 | 0 | 0.1986 | 61 | 570 | 27 | 14.3% |
| Q | 64 | 72 | 0 | 0.2431 | 64 | 1,946 | 148.5 | 6.1% |

The new trace-log crossing lies closer to the fitted tail count in all 125 comparisons. The absolute gap is at most 10% of that count in 9 of 61 keys and 64 of 64 queries. The fitted exponent and onset enter the new crossing itself. Agreement checks internal consistency and cannot independently validate the tail law. Slope MP did not converge for keys 35, 43 and 47, so those three rows have no fitted exponent or ERG comparison.

[Distance and exponent by block](results/Ergo_Random_Distance.png) · [Rank comparisons by block](results/Ergo_ERG.png)

## Measurements

* **Correlation traps.** Each WeightWatcher call permutes all entries within one matrix and fits a Marchenko–Pastur bulk to the shuffled spectrum. WeightWatcher counts eigenvalues strictly above the fitted upper edge plus its finite-size correction. The two native fields `num_traps` and `rand_num_spikes` agree throughout. A failed randomized bulk fit would be missing. All 392 passed.
* **Threshold check.** In the units of the reported shuffled eigenvalues, the threshold is `b + (M/N)^(1/4) (b/M)^(1/3) / s^(4/3)`, with `b = rand_bulk_max`, `s = rand_W_scale` and `M ≤ N`. The uncorrected edge alone was exceeded in 12 of 320 key shuffles and 0 of 72 query shuffles. The largest uncorrected excess was 0.333%. None of these small excursions cleared the corrected threshold.
* **Random distance.** WeightWatcher takes the Jensen–Shannon distance between ordered eigenvalue mass vectors for the original and shuffled matrices. It uses natural logarithms. The distance can be positive even if the shuffled spectrum has no outliers. The `ww_softrank` and `ww_maxdist` fields compare the largest eigenvalues by ratio and difference, respectively.
* **ERG gap.** The signed gap equals crossing rank minus `slope_k`, the posterior tail count including any restored leading modes. This differs conceptually from `slope_h`, the count above or at the bulk-free threshold. The old scale uses the arithmetic mean of all eigenvalues. The fitted geometric scale uses `g = t exp(1/(α − 1))` with the Slope MP onset `t`. Starting at the largest eigenvalue, the new rank is the first negative cumulative log ratio after a nonnegative prefix, excluding values at or below 1e−12 times the maximum. We independently checked both ranks against the spectra in the [original run](../ww_ergo/raw).

## Design and verification

The [primary run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50712805863) used the public WeightWatcher 0.9.3 API. The [repeat run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50712913999) added four distinct seeds for every key and one extra seed for queries 9, 15, 25, 31, 41, 47, 57 and 63, split evenly between local and global attention. These are repeated shuffles of the same weights. Each projection enters the main summary once.

```python
watcher.analyze(layers=[ids[role]], pl_package="sharp_mp", traps=True, ERG=True, plot=False)
```

The code reads the fused BF16 attention tensor for each block, splits its rows into Q, K and V, and checks the checkpoint revision, byte ranges and SHA-256 hashes against the earlier run. It obtains layer IDs from `describe()`. Each key is 1,024 × 8,192 and each query is 8,192 × 8,192. The seed for NumPy and PyTorch is `20261220 + 1000 * rep + 2 * block + int(role == "Q")`, starting with rep zero.

The fresh Slope MP fits reproduce the earlier convergence pattern. The largest absolute change in a primary fitted exponent is 0.0109005. No fitted exponent changed sides of two. The CSV retains both sets of estimates. The `ww_alpha` and `ww_k` columns come from the prior WWFit run on the same weights. All new trap counts, distances and ERG fields come from the current WeightWatcher calls.

Source for [entry shuffling and distance](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/weightwatcher.py#L3043-L3088), [randomized MP fit](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/weightwatcher.py#L6076-L6129), [Jensen–Shannon distance](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/RMT_Util.py#L1202-L1221) and [both ERG scales](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/WW_sharp_mp.py#L269-L342).

## Reproduce from the saved measurements

From this directory, use Python 3.12 with NumPy, pandas, SciPy and Matplotlib. Keep the sibling `ww_ergo` directory with its original fits and spectra. The archive contains the native outputs, software versions, seeds and provenance. No model weights are needed to rebuild the tables and figures.

```sh
python archive.py --extract
python summary.py
python verify.py
python plot.py
```

# WeightWatcher on Fermion Research’s symmetry teleportation checkpoints

The [Fermion release](https://github.com/fermionresearch/eigen-swa/releases/tag/v0.1-teleport-checkpoints) covers one seed. It supplies matched FP32 checkpoints immediately before and after MLP rescaling at four training steps. The fifth pair compares raw weights with the Eigen-SWA evaluation weights at the same training step. The two experiments answer different questions.

[Seven-page figure set](results/Teleport_WeightWatcher.pdf) · [All 740 matrix records](results/fits.csv) · [370 pairwise changes](results/changes.csv) · [Summary by projection](results/summary.csv)

## What changed under teleportation

The transformation multiplies each incoming MLP row and bias by c and the corresponding outgoing column by c⁻². The squared ReLU cancels these factors in exact arithmetic. The weights can have different spectra even when the function is unchanged.

![MLP output changes by step and layer](results/Teleport_Alpha.png)

- The 200 unchanged controls include all 96 square K/Q pairs, all 96 attention value and output pairs, and eight embedding and head pairs. They agree byte for byte. In the final matched analysis their fit eligibility and every available α agree exactly.
- The 36 MLP output pairs at steps 500, 1,000 and 1,800 pass the paired screen with no α limits. Median absolute change is 0.00148 for WWFit and 0.00129 for Slope MP. The corresponding maxima are 0.02693 and 0.05839. At step 1,800 in block 6, the Slope MP posterior count changes from 186 to 156. Neither estimator is invariant to this rescaling.
- At step 50, block 0, the output WWFit exponent changes from 5.269 to 7.560 as the tail shrinks from 161 to 57 eigenvalues. Both Slope MP estimates hit 6.5. At step 500, block 4, the input WWFit exponent jumps from 10.462 to 12.917 as the tail shrinks from 23 to 10. Slope MP fails before the jump and reaches 6.5 afterward. Of 36 eligible MLP input pairs, 30 hit a limit at least once. Small measured changes in those cases are inconclusive.
- For 66 of 72 late MLP output matrices at steps 500 to 1,800, the fitted onset is below the estimated bulk edge. These are repeated observations from one training trajectory.

## Square keys and queries

![Key and query estimates over training](results/Teleport_KQ.png)

Of 240 K and Q matrix records, 234 pass the paired screen. None of those 234 has a fitted onset below the estimated upper MP edge. The two step-50 Q records with fitted overlap are the same unchanged matrix and have fewer than ten values above the bulk-free threshold.

At step 2,265, the 12 Eigen-SWA keys average 5.364 for WWFit versus 2.806 for Slope MP. The 12 queries average 4.890 versus 3.052. The respective median WWFit tail counts are 36 and 32.5. Slope MP retains 186 and 180 above its threshold. WWFit sets the larger cutoff for all 24, and it has lower log-survival RMSE on the 23 common tails with at least ten eigenvalues. The score reuses observations from fitting and the range WWFit selected. The check measures agreement over that range. Closeness to 2 cannot establish the true exponent.

The raw and Eigen-SWA comparison also changes attention weights. In block 7, the value matrix goes from 19.367 to 6.475 with WWFit, with tail counts 9 and 53. Slope MP reports 5.436 and 5.448.

## How the run was checked

- [Ten parallel jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50688058376) fetched every FP32 state dictionary from the release and verified the current asset hashes in [assets.json](assets.json). The runner uses CPU, weights-only loading and four local workers per checkpoint. The saved package versions are in the archive. The 72 trunk matrices per checkpoint comprise 12 blocks of Q, K, V, attention output, MLP input and MLP output. We included the embedding and language-model head as separate weights. Both have shape 50,304 × 768. We set max_N to 60,000 to include them.
- [Four reconstruction jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50688381745) checked the after states independently. Their container file hashes differ from the older verification report. We applied both published FP32 scale sets to the before states and compared every reconstructed tensor hash with the corresponding downloaded after state. All 4 × 185 hashes match, including the non-matrix tensors. We did not rerun training, logits or validation loss.
- The initial step-1,800 analysis on separate runners had up to 0.00502 difference in Slope MP α on identical controls and one inconsistent convergence outcome. [Two additional jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50688495004) ran both sides of each late pair on a shared runner per step. We use those paired runs for steps 1,800 and 2,265. The other three steps already had exact control agreement. The archive includes initial.csv to inspect the differences.
- [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474) read the unmodified FP32 matrices through temporary safetensors groups. We obtained local IDs from describe and called the public API twice per group.

```python
watcher = ww.WeightWatcher(model=tmp)
ids = list(map(int, watcher.describe(max_N=60000).layer_id))
baseline = watcher.analyze(layers=ids, pl_package="ww", max_N=60000, plot=False)
slope = watcher.analyze(layers=ids, pl_package="sharp_mp", max_N=60000, plot=False)
```

All 740 WWFit fits succeeded. Of 670 converged Slope MP fits, two had fewer than 10 eigenvalues at or above the bulk-free threshold. We retain these in the layer data. Means and sample SDs on page 2 use the 668 eligible matched observations grouped by role and checkpoint. Eligibility requires both fits, a positive posterior tail count and at least ten eigenvalues above or at the larger of the fitted onset and μ(1+√q)². Page 1 medians require eligibility on both sides of the teleport. Changes are right minus left. Block −1 designates the head or embedding.

WeightWatcher supplies the trunk spectra through get_ESD. That method applies an internal 50,000 limit, so only the two vocabulary diagnostic spectra use a separate float64 SVD. All α fits use analyze. The fixed_top20 column in the repository CSV is an auxiliary Pareto fit using the top 20 eigenvalues and their minimum as the threshold. For common-range scores we condition both fitted exponents on the larger cutoff and use at least ten observations without refitting. The manual diagnostics are separate from the native fits.

## Reproducibility

The archive contains spectra, the original API outputs, the publisher’s reference preview and reconstruction hashes. No model weights are redistributed. From this directory with Python 3.12, NumPy, pandas and Matplotlib, run the following to restore and verify the results.

```sh
python archive.py --extract
python report.py
python verify.py
python figures.py
```

The checks compare all successful exported α values to the native API outputs using binary64 equality. Against the publisher’s WeightWatcher 0.7.7 preview, all 720 trunk tail counts match, and the largest absolute WWFit α difference is 1.87 × 10⁻¹² or less. The public preview is used only for verification.

For new computations, [the first workflow](../../.github/workflows/ww-teleport-dec20.yml) writes the starting results under raw after merging the ten job artifacts. Run report.py and copy results/fits.csv to initial.csv. Collect [verification](../../.github/workflows/ww-teleport-verify.yml) artifacts into check and [late paired](../../.github/workflows/ww-teleport-matched.yml) artifacts into matched. Run combine.py, report.py and verify.py before repacking with archive.py --pack.

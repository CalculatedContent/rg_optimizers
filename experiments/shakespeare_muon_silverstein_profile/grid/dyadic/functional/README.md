# Shakespeare truncation at the estimated cutoff

Does the rank implied by a fitted tail preserve language-model behavior? We replace one matrix by its leading singular components, leave all other parameters fixed, and re-evaluate the same character sequences. A large retained rank makes reconstruction easier. Report the retained fraction alongside perplexity.

The [paired refinement analysis](REFINED.md) covers all 240 Shakespeare K/Q spectra, including 1,025 distinct edits at the proposed ranks and a test of vector localization on held-out seeds.

## Muon control, step 547,250, block 1 key

![Measured test perplexity change on the Muon K1 rank sweep](K1.png)

The unmodified model has validation perplexity 23.22871 and test perplexity 34.14145. Its validation and test losses reproduce the archived measurements within 10⁻⁷ nats per character. The [rank sweep](K1.csv) evaluates all 55,769 validation targets and all 55,769 test targets, with a separate 8,192-target training sample.

| Selection rule | Rank kept / 128 | Energy retained | Validation PPL | Test PPL | Test change |
|---|---:|---:|---:|---:|---:|
| Native Slope-MP and dense four-window Joint AD | 1 | 3.17% | 35.6091 | 50.1975 | +47.03% |
| Single Slope-MP start, refined Silverstein | 3 | 8.81% | 35.5087 | 49.2565 | +44.27% |
| Reduced-grid six-window Joint AD | 8 | 21.13% | 34.5430 | 48.4199 | +41.82% |
| Native MLE and all tested MLE rescorings | 11 | 27.92% | 32.7085 | 46.1373 | +35.14% |
| Fixed half-rank | 64 | 90.15% | 23.7914 | 34.4295 | +0.84% |
| Reduced-grid full KS | 80 | 96.14% | 23.4445 | 34.0317 | −0.32% |
| Dense full AD, six-window Joint AD and log-band scores | 122 | 99.997% | 23.2292 | 34.1424 | +0.003% |
| Unmodified | 128 | 100% | 23.2287 | 34.1414 | 0% |

All fits proposing the same rank produce the same edited matrix. The original WW 0.9.3 default Silverstein fit refused this spectrum at an α bound. The rank-3 result uses the single Slope-MP initialization with local search disabled. The grid results use the best Pareto candidate even when a non-Pareto alternative scores better, to expose how that candidate would perform.

The six-window objective selects rank 8 on the smaller lattice and 122 on the dense grid. The two rankings imply very different interventions. The rank-122 solution preserves virtually all spectral energy. Half rank already limits the change to 2.42% on validation and 0.84% on test. The lowest observed rank within 5% on both splits is 64. We did not enumerate the integers between 32 and 64. Neither a stable reconstruction at large rank nor the small improvement at rank 80 identifies the true power-law onset. The latter coincides with a 0.93% loss of validation performance. No test score entered rank selection.

## Coverage and protocol

[Checkpoint verification](verified.csv) covers 764 of 790 Shakespeare spectra at 44 of 45 states. Every recovered archive matched its SHA-256 in [sources.csv](sources.csv) and every rederived squared singular spectrum agreed with the frozen eigenvalues to relative L2 error at most 3.14 × 10⁻¹⁵. The remaining 26 spectra come from SGDM seed 1344, step 19,000. Its original [checkpoint archive](https://github.com/CalculatedContent/rg_optimizers/blob/c98a8d5b6d5828da2b6c2fd2d98291dcc2997eb8/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/runs/seed_1344/checkpoints.zip) exceeded the local connector's transfer limit. The workflow downloads it directly and verifies the Git blob hash before reading the stored validation-best weights. An unavailable source or a mismatch fails its shard.

The [rank plan](ranks.csv.gz) covers all 790 labels. They include 282 AdamW, 258 SGDM and 250 Muon observations, across five AdamW seeds, five SGDM seeds and five Muon schedules sharing one seed. Best and final states appear alongside the archived shorter runs and early snapshots. Per-layer ranks come from MLE and Slope-MP selections, Silverstein population-count proxies, and two fixed budgets. A rank of zero zeroes the selected weight. We preserve refusal statuses in the source studies and omit unsuccessful fits from the intervention plan. Only the recovered observations from each refinement study contribute ranks. Check the number of matrices in any comparison.

1. The script validates the 1,115,394-character Tiny Shakespeare corpus against SHA-256. It partitions text contiguously into 90% training, 5% validation and 5% test. The model uses a 65-character vocabulary, four 4-head transformer blocks, embedding width 128 and 64-character contexts. Evaluation follows the [archived NumPy replay](https://github.com/CalculatedContent/rg_optimizers/blob/b3e4647d436833f7d47823ec9a26c8dc4db416d9/experiments/power_law_fit/verify_sgdm_numpy.py).
2. Unmodified baselines cover the complete validation and test splits. The workflow also requests full training scores. Interventions evaluate 32 aligned non-overlapping blocks per split (2,048 targets per split), fixed across all methods. This screen measures paired changes against the exact same blocks. The screen and the full K1 benchmark have different sample sizes.
3. The thin SVD uses float64. At rank k we reconstruct U[:, :k] diag(s[:k]) Vᵀ[:k, :], then restore the checkpoint's inference dtype. Each edit starts from pristine weights. A Q, K or V edit replaces only that slice of the packed projection. Editing the tied token embedding also updates the output head. We verify that the squared relative Frobenius error equals the omitted fraction of squared singular values.
4. For each left and right singular vector v, pᵢ = |vᵢ|² / Σ|vⱼ|². We report mean normalized Shannon entropy, IPR = Σpᵢ², PR = 1/IPR, PR divided by vector length, and maximum component mass for retained and omitted modes separately. U and V also supply the nonzero Gram eigenvectors. The rank test concerns prediction under truncation. These vector statistics describe localization and do not establish power-law membership.
5. [aggregate.py](aggregate.py) rejects duplicate or missing label/rank and method pairs. It reports signed change in loss, absolute distortion, fraction of PPL changes within 5%, and rank fraction. Pair methods against native MLE on the same labels. Each row represents one intervention, so rows from one state share data. Schedule summaries keep these groups visible. No seed-independent confidence interval follows from treating layers as replicates.

## Reproduction

Use the [workflow](../../../../../.github/workflows/shakespeare-joint-svd.yml) as `.github/workflows/shakespeare-joint-svd.yml`. Read-only Actions access is required to download prior archives. Their expiration dates are in the source manifest. Reuse verified local copies as `functional/cache/<artifact_id>.zip`. All commands below run from the parent `grid/` checkout with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and matplotlib for the figure. Prepare the two parent JSON files first.

```bash
export OPENBLAS_NUM_THREADS=1
python dyadic/collect_atlas.py /path/to/atlas/experiments/kq_atlas/results
python dyadic/restore.py
python dyadic/functional/plan.py > verified.csv
python dyadic/functional/muon.py
python dyadic/functional/plot.py
for shard in {0..14}
do
  python dyadic/functional/sweep.py "$shard" --blocks 32 --full-train
done
python dyadic/functional/aggregate.py
```

Use `--full-perturb` for full validation and test inference at each rank. Combining it with `--full-train` also runs full training inference at each rank. The study ships a fixed rank plan. To regenerate it from the current sibling outputs, run `python dyadic/functional/proposals.py`. This may expand the plan if more refinements have finished. An external table can instead be supplied via `--input /path/to/ranks.csv` to both the sweep and aggregator, with columns `label,method,rank` and optional `status`. The aggregator expects a full panel with a native MLE baseline.

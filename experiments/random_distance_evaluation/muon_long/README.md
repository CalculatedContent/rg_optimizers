# Can a fixed lookup track Muon layers from the perplexity minimum to the end of training?

This experiment compares an exponent inferred from one entry shuffle with direct spectral fits. It uses a frozen synthetic lookup across every layer and schedule. We do not calibrate on Muon, optimizer, layer type or training time. The primary comparison uses Slope MP. We also report WWFit MLE, the full Anderson–Darling (AD) Silverstein grid and its refined estimate.

## Sample and selection

The [five long runs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48003391297) provide the primary test. We use every positive saved step and recover the exact best and final weights from the second segment restart. The best step minimizes recorded **validation** perplexity. Test perplexity plays no part in selection. The end is the last optimization step reached under the time budget. Only hold010 logged validation perplexity at that step. The other four retain a missing value and a separately labeled last evaluation.

| Long run | Best step | Best validation PPL | Actual final step |
|---|---:|---:|---:|
| control | 13,000 | 4.2417 | 547,250 |
| hold005 | 20,000 | 4.2984 | 422,250 |
| hold010 | 18,500 | 4.3067 | 518,000 |
| hold020 | 48,000 | 4.3466 | 603,750 |
| momentum99 | 44,000 | 4.3009 | 670,750 |

We define near minimum as measured validation perplexity within 5% of the arm's minimum. Late covers the last 10% of its elapsed training steps. These choices specify descriptive windows. They include the corresponding exact endpoints, and the groups can overlap. The five long runs contribute 52 near-minimum and 32 late checkpoints among 293 total. The exact minimum and final comparisons pair 120 matrices by run, block and role.

A separate panel uses ten completed trials from the [shorter Muon sweep](https://github.com/CalculatedContent/rg_optimizers/actions/runs/47955908663). The parent sweep was cancelled. We require a completed trial and all 41 checkpoint steps. We select the 12 positive, nonfinal checkpoints closest in training step to the minimum, breaking ties toward earlier steps. We then add step 20,000. These grid trials test sensitivity to learning rate and momentum. We keep them separate because their training horizon is much shorter.

| Panel | Checkpoints | Q, K, V, O | MLP up and down | Main total | Separate packed QKV |
|---|---:|---:|---:|---:|---:|
| Long | 293 | 4,688 | 2,344 | 7,032 | 1,172 |
| Short grid | 130 | 2,080 | 1,040 | 3,120 | 520 |
| Combined inventory | 423 | 6,768 | 3,384 | 10,152 | 1,692 |

Each of four blocks supplies four 128 × 128 attention projections and two rectangular MLP projections of shape 512 × 128 or 128 × 512. The packed 384 × 128 projection reuses Q, K and V. We exclude embeddings, normalization and tied output weights. We checked the 10,152 split projections for byte-identical weights. All are distinct. Control steps 5,000, 20,000, 100,000 and 540,000 overlap the earlier study, including its split QKV supplement. Removing these four leaves 10,056 new projections. Shared seed 1340, architecture, text, blocks and consecutive checkpoints limit independence. This study tests agreement on one model family. Trained layers have no known true exponent.

## Measurement

- The table comes from [the frozen synthetic mixture curves](https://github.com/CalculatedContent/rg_optimizers/tree/7c05abb68b1bcd4e11802044ae3e2086d273328e/experiments/random_distance_evaluation/lookup). For each matrix we compute squared singular values in float64. We use WeightWatcher's Jensen–Shannon distance between the normalized, rank-ordered spectra before and after shuffling all entries. The first shuffle gives the primary estimate. We apply the same inverse to the mean distance across twelve shuffles as a sensitivity check. Seeds derive deterministically from the weight hash. Distances outside the curve and multiple roots produce abstentions. The packed view uses the nearest reference shape. The lookup estimates only α.
- We pin [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/commit/8a82ea0e8c9e46c3f347499b74e16080ef19e474). Slope MP must converge with an interior exponent and at least two posterior tail modes. WWFit uses its standard MLE and cutoff search. Silverstein runs init="full_ad" on CPU. We retain the raw minimizing Pareto exponent, null comparison and CDF refinement separately. The full AD grid covers 13,300 candidates, including nulls. A grid estimate may survive a failed refinement. We report that failure explicitly. Raw grid results include cases where a null fits better.
- The primary error measures are absolute α difference, signed bias (lookup minus reference) and agreement within 0.3, 0.5 and 1.0. We report each method's coverage and the fraction of all attempts with a verifiable match. We also compare always predicting α = 2 on exactly the same pairs. The α ranges use either the reference or the prediction as the grouping variable. Counts weight matrices equally and can give longer schedules more influence. Per-arm results expose that imbalance.

## Reproduction and outputs

The [GitHub Actions workflow](../../../.github/workflows/muon-random-distance.yml) runs a smoke test, 15 jobs with at most four in parallel, then a report. It downloads only hash-pinned source archives. Keep local copies named by artifact ID before their listed expirations to replay offline. The worker accepts a cache directory, checks each SHA-256 and loads tensors on CPU with weights_only enabled. The checkpoint catalog records a digest of the concatenated lowercase SHA-256 strings of contiguous little-endian float32 matrix bytes in block order, then Q, K, V, O, up and down. The checkpoint reader verifies these digests before fitting.

From the repository root, use Python 3.12 with the workflow dependencies and pinned WeightWatcher. Supply a token with Actions read access in GITHUB_TOKEN for uncached archives.

```bash
A=experiments/random_distance_evaluation/muon_long
python "$A/check.py"
mkdir -p inputs
for arm in $(python -c 'import json,sys; print(*json.load(open(sys.argv[1])))' "$A/sources.json")
do
  python "$A/run.py" "$arm" --out inputs --cache cache --workers 2
  python -m pip freeze > "inputs/$arm-environment.txt"
done
python "$A/collect.py" --inputs inputs --out results
```

The **muon-random-distance-report** artifact contains the following files.

| File | Use |
|---|---|
| summary.md, atlas.pdf, trajectories.pdf | Review coverage and agreement near the minimum and end, and follow the five trajectories. |
| measurements.csv | Inspect every weight hash, validation step, spectrum, shuffle series, cutoff, tail count and fit flag. |
| metrics.csv | Compare panels, phases, roles, arms, α bands, references, constant-two baseline and shuffle counts. |
| pair_changes.csv | Match minimum and end by block and role. A negative change in absolute difference means closer agreement. |
| diagnostics.csv, sensitivity.csv | Inspect abstention, fit failures and null comparisons. Exclude reused control steps or restrict to common successful fits. |
| sources.json, catalog.csv, forward.csv, provenance.json, environment/ | Audit archive IDs, selection, table, commit and package versions. |

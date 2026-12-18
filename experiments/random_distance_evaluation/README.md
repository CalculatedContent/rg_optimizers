# Randomization distance and the power-law exponent

Can the change in a layer's spectrum after an entry shuffle help estimate its tail exponent? This experiment varies the planted exponent, the dimensions and the singular vectors separately. A second test uses trained matrices with unknown ground truth.

## What the workflow runs

[The workflow](../../.github/workflows/random-distance-evaluation.yml) checks the numerics and partitions the synthetic grid over 12 jobs with at most four running at once. All synthetic jobs must succeed before it analyzes trained layers. The report job checks the expected IDs and counts before rendering the atlas. The workflow starts on experiment-branch changes or manual dispatch where available. It uses read-only repository permissions.

| Panel | Matrices | Purpose |
|---|---:|---|
| Dense Haar frames | 6,492 | Vary the power-law density exponent in random orthonormal bases |
| Signed diagonal | 6,492 | Hold every squared singular value fixed and localize the singular vectors |
| Gaussian bulk with Pareto tail | 1,416 | Plant a tail in the upper 20% of modes |
| Independent Gaussian entries | 822 | Estimate finite-size effects under permutation symmetry |
| Independent Student t entries, 2.5 degrees of freedom | 822 | Test heavy entry tails without introducing dependencies |
| Native trained weights | 360 | Use 68 checkpoints from five experimental groups |
| Separate attention analysis | 168 | Split each of 56 packed matrices into Q, K and V, outside the main sample |

The full design uses 101 shapes. The short dimension M takes values 60, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096 and 6000. The ratio Q=N/M takes values 1, 1.25, 1.5, 2, 3, 4, 5, 8 and 10 subject to N ≤ 6000. Only two shape variables are independent. Large M has fewer available ratios, so estimate shape trends on matched cells. The partial-tail panel uses M in {60,128,256,512,1024} and Q in {1,2,4,10} within the same cap.

| Short dimension | Frames or draws per cell | Shuffles per matrix | Planted density exponents |
|---|---:|---:|---|
| 60–256 | 12 | 6 | 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4 |
| 384–512 | 6 | 4 | Same eight |
| 768–1024 | 3 | 4 | Same eight |
| 1536–2048 | 2 | 3 | 1.5, 2, 2.5, 3, 4 |
| 3072–6000 | 1 | 2 | 1.5, 2, 3 |
| Trained | One per stored matrix | 12 | Unknown |

The largest cells measure scaling and need replication for uncertainty estimates. In the main run the 16,044 synthetic matrices use 89,496 permutations. The trained panel adds 4,320, and the separate Q/K/V check adds 2,016. The smaller pilot uses M in {60,128,256}, Q in {1,2,4,10}, five planted levels, three replicates and four shuffles per matrix. It includes the same trained weights. Its random streams overlap the full run.

## How to interpret a distance

[WeightWatcher PR 413](https://github.com/CalculatedContent/WeightWatcher/commit/8a82ea0e8c9e46c3f347499b74e16080ef19e474) pins version 0.9.3. The code calls its Jensen–Shannon distance on ascending squared singular values before and after a uniform permutation of all entries. Both vectors have the same trace. Normalizing them gives spectral mass by rank. The reported distance uses natural logarithms and ranges from zero to sqrt(log 2). Full Gram eigendecompositions run in float64. The smoke test compares them with direct SVD and an independent distance implementation.

Each row represents one input matrix. The field `first` corresponds to one WeightWatcher reference shuffle, `distance` averages all shuffles, and `distance_sd` describes their dispersion. The baseline averages every pair of shuffled spectra for this input. Excess equals distance minus baseline and can be negative. The JSON arrays in the CSV retain every distance. Pairs share permutations and cannot serve as independent observations.

The prescribed eigenvalues are the Pareto midpoint quantiles with density proportional to λ^(-α), normalized to mean one. Each dense pair uses two independent Haar frames. Its diagonal counterpart has one nonzero per row and independent signs. This extreme control changes localization, sparsity and entry distribution together. The mixture keeps the lower Gaussian Gram eigenvalues and joins the tail quantiles at the last retained bulk value. The planted spectrum supplies the original eigenvalues exactly. The program reuses one fit for deterministic isospectral pairs and repeats all shuffles. Within each shape and family, exponents share the same random frames and permutation seeds. Signed diagonal repeats have identical magnitudes. Avoid treating these measurements as independent fits.

`alpha` and `k` give Slope MP and its posterior tail count. The descriptive screen `ok` requires optimizer convergence, an interior exponent and at least two posterior tail modes. It does not test power-law adequacy. The status fields retain exclusions. `alpha_mle` comes from WWFit with its KS-selected threshold. This run studies distance and uses these two fit labels. Silverstein optimization, bootstrap calibration and downstream performance belong to separate experiments.

## Trained weights and validation

[prepare_real.py](prepare_real.py) lists the source run and artifact IDs, digests and checkpoint paths. It checks all 14 ZIP hashes before reading their weights. Six SETOL learning rates and five seeds supply 30 checkpoints. Five Shakespeare SGDM seeds, five AdamW seeds and four time points in one Muon run supply 14. Fashion supplies 24 settings at one seed. The program checks the token-embedding tie and excludes the duplicate head. The manifest records every matrix shape and content hash. Download access and unexpired source artifacts are required for fresh extraction. Preserve the verified ZIPs or the local real.npz and real.json for later replay.

[predict.py](predict.py) holds out complete short dimensions on synthetic tests. The fitted models use log M and log Q, then add either distance or excess. The transfer test trains on dense Pareto matrices and scores other constructions at unseen M. For trained matrices the code holds out whole experimental groups and repeats with all Shakespeare optimizers grouped together. These tests measure prediction of a fitted exponent. Only the synthetic tests have known targets. Check group-level errors, failures and fixed-shape correlations before interpreting pooled trends.

## Reproduce locally

Run from the root of this repository on Linux with Python 3.12. Set GITHUB_TOKEN to a token with Actions read access for the checkpoint step. Omit that step if the verified NPZ and JSON are already available. Replace pilot with full in both commands to reproduce the large grid. Independent workers share no mutable RNG state.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
R=experiments/random_distance_evaluation
python -m pip install -r "$R/requirements.txt"
python -m pip install --no-deps git+https://github.com/CalculatedContent/WeightWatcher.git@8a82ea0e8c9e46c3f347499b74e16080ef19e474
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python "$R/check.py" smoke
mkdir -p inputs
python "$R/bench.py" --profile pilot --out inputs/synthetic.csv
python "$R/prepare_real.py" --cache cache --out inputs/real.npz
python "$R/bench.py" --real inputs/real.npz --out inputs/trained.csv
python "$R/check.py" qkv --input inputs/real.npz --out projections.npz
python "$R/bench.py" --real projections.npz --out inputs/qkv.csv
python "$R/check.py" combine --profile pilot --input inputs --out results
python "$R/predict.py" --input results/combined.csv --out results/validation
python "$R/plot.py" --input results/combined.csv --qkv results/qkv.csv --out results/figures
```

The Actions artifact `random-distance-report` contains figures/atlas.pdf, PNGs, validation/findings.md, coverage counts, input hashes, environment manifests and the per-matrix data. Read the split Q/K/V file separately to avoid counting the packed projections twice.

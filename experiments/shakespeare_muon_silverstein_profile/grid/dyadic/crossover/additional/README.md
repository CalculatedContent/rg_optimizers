# Crossover MLP spectra

The original crossover archive has 810 unique MLP observations across 270 checkpoints. The model checkpoints are the units for downstream accuracy comparisons. A checkpoint contributes three matrices.

| Cohort | Observations | In the 1,768 | Additional |
|---|---:|---:|---:|
| Fashion-MNIST | 720 | 261 | 459 |
| SETOL MNIST | 90 | 15 | 75 |
| Total | 810 | 276 | 534 |

Use `crosswalk.csv` to map each `(shard, case)` pair in the original results to a unique `label`. Rows marked `existing` refer to the original 1,768. Only rows marked `new` appear in `manifest.csv` and in the packed spectra. A SETOL label ending in `_final_fcN` denotes a separate final checkpoint from the same training run as a previously analyzed peak, or an LR32 model absent from the original set. A Fashion label encodes hyperparameters, optimizer, seed, epoch and layer. The Fashion epochs 20 and 60 are endpoints of the two training stages.

## Reading the arrays

From this directory run `python -B recover.py` to verify the archive, or add `--output /tmp/additional.json` to export the arrays. From Python use `from recover import load` and `data = load()`. The standard library suffices. The two XZ parts contain 90,116 ascending squared singular values. The loader restores the byte planes of the little-endian float64 vectors in CSV order and checks each SHA-256 against the manifest and the original crossover digest.

## Rebuilding from the original weights

1. Restore `../../atlas.json` and `../../extra.json` using the parent study's data preparation. Keep the corresponding CSVs, `../../vectors/performance_sources.csv` and `../../functional/weights.py` in place.
2. Download the artifacts identified by `sources.json` as `<ID>.zip` in a temporary directory. They come from [Fashion extension run 43793781330](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43793781330) and [SETOL run 48641196478](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641196478). Each Fashion extension archive contains a copy of the original epoch-20 checkpoint with exactly the original SHA-256, plus the epoch-60 endpoint. For SETOL the checkpoint is `final.npz`.
3. Supply the crossover summary ZIP with SHA-256 `607837e2b4dec8e2fac7644676d6b4fbccb415349e3c7b87b43c6752764bfb94`. Use Python 3.12 and NumPy 2.3.5 with OpenBLAS 0.3.30 on x86-64 with AVX-512 support. Run the following from this directory.

```sh
OPENBLAS_NUM_THREADS=1 python -B recover.py --archives /tmp/crossarchives --reference /tmp/crossprecision093.zip --jobs 2
```

The script checks artifact sizes and hashes, checkpoint hashes, model identities and layer dimensions. It computes the economy SVD with singular vectors in float64, following the original crossover protocol. Pinning OpenBLAS to Haswell for five shards and SkylakeX for eleven reproduced all 810 original spectrum digests. Different BLAS builds can give differences in the last bits. The rebuild stops if any original digest differs. The packed arrays can be read on any architecture.

## Duplicate checks

Checkpoint SHA-256 and layer identity identify the existing 276 matrices. Comparing only spectral hashes to the original 1,768 would miss them because the earlier SVD path produced slightly different rounding. As an independent check, compare every spectrum to all original spectra with equal dimensions, using the Euclidean distance divided by the norm of the replayed spectrum. At a threshold of `1e-8`, the match sets agree exactly. The maximum matched distance is `2.86e-15`, and the smallest distance for an additional observation is `0.00163935`. No two replayed observations match each other under this threshold.

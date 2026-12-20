# WeightWatcher on 17 pretrained checkpoints

This experiment compares the default WWFit power-law MLE with Slope MP on the same matrices. [Actions run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50639345725) · [Results](results/README.md) · [Coverage](results/coverage.csv) · [Every matrix](results/matrices.csv) · [Model and projection summaries](results/summary.csv)

All 58 weight files were processed. Of 8,546 spectra, WWFit returned 8,545 estimates and Slope MP converged on 7,024. Slope MP returned 1,521 nonconverged fits. DINOv2's one-row mask token had insufficient rank for either estimator. The paired sample contains 6,275 matrices including 930 of 955 standalone K/Q projections.

Independent checks reproduced 8,449 ordinary MLEs with maximum absolute difference below 1.7 × 10⁻¹², checked 8,545 Slope MP cutoffs and verified all 8,546 array digests. See the audit script below for exclusions.

![Key and query estimates with paired layer counts](results/kq.svg)

[Key and query means, medians, SD and matrix dimensions](results/kq.csv) · [OpenRaiser matched layers](results/matched.csv) · [Independent numerical checks](results/audit.json)

## Muon and AdamW on the same layer paths

For each architecture and role, we match by tensor path and require both fits to qualify in **both** checkpoints. The chart above instead uses all eligible pairs in each checkpoint. The two summaries therefore have different denominators.

| Architecture | Role | Common layers | Muon WWFit | Muon Slope MP | AdamW WWFit | AdamW Slope MP |
|---|---|---:|---:|---:|---:|---:|
| Transformer++ | K | 21/24 | 4.059 | 1.553 | 2.913 | 2.161 |
| Transformer++ | Q | 20/24 | 3.881 | 1.635 | 2.590 | 2.124 |
| Gated linear attention | K | 23/24 | 4.002 | 3.993 | 2.590 | 2.269 |
| Gated linear attention | Q | 23/24 | 3.933 | 3.668 | 2.603 | 2.284 |

In Transformer++, changing estimators reverses the ordering of the two training recipes. On the Muon checkpoint, the median bulk ratio D is 0.109 for keys and 0.042 for queries. Slope MP has lower common-tail log-survival RMSE on 0 of those 41 projections. This combination calls for checking bulk shape before interpreting the low exponents. The comparison uses the same data for fitting and scoring, so it cannot determine accuracy against a true exponent.

Both estimators give higher means for Muon in the gated model. Its keys and queries are 1024 × 2048, while the Transformer++ projections are 2048 × 2048. Shape and architecture change together.

## Other checkpoints

The V-JEPA 2 chart separates predictor from encoder. The I-JEPA release here contains encoder matrices. Moonlight uses compressed key/value factors, so no standalone key mean appears. Its many experts also make a pooled average across all models misleading.

## What we measured

* The checkpoint list is in [models.json](models.json) and the exact Hugging Face commits are in [revisions.json](revisions.json). [The manifest](results/models.lock.json) lists weight files and their sizes and digests. Work units download and verify one shard at a time. Only derived data are retained.
* We measure all stored two-dimensional tensors, including embeddings, output heads and experts. A projection stored only once counts once. Each input to both estimators is the complete set of squared singular values, computed in float64 from the smaller Gram matrix with no centering or layer rescaling. The archived arrays include zeros. Tiny negative values from floating-point roundoff are clipped at zero.
* Pythia stores Q, K and V interleaved by head. We reconstruct three full projections, preserving head order. For latent attention in Moonlight we report the native query and the two key/value factors separately. Gated linear attention and grouped-query attention need their own shape comparisons. DiT uses only the diffusion transformer. The released vision weights may include multiple components. The full tensor path distinguishes them.
* We call [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474) directly, using `WW_powerlaw.WWFit` and `WW_sharp_mp.fit_sharp_mp` with CPU defaults. Both fits use the relative numerical threshold of 1e-12 times the largest eigenvalue. WWFit needs at least eight usable values and has a small-sample correction below 20. Slope MP needs at least 12. Neither method removes leading modes or targets a particular exponent.

## Reading the data

| Column | Meaning |
|---|---|
| `ww_alpha`, `slope_alpha` | Power-law exponents. Check status before using a returned value. |
| `ww_cutoff`, `ww_k` | WWFit lower cutoff and number at or above it |
| `slope_onset`, `slope_edge`, `slope_cutoff` | Pareto onset, upper MP edge and maximum of the two |
| `slope_overlap_count` | Positive modes from fitted onset up to, but excluding, the MP edge |
| `slope_k`, `slope_h` | Posterior tail count and count at or above the bulk-free cutoff |
| `paired` | Both fits OK, Slope MP posterior count ≥ 1 and bulk-free count ≥ 10 |
| `bulk_d` | Empirical 10th-to-50th percentile ratio divided by its nominal MP counterpart |
| `*_common_*` | Descriptive KS, AD and log-survival RMSE on the same upper observations for both fits, at least ten above the larger cutoff. No refitting or calibrated p-values. |
| `slope_erg_gap`, `slope_erg_old_gap` | Signed differences of geometric and arithmetic ERG ranks from the posterior count |
| `spectral_entropy` | Shannon entropy in nats of normalized squared singular values |

Summary statistics weight eligible matrices equally. Read the eligible count alongside the total. Each model has a single checkpoint. The optimizer comparisons also reflect recipe differences, including learning rates. Multiple layers in one network are dependent. A mean near two does not establish a power law or an optimum in held-out performance.

## Reuse the saved spectra

From this directory, run the following Python snippet with NumPy installed. Each row contains the group and array name needed to recover the full spectrum without model downloads.

```python
from pathlib import Path
import csv
import numpy as np

root = Path("results")
with (root / "matrices.csv").open() as f:
    row = next(r for r in csv.DictReader(f)
               if r["key"] == "transformer-muon" and r["role"] == "Q")
with np.load(root / "shards" / row["group"] / "spectra.npz",
             allow_pickle=False) as data:
    values = data[row["spectrum"]]
assert len(values) == min(int(row["rows"]), int(row["cols"]))
print(row["matrix"], row["ww_alpha"], row["slope_alpha"], values[-5:])
```

## Reproduce

The [workflow](../../.github/workflows/ww17-spectra.yml) specifies Python 3.12, the CPU PyTorch wheel, BLAS settings and the exact WeightWatcher source commit. The [package list](results/packages.txt) records the preflight environment. With those dependencies installed and WeightWatcher on PYTHONPATH, the following commands run tests and process a single-shard model.

```sh
python -m unittest discover -s . -v
python plan.py sample pythia-410m
python run.py sample/models.lock.json pythia-410m 0 1 sample/shards
python collect.py sample
```

With the full results directory present, run `python audit.py results` to recheck the spectra, the ordinary MLE formula at each selected cutoff with a unique threshold, and the Slope MP cutoff calculations. The independent MLE check excludes the small-sample branch and ties at the cutoff. Run `python matched.py results` and `python plot.py results` to regenerate the matched table and the K/Q comparison.

For a multi-shard model pass the zero-based start and number of consecutive files to run.py. Cover each file exactly once. The collector verifies every array's length, ordering, finiteness and SHA-256 digest, checks matrix uniqueness and flags missing shards or roles.

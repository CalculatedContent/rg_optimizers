# Do the leading singular vectors localize?

The bundled snapshot covers 1,208 of 1,768 matrices, with 210,044 valid U/V mode pairs. [Coverage](coverage.csv) includes 764 of 790 Shakespeare matrices, 378 of 378 Fashion-MNIST, 15 of 75 SETOL, the 43 Modern-29M matrices from step 43,452 out of 127 across checkpoints, and 8 of 12 VGG. Both I-JEPA models have spectra only in this snapshot. Of the 1,768 matrices, 1,292 link to at least one intact-model performance metric and 1,182 have both kinds of records. [Performance notes](PERFORMANCE.md) explain the checkpoint units and missing splits.

## Interpretation

[Paired contrasts](paired_contrasts.csv) restrict comparisons to the [same 725 matrices](paired_labels.csv) with at least ten valid modes on either side of every proposed split. The leading modes had lower mean normalized entropy than the remainder for 82.5% with full KS, 81.9% with full AD, 87.7% with four-window Joint AD, 86.2% with six-window Joint AD, 87.7% with native MLE and 92.8% with native Slope MP. A fixed leading eighth already gives 91.3% and a larger median entropy reduction than Slope MP (0.0188 vs 0.0126). Localization supports structure among the leading modes. It cannot uniquely identify an onset because the size of the leading group changes with the rule. These percentages weight matrices equally, with repeated layers and checkpoints from the same runs.

Muon control block 1 K illustrates this ambiguity. Of 128 modes, 17 have low entropy on at least one side, zero on both. The three-diagnostic union flags 27 on either side, two on both. Only seven of those 27 fall among the leading 27. A fresh SVD of the training archive reproduced all four stored fields for this matrix exactly. The [functional sweep](../functional/README.md) separately tests prediction under truncation.

## Reading the data

From the parent directory with NumPy installed, call `from vectors.load import load` and then `load()['K1']['entropy']`. Every metric array has shape (2,m), with U and V in that order, descending squared singular value and zero-based indices. These vectors are the corresponding Gram eigenvectors of WWᵀ and WᵀW for nonzero modes. Their components depend on the coordinate system and their orientation may vary inside degenerate subspaces. The stored arrays contain diagnostics, not the raw vector coordinates.

For a length-d vector v, use pᵢ = |vᵢ|² / Σⱼ |vⱼ|².

* H is normalized Shannon entropy −Σpᵢ log(pᵢ)/log d. This differs from a histogram entropy of vector coordinates.
* IPR is Σpᵢ². P uses WW participation IPR^(−1/4). Conventional participation ratio PR is 1/IPR. The contrast field `participation` uses PR/d.
* L uses WW localization ‖v‖₁/‖v‖∞. The contrast field `localization` uses L/d. Peak mass is max pᵢ.
* [Reference quantiles](reference.json) come from 4,096 isotropic real vectors per dimension. H, P and L use the lower 5% threshold. Peak mass uses the upper 5%. `three` combines H, P or L, and `four` adds peak mass. `either` flags at least one side and `both` requires both sides. Combined tests have different false-positive rates from individual flags. No multiplicity correction is applied. In [per_matrix.csv](per_matrix.csv), `*_in_top_count` counts flagged modes in the top n ranks, where n is the count flagged on either side. Family percentages in [coverage.csv](coverage.csv) weight valid mode pairs equally.

The six `contrast_*.csv` files use the best Pareto grid candidate even when a control distribution scored better. Silverstein k is a population-count proxy for a leading sample prefix. Fractional ranks round to the nearest integer, ties to even. Each delta is the leading mean minus the remaining mean, across valid pairs, averaging the two sides for continuous metrics. Negative H, PR/d or L/d differences and positive flag differences indicate greater leading localization. [All contrasts](contrasts.csv) permit different eligible sets per rule. Those results also include available successful refinements and conditional MLE or Slope MP scans. No held-out performance entered the cutoff choices.

## Reproduction

Run these commands from the parent directory with Python 3.11+ and NumPy. The checksum-verified, byte-shuffled little-endian float64 blocks in `parts/` are split XZ streams. Loading checks every matrix digest and rejects duplicate labels. No external downloads are needed for these commands.

```sh
python vectors/performance.py
python vectors/summarize.py
python vectors/verify.py
```

The summaries read the two parent CSV manifests, optional `out/matrices_*.csv`, `tail/out/*.csv.gz` and `starts/out/starts_*.csv.gz`. The paired table requires all six grid files and both native tail outputs. Each row in [matches](matches.csv), [language](language.csv) and [mlp](mlp.csv) records the source, dimensions, relative spectral error and vector-metric digest. Every included spectrum agreed in relative L2 within 4.37 × 10⁻¹⁵ in this snapshot. The acceptance limit is 10⁻¹⁰. Fresh SVDs use float64 in the source weight orientation. Modes with λ ≤ 10⁻¹⁴ λmax receive missing vector statistics without deleting the eigenvalues from the fit. This mask alone cannot diagnose rank collapse.

### Raw sources and optional extensions

Regeneration requires restored `atlas.json` and `extra.json`. Set `OPENBLAS_NUM_THREADS=1`. Keep raw input archives outside this directory. Actions artifacts may expire.

1. [Run 50198468435](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198468435) ended in failure overall. We used 35 checksum-verified outputs independently, each identifying repository commit b2208376 and WW commit 13301de9. [sources.json](sources.json) lists artifact ID, name, bytes and SHA-256. Store each ZIP as ARTIFACT_DIR/name.zip. Use [Modern-29M step 43,452](https://github.com/CalculatedContent/rg_optimizers/tree/828c3bb5c0c876b88aced93019ec807213276300/experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/results/step-00043452) for MODERN_DIR. Only vector statistics and reference thresholds are reused from that older experiment. Run `python vectors/extract.py ARTIFACT_DIR MODERN_DIR/modes.csv.gz`. This yields 485 unique full-spectrum matches and audits 522 other observations in [unmatched.csv](unmatched.csv).
2. For 514 additional Shakespeare matrices, prepopulate `functional/cache` from the [source manifest](../functional/sources.csv), using artifact IDs as ZIP names. Run `python vectors/augment.py`. For 209 further MLP matrices run `python vectors/classifiers.py ARTIFACT_DIR RECOVERY_DIR --history epoch_history.json`. Use ID.zip for the [Fashion artifacts](fashion_sources.json) from [run 43793781330](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43793781330) and SETOL artifacts 16453258137 and 16454066605 from [run 48641196478](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641196478). RECOVERY_DIR is the [six resume checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified/2026-11-15_fashion_mnist_mlp_experiment02/recovery/inputs).
3. Regenerate reference quantiles with `python vectors/summarize.py --thresholds ARTIFACT_DIR MODERN_DIR/null_thresholds.json`. Dimensions 10, 588, 1280 and 5120 use NumPy SeedSequence([81731, d, 4096]).
4. Optional extensions require network access or verified local checkpoints. For the missing SGDM seed 1344 step 19,000 run `python vectors/augment.py --sg1344`. For I-JEPA install safetensors and run `python vectors/jepa.py 1k` and `python vectors/jepa.py 22k`. Each checks the model SHA-256 and all 193 spectra. Use `--model PATH` for a local file or `--manifest-only` for offline verification of tensor mapping and spectrum hashes. Both offline manifest checks passed here. The actual I-JEPA weights and SGDM archive were unavailable locally. Transfer the generated CSV manifests and matching `parts/*.xz.*` files together, then rerun the summaries and verification.

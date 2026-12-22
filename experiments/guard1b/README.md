# Llama Guard 3 1B update spectra

The target is the [112-row public WeightWatcher table](https://weightwatcher.ai/models/Llama-Guard/Llama-Guard-3-1B.html). [Meta](https://huggingface.co/meta-llama/Llama-Guard-3-1B) identifies the pretrained Llama 3.2 1B model as the starting point. The [GitHub Actions run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51003480508) uses [WeightWatcher 0.9.4](https://github.com/CalculatedContent/WeightWatcher/tree/8fcfe6d1b358b790921ea4e2d8050686bf1963d6).

## Result

The MLE on Guard minus pretrained base reproduces 112/112 published α, α-hat, KS distances and tail counts at the displayed precision. The maximum absolute α difference is 4.93 × 10⁻⁷ or less. Clipping changed no fits. Both downloaded files have the exact SHA-256 values given by the official Meta repository metadata. [File provenance](results/provenance.json) and [matrix results](Llama_Guard_1B_Alpha.csv) are archived here.

| Blocks | Mean α MLE | Mean α Slope-MP | MLE below 2 | Slope-MP below 2 |
| --- | ---: | ---: | ---: | ---: |
| 0–3 | 2.406 | 2.251 | 2 / 28 | 9 / 28 |
| 4–7 | 2.002 | 1.919 | 16 / 28 | 19 / 28 |
| 8–11 | 1.868 | 1.854 | 26 / 28 | 26 / 28 |
| 12–15 | 1.858 | 1.878 | 26 / 28 | 26 / 28 |
| All | 2.033 | 1.976 | 70 / 112 | 80 / 112 |

For the 112 pairs the Pearson correlation between estimates is 0.9283. All 12 disagreements on the threshold occur in blocks 0–5. Eleven go below 2 with Slope-MP, one goes above. The first block with mean α below 2 shifts from block 6 to block 4. The last eight blocks have identical below-threshold classifications in both fits. This result concerns the 1B model only.

The inferred order passes the shape-constrained nearest spectral norm check in all 112 cases. The maximum error in log10(λmax) is 8.1 × 10⁻⁷ or less, while the closest alternative differs by at least 0.000450. Independent MLE replay on the saved spectra gives a maximum absolute difference from WeightWatcher of 5.33 × 10⁻¹⁵ or less, with all fitted tail counts equal.

## Calculation

1. Download the BF16 safetensors from the public [Guard](https://huggingface.co/alpindale/Llama-Guard-3-1B) and [base](https://huggingface.co/NousResearch/Llama-3.2-1B) distributions. Validate hashes against the pinned digests and check the corresponding Meta metadata when available. No weights are uploaded.
2. Pair all seven projection names in each of 16 blocks. The shared keys are Q, K, V, O, gate, up and down. The comparison excludes embeddings, output head and one-dimensional tensors. Convert each member of the pair to float32 before subtraction. Pass a one-key state dictionary for each side so the API sees exactly the same tensor name and shape.
3. Run two calls to the public API, with pl_package set to ww (MLE) and sharp_mp (Slope-MP). Both use the accurate CPU SVD. A recording subclass saves a copy of the eigenvalues and delegates the fit unchanged. The squared Frobenius norm of each explicit difference must agree with the sum of the eigenvalues. Both estimators must receive the same spectrum.
4. Separately call the legacy MLE with fix_fingers set to clip_xmax on the same spectrum. The [website helper](https://github.com/CalculatedContent/flask-website/blob/41288a9b8cde1842143a343c4e978c59cc0d8122/utils/ww_helper.py#L674-L750) uses that option. The calculation omits the separate randomization and determinant diagnostics.
5. Recover the published IDs by sorting the first numeric component of the original lexical key order with the historical NumPy quicksort. The fixed permutation in measure.py avoids platform-dependent tie ordering. No fitted value enters that order. Use the identity α-hat / α = log10(λmax) to verify the mapping independently, with λmax the largest squared singular value. Check the KS distance and fitted tail counts separately.

```python
watcher = ww.WeightWatcher(model=guard_matrix_dict, base_model=pretrained_matrix_dict)
old = watcher.analyze(pl_package="ww", svd_method="accurate", min_evals=10)
new = watcher.analyze(pl_package="sharp_mp", svd_method="accurate", min_evals=10)
```

## Reproduction

Use the dependencies pinned in the workflow and run download.py and measure.py. Alternatively unpack the guard1b-ww Actions artifact into results/ in this folder. Run the following commands.

```sh
python compare.py
python check_mle.py
python plot.py
```

The eigenvalues are in the Actions artifact. The comparison table retains the displayed reference values, matrix names, signed differences and fit diagnostics. Means are unweighted across matrices. Below 2 means strictly less than 2. These are spectral measurements on changes in weights. No held-out behavior was tested.

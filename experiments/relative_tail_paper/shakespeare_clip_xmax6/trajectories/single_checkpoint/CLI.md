# Single-checkpoint CSV reference

The checker fits each selected weight matrix from **one** checkpoint and writes one CSV row per unique matrix. Run it from the directory containing `single_checkpoint.py` and `adapter.py`. Use the parent experiment's Python 3.12 CPU environment and pinned versions. PyTorch is needed to open a PyTorch file. [Pinned requirements](https://github.com/CalculatedContent/rg_optimizers/blob/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/requirements.txt)

```sh
python single_checkpoint.py example_modified_1344_20k.npz --output report.csv
python single_checkpoint.py example_modified_1344_20k.npz --layer transformer.wpe.weight
python single_checkpoint.py model.pt --layer transformer.wte.weight --output token_embedding.csv
python single_checkpoint.py matrix.npy --min-tail-growth 3 --max-d-gap 0.01
```

Omit `--output` to write CSV to standard output. Repeat `--layer` to select several names from the same checkpoint. An unknown name or an unreadable input exits with status 2. A layer that fails to fit gets the label `fit_unavailable`, an `error` message and exit status 1 for the command.

## Supported inputs

| Input | Contents |
|---|---|
| `.npz` | One numeric, one-dimensional array of eigenvalues per named matrix. Supply all eigenvalues, including any zeros, before cutoff selection or upper-tail clipping. The example comes from the modified AdamW Shakespeare run at update 20,000, seed 1344. |
| `.npy` | One full eigenvalue spectrum (one dimension) or one real floating-point dense weight matrix (two dimensions). The filename stem serves as the layer name. |
| `.pt`, `.pth` | A named tensor state dictionary, either at the top level or under `state_dict`, `model_state_dict` or `model`. The checker reads dense two-dimensional floating-point tensors with `torch.load(..., weights_only=True, map_location="cpu")`. If a trusted training archive contains custom objects, supply a tensor-only export from your training code. |

A spectrum contains squared singular values of the weight matrix. Matrix inputs follow the study's float32 copy and CPU SVD convention without trace normalization. A one-dimensional array of singular values must be squared before use. In a PyTorch state dictionary, identical storage views count once. The checker also identifies exactly equal token-embedding and output-head weights under the study's tied NanoGPT names. The `aliases` field lists other names for the same matrix. NumPy archives should include one entry per unique matrix. [Original spectra archive](https://github.com/CalculatedContent/rg_optimizers/blob/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/spectra.zip)

## Reading the fields

| Fields | Meaning |
|---|---|
| `N`, `raw_k`, `raw_k_over_N` | Full eigenvalue count, raw fitted count above the selected lower cutoff, and their ratio. WeightWatcher filters numerical zeros before fitting. |
| `raw_alpha`, `raw_D`, `raw_xmin` | The raw power-law exponent, Kolmogorov–Smirnov (KS) distance and fitted lower cutoff. |
| `strict_alpha`, `strict_D`, `strict_xmin` | The corresponding strict-six fit after any accepted upper-tail removal. |
| `n_removed`, `strict_k`, `strict_k_over_N`, `tail_growth` | Number removed at the top, fitted count retained above the new cutoff, retained count divided by original `N`, and retained count divided by `raw_k`. |
| `alpha_full_at_alt_xmin`, `D_full_at_alt_xmin`, `k_full_at_alt_xmin` | Exponent, KS distance and fitted count on the **intact** spectrum at `strict_xmin`. The count includes the restored upper values. |
| `D_gap` | `D_full_at_alt_xmin − raw_D`. Each distance compares a fitted and empirical distribution above its own lower cutoff. The two cutoffs may select different observations. |
| `min_tail_growth`, `max_D_gap` | The tolerances used for this row, also settable on the command line. |

The included adapter matches the published strict-six implementation byte for byte. It uses WeightWatcher 0.7.7 and checks the **actual** removal count, from zero through six. The checker takes the intact estimate from the same WeightWatcher `WWFit` candidate grid at the exact lower cutoff selected by the strict fit. [Original fitting adapter](https://github.com/CalculatedContent/rg_optimizers/blob/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/adapter.py)

## Reading the decision

* `keep_raw` means strict-six accepted no upper-tail removal.
* `compare_both` means strict-six accepted a removal, the retained count reached at least three times the raw count, and the intact KS distance at the alternative cutoff exceeded the raw distance by at most 0.01. Report both fits and their counts.
* `sensitive_keep_raw` means strict-six accepted a removal but the result failed at least one of those comparisons. Retain the raw fit as the primary description and report sensitivity if it matters.

These defaults express proposed reporting tolerances. An absolute difference of 0.01 represents one percentage point of maximum CDF discrepancy. The comparison supplies neither a significance test nor an absolute goodness-of-fit criterion. A single checkpoint cannot establish persistence across steps or seeds.

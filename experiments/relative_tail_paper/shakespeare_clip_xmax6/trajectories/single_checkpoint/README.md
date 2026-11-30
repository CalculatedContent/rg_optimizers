# Should I use finger clipping on this layer?

One checkpoint can reveal two competing estimates of a layer exponent. This tool asks whether trimming the top of the spectrum reveals a much broader tail that also fits the intact spectrum nearly as well. It needs only the weights or their eigenvalues. Apply the same check to each layer, regardless of the optimizer.

## Try one layer

Run this example in a Python 3.12 environment. It downloads the fitting script, its adapter and one Shakespeare checkpoint's spectra, then analyzes the positional embedding. The parent study specifies the package versions.

```sh
mkdir -p shakespeare-finger-check && cd shakespeare-finger-check &&
base=https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/paper/relative-tail-extension/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories &&
curl -fsSLo requirements.txt "$base/requirements.txt" &&
for file in adapter.py single_checkpoint.py example_modified_1344_20k.npz; do
    curl -fsSLo "$file" "$base/single_checkpoint/$file" || exit 1
done &&
python -m pip install -r requirements.txt &&
python single_checkpoint.py example_modified_1344_20k.npz --layer transformer.wpe.weight
```

For a PyTorch checkpoint, install CPU PyTorch if needed and run the following in the same folder. The utility analyzes named two-dimensional weight matrices. It also accepts a matrix in NumPy format or a named archive of spectra. [Supported inputs and CSV fields](CLI.md)

```sh
python single_checkpoint.py model.pt --output layer_diagnostics.csv
```

## Read the decision

1. Fit the raw spectrum and record its exponent, KS distance and fitted tail count.
2. Run the strict-six finger procedure. It may remove up to six of the largest eigenvalues. If it accepts a change, record the new lower cutoff and the number of eigenvalues the fit retained.
3. Restore the removed eigenvalues. At the new lower cutoff, re-estimate the exponent on **all** original eigenvalues above that cutoff. Subtract the raw KS distance from the resulting KS distance.

| CSV decision | How to use it |
|---|---|
| `keep_raw` | The strict-six fit retained the original upper tail. Report the raw fit. |
| `sensitive_keep_raw` | Clipping changed the fit, but the candidate missed the coverage or distance criterion. Keep the raw estimate primary. |
| `compare_both` | Clipping retained at least three times the raw tail count and the intact alternative increased KS distance by at most 0.01. Report both exponents, cutoffs and tail counts. If your stated target is the broader spectral tail, identify its exponent explicitly. |
| `fit_unavailable` | Read the error field before interpreting the layer. |

The two numerical defaults are exploratory tolerances. Change them with `--min-tail-growth` and `--max-d-gap`. Each distance measures the maximum CDF discrepancy on its own fitted range. Both fits in the distance comparison use the intact spectrum above their respective lower cutoffs. A difference of 0.01 is one percentage point of CDF discrepancy. It does not set a statistical significance level or establish that the removed eigenvalues are outliers. The user's target matters: fitting a broad part of the spectrum and describing its extreme upper tail can give different, reproducible exponents.

## Worked example

For the modified AdamW positional embedding at 20,000 updates, seed 1344, the raw fit uses 8 of 64 eigenvalues and gives α = 3.590 and D = 0.1190. Removing two eigenvalues gives a fit on 46 eigenvalues with α = 1.413. Restoring both values and fitting above the broader cutoff gives 48 eigenvalues, α = 1.390 and D = 0.1222. The tail count grew by a factor of 5.75, while the intact KS distance increased by 0.0031. The decision is `compare_both`.

## Check against other training seeds

The diagnostic only sees one matrix from one checkpoint. We evaluated its flags afterward against the four other training seeds for the same optimizer, matrix and step. A seed corroborates a flag when its own raw fit uses at least three times the focal raw count and its raw exponent lies within 0.25 of the focal clipped exponent. This measures recurrence of a broader fit. Several flags may share one corroborating seed, and successive checkpoints reuse the same runs.

| Shakespeare checkpoints | Matrix–seed fits | Flags | Flags corroborated | Additional corroborated candidates missed |
|---|---:|---:|---:|---:|
| Lowest observed mean test perplexity per optimizer in the 20k–100k window | 270 | 19 | 16 | 14 |
| Shared 40k, 60k, 80k and 100k checkpoints | 1,080 | 41 | 19 | 29 |

These results support using the rule to flag layers for inspection. They leave substantial uncertainty about automatically replacing a reported exponent. The included [numerical results](peer_check.csv) also show how coverage changes at tolerances of 0.005 and 0.02. The examples and evaluation come from one architecture and the same five runs per optimizer.

To reproduce the evaluation from the [parent folder's spectra and tables](../README.md), run the commands below from this directory in a checkout.

```sh
python audit_spectra.py --source .. --all-checkpoints --output /tmp/shakespeare_full_fits.csv
python check_peers.py /tmp/shakespeare_full_fits.csv /tmp/shakespeare_peer_check.csv
```

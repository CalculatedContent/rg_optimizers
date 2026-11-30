# Shakespeare test perplexity versus average α after finger clipping

Each curve follows five Tiny Shakespeare GPT runs at the same training updates. The ordinate gives mean test perplexity per character. The abscissa gives the confidence-weighted, relative-tail model exponent after clipping. Each page in the [PDF](Shakespeare_perplexity_vs_clipped_alpha.pdf) covers one optimizer and shows two fitting rules. Both rules enforce a cap of six actual eigenvalues removed per matrix. The first tries clipping on all 18 matrices. The second tries it only for matrix fits whose original exponent exceeds six.

| Optimizer | All matrices eligible | Only raw α > 6 eligible |
|---|---|---|
| SGD with momentum | [Open image](Shakespeare_sgdm_perplexity_vs_clipped_alpha_all.png) | [Open image](Shakespeare_sgdm_perplexity_vs_clipped_alpha_raw_over_6.png) |
| Native AdamW | [Open image](Shakespeare_native_perplexity_vs_clipped_alpha_all.png) | [Open image](Shakespeare_native_perplexity_vs_clipped_alpha_raw_over_6.png) |
| Modified AdamW | [Open image](Shakespeare_modified_perplexity_vs_clipped_alpha_all.png) | [Open image](Shakespeare_modified_perplexity_vs_clipped_alpha_raw_over_6.png) |

## What each point measures

We refit each complete matrix spectrum with the strict-six WeightWatcher 0.7.7 procedure documented in the [parent experiment](../README.md). For each layer we compute w = (k/N)/(D + 0.02), with the retained fitted tail count k, original spectrum size N and new KS distance D. Each seed contributes a model mean α equal to the weighted mean of its 18 layer exponents and a test perplexity equal to exp(mean test cross-entropy in nats per character). The points average the seed coordinates separately. Error bars give one standard error over the five seeds on each axis. The path connects measurements in training order.

Both AdamW variants use five directly saved weight checkpoints from 20,000 through 100,000 updates, every 20,000 updates. SGDM uses nine directly saved checkpoints every 10,000 updates plus the 33,000-update minimum. For that additional point, the earlier study replayed 3,000 updates from each archived 30,000-update state. Its 90 uncorrected layer exponents agree with the original records to within 0.0000025. The 500-update logs identify the observed perplexity minima; between the saved snapshots those logs contain summary fits rather than complete spectra. The curves show measured snapshots and the verified 33k replay.

| Optimizer | Lowest observed PPL step (20k–100k) | Test PPL | Clipped α (all eligible) | Clipped α (raw > 6 eligible) | Clipped α at 100k (all eligible) |
|---|---:|---:|---:|---:|---:|
| SGD with momentum | 33,000 | 5.400 ± 0.030 | 1.673 ± 0.012 | 1.959 ± 0.033 | 1.983 ± 0.037 |
| Native AdamW | 20,000 | 5.052 ± 0.011 | 1.746 ± 0.025 | 2.394 ± 0.069 | 2.008 ± 0.042 |
| Modified AdamW | 20,000 | 5.111 ± 0.016 | 1.977 ± 0.021 | 2.445 ± 0.077 | 2.390 ± 0.023 |

## Reproduce on a CPU

The supplied CSV files give five-seed means, individual seed coordinates and per-matrix fits. To redraw the figures from the seed measurements, run the following commands in this folder with Python 3.12.

```sh
python -m pip install -r requirements.txt
python plot_curves.py --input seed_curves.csv --output .
```

To recompute the fits from the full spectra, unzip the supplied archive into this directory and run the following. Each NPZ contains the complete eigenvalue arrays of all 18 fitted matrices for one optimizer, update and seed. The check compares the unclipped layer exponents and tail counts to their published values before forming the corrected curves.

```sh
python -m zipfile -e spectra.zip .
python reproduce.py
python plot_curves.py --input seed_curves.csv --output .
```

[Original experiments and per-seed test metrics](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results) · [Clipping at the perplexity minima](https://github.com/CalculatedContent/rg_optimizers/tree/f0a39ae2fb4a593968e0d2a97561c155bf94d673/experiments/relative_tail_paper/shakespeare_clip_xmax6)

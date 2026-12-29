# TinyStories weighted α and WikiText-2 perplexity

[Measurement run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51418273729) · [112 weighted means](alpha_vs_perplexity.csv) · [Matrix tables and model revisions](results/) · [Excluded fits](invalid_fits.csv)

## Findings

Pooled K + Q α generally rises with test perplexity in the base group. The relationship is weaker for Slope-MP in the instruction group. Neither ranking is strictly monotone. The base 3M checkpoint had the lowest test perplexity in its group (19,873.63, Slope-MP K + Q α = 2.066). The instruction 28M checkpoint led its group (18,762.39, α = 2.753). These are out-of-domain WikiText-2 measurements, so the ranking does not establish performance on TinyStories.

Spearman rank correlations between weighted α and test perplexity use seven observations per row. With this sample size, treat estimator differences as descriptive.

| Release group | Estimator | Keys | Queries | K + Q | Whole model |
|---|---|---:|---:|---:|---:|
| Base | Slope-MP | 0.714 | 0.714 | 0.714 | 0.714 |
| Base | WWFit MLE | 0.607 | 0.679 | 0.571 | 0.500 |
| Instruct | Slope-MP | 0.357 | 0.536 | 0.357 | 0.286 |
| Instruct | WWFit MLE | 0.357 | 0.536 | 0.536 | 0.143 |

![Slope-MP weighted means](slope_mp.svg)

![WWFit MLE weighted means](mle.svg)

## Coverage and limitations

The 14 Hugging Face releases comprise **12 distinct sets of measured matrices**. The one-layer 21M and two-layer 33M releases match across base and Instruct on all 9 and 15 float32 matrix hashes, respectively. The one-layer test perplexities agree exactly and the two-layer values differ by about 0.002. Both entries remain in each comparison by release group. These groups are not independent. Size labels come from the model repositories. Actual parameter counts appear in the checkpoint tables.

All 510 matrix entries have both estimator records, including the failed fits. All diagnostics marked analysis_complete passed. All valid fits have ERG results. Each mean uses only fit_ok rows, so estimator coverage differs.

| Estimator | Keys | Queries | K + Q | Whole model |
|---|---:|---:|---:|---:|
| WWFit MLE | 78/78 | 78/78 | 156/156 | 510/510 |
| Slope-MP | 77/78 | 77/78 | 154/156 | 472/510 |

The 38 failed Slope-MP fits include the key and query in zero-based block 1 of the four-layer base 33M checkpoint. Its pooled mean uses 6 of 8 fits. The other failures comprise 10 value projections, 5 attention output projections and 21 MLP matrices. No missing fit was assigned a numerical weight or imputed α.

## Reproduction

[run.py](run.py) uses WeightWatcher 0.9.4 at revision `8fcfe6d1b358b790921ea4e2d8050686bf1963d6` and the [original ladder code](https://github.com/CalculatedContent/rg_optimizers/tree/471fc48999fa113436774da152544e21d828cc67/experiments/ww_ladder). Each checkpoint uses the GPT-Neo 125M tokenizer on 16 evenly spaced windows of 1,024 targets for each WikiText-2 split. Perplexity is exp(mean token negative log likelihood). The training split here refers to WikiText-2. The model pretraining corpus was not scored.

The mean is Σ(wα)/Σw, with w = k/N, k = num_pl_spikes and N the larger matrix dimension. Pooled K + Q combines all valid projection fits directly. Whole model includes each two-dimensional weight entry once, including token embeddings, position embeddings and the output head. Each model folder contains checkpoint.csv and matrices.csv.xz with hashes, fit flags, correlation traps and ERG diagnostics. Full model weights remain at the pinned source revisions.

From this directory, run `python audit.py` to verify the archived tables and `python plot.py` to regenerate both SVGs. These steps need pandas and NumPy only. The original workflow PNGs remain available as [Slope-MP](slope_mp.png) and [WWFit MLE](mle.png).

# Open-Sci 130M across eight pretraining datasets

[Seven new trajectories](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52228680904) · [C4 reference](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52224750812) · [Hugging Face data](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/e1a8b00b61f155c5d83a669bfbf989c392dc624a/ww_standard/opensci_130m_seven/52228680904-1/collection) · [Scores](results/scores.csv) · [Means](results/means.csv) · [Trends](results/trends.csv) · [Full summary](results/summary.csv)

We measured 247 distinct sets of weights across seven additional datasets. Including the original 37 C4 checkpoints gives 284. Each test used the same 16,384 WikiText-2 targets. **SlimPajama** had the lowest release perplexity at **37.16**. Lower perplexity means better next-token predictions on this sample.

## Final releases

The publisher’s conversion paths identify the releases as iteration 72,661. The table sorts them by test perplexity. The charts end at step 72,000, the last explicitly numbered save. Each dataset link opens its training curves, α versus perplexity plots, block variation and individual layer heatmaps.

| Dataset | Saves incl. release | Test PPL | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | Valid Slope-MP fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [SlimPajama](results/slimpajama/) | 37 | 37.16 | 3.280 | 2.474 | 5.452 | 2.323 | 2.027 | 4.083 | 143/155 |
| [DCLM](results/dclm/) | 37 | 38.32 | 3.117 | 2.541 | 5.297 | 2.357 | 2.054 | 4.059 | 144/155 |
| [Pile](results/pile/) | 37 | 38.64 | 3.347 | 2.761 | 5.173 | 2.318 | 1.983 | 4.015 | 145/155 |
| [HPLT 2.0](results/hplt-2_0/) | 37 | 40.52 | 3.034 | 2.662 | 5.399 | 2.366 | 2.033 | 4.180 | 148/155 |
| [Nemotron-CC-HQ](results/nemotron-hq/) | 37 | 42.11 | 3.045 | 2.652 | 5.212 | 2.368 | 2.033 | 4.051 | 141/155 |
| [FineWeb-Edu](results/fineweb-edu-1_4t/) | 37 | 44.65 | 3.279 | 2.614 | 5.325 | 2.385 | 2.059 | 3.971 | 145/155 |
| [C4](results/c4/) | 37 | 45.87 | 3.045 | 2.405 | 5.213 | 2.414 | 2.042 | 4.284 | 148/155 |
| [CommonCorpus](results/commoncorpus/) | 25 | 63.37 | 3.038 | 2.644 | 5.744 | 2.289 | 1.991 | 4.077 | 141/155 |

## Does query α decline as it did in C4?

C4’s Slope-MP query mean declined at every transition from 60,000 through 72,000. Over these same six transitions, 3 of seven new runs had a strictly decreasing query mean. Restricting each run to query blocks with valid fits throughout its plotted trajectory gave 3 of seven. MLE showed an uninterrupted decline in 1 of seven. The counts describe this specific interval, chosen from the earlier C4 result.

![Perplexity and Slope-MP means through training](results/comparison_Slope_MP.jpg)

![Perplexity and MLE means through training](results/comparison_MLE.jpg)

## Association with test perplexity

Spearman ρ compares the direct effective-rank-weighted α with test perplexity over 23 common saves from step 28,000 through 72,000. A positive sign means lower α generally accompanies lower perplexity. The dataset plots use all available numbered steps after the first and can therefore have different coefficients. These observations come from successive checkpoints in a single trajectory per training set.

| Dataset | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | Slope-MP Q at 60k | At 72k | Declines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C4 | -0.02 | +0.37 | -0.74 | +0.14 | +0.41 | -0.31 | 2.167 | 2.034 | 6/6 |
| Pile | -0.61 | -0.09 | -0.76 | +0.15 | +0.61 | -0.36 | 2.093 | 1.983 | 5/6 |
| SlimPajama | -0.61 | +0.52 | -0.66 | +0.25 | +0.62 | -0.46 | 2.137 | 2.033 | 5/6 |
| FineWeb-Edu | -0.47 | +0.28 | -0.49 | +0.42 | +0.52 | -0.27 | 2.173 | 2.069 | 6/6 |
| DCLM | -0.58 | +0.22 | -0.55 | +0.50 | +0.45 | +0.35 | 2.151 | 2.049 | 5/6 |
| Nemotron-CC-HQ | -0.54 | -0.19 | -0.34 | -0.20 | +0.75 | +0.35 | 2.116 | 2.021 | 6/6 |
| HPLT 2.0 | -0.62 | +0.34 | -0.57 | +0.06 | +0.68 | -0.11 | 2.140 | 2.027 | 6/6 |
| CommonCorpus | -0.71 | +0.41 | -0.67 | +0.49 | +0.47 | -0.15 | 2.094 | 1.999 | 5/6 |

![Test perplexity on the held-out WikiText-2 sample](results/comparison.jpg)

## Coverage and limitations

* Each of the seven new sets passed the test gate at every pinned save. Of 38,285 native matrix measurements, MLE returned 38,285 valid α values and Slope-MP returned 35,662. Slope-MP was missing 2 keys and 0 queries across the seven. There were 132 additional diagnostic flags on valid α rows. The full tables preserve failures and diagnostic flags.
* CommonCorpus has no public refs for steps 2,000–22,000. The [26,000 upload](https://huggingface.co/open-sci/open-sci-ref-v0.01-0.13b-commoncorpus-300B-4096/tree/0bbf8058088655c1b77af65f04a4e3f8b4c38fde) contains no model weights. It contributed 24 numbered saves and the release. All other datasets contributed 36 numbered saves and a release each. No missing step was interpolated.
* Each curve omits the first available numbered checkpoint, 24,000 for CommonCorpus and 2,000 for the others. Separate release scores are retained. The common window avoids comparing disjoint sections of training.
* Publisher configuration paths indicate a learning rate of 0.006 for the selected C4 and DCLM variants and 0.004 for the other six. This is an observational comparison. Dataset, training recipe and test-domain differences can all affect results. See the [inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52228450862), [history check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52228540642) and [pinned inputs](plan.json).

## Method and data

WeightWatcher 0.9.5 at [1bdc370](https://github.com/CalculatedContent/WeightWatcher/tree/1bdc370e446a772f0c77f62ea8905817bab9ccc9) used one full CPU spectrum per matrix for MLE and Slope-MP, with separately seeded shuffled spectra for traps. Each checkpoint has 22 blocks with seven projections per block and one tied input and output matrix, for 155 physical matrices. The loader reads safetensors through the local architecture adapter. We checked weight digests, canonical tensor uniqueness, the tokenizer and input and label digests. The audit recomputed perplexity from 64 disjoint 256-target window losses and checked the paired estimator rows.

Means weight each valid matrix by the effective rank of its Gram matrix. For eigenvalues normalized to fractions p, the weight is exp(−Σ p log p). Means tables also include arithmetic means, counts, unweighted quartiles and a sensitivity analysis restricted to the same matrix identities across all plotted saves for each estimator. Shaded bands show variation across blocks. Shared trap counts appear on both estimator rows and are counted once in summaries.

[Raw data for the seven runs](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/e1a8b00b61f155c5d83a669bfbf989c392dc624a/ww_standard/opensci_130m_seven/52228680904-1/collection) · [C4 data](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/aa08f517cd5528948753338a3b62b15dc22173d5/ww_standard/opensci_c4_130m/52224750812-1/collection) · [Input receipts](results/provenance.json) · [Result checksums](results/SHA256SUMS)

The archive contains the score records, full matrices in Parquet, original checkpoint files, means, trends and SHA-256 manifests. Only derived measurements and metadata are redistributed. [Audit code](audit.py) and [plotting code](figures.py) reproduce the tables and figures. Use Python 3.12 and the pinned scientific packages in [requirements.txt](../requirements.txt). To recreate a single run, expand its checkpoints.zip and map each tag to its zero-based plan position. Then call audit on those numbered directories. The full workflow is in [the reporting job](../../../.github/workflows/ww-opensci-seven-report.yml).

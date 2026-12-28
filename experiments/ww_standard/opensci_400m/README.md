# Open-Sci 400M across 8 pretraining datasets

[Measurement run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241503237) · [Hugging Face archive](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/f5cd3c33a249acf25d17954bd0989a1305d234ec/ww_standard/opensci_400m/52241503237-1/collection) · [Pinned checkpoints](plan.json) · [Test scores](results/scores.csv) · [Means](results/means.csv) · [Trends](results/trends.csv) · [Full summary](results/summary.csv) · [130M run](../opensci_seven/README.md)

The audit covers **282 checkpoints** with 155 unique weight matrices per checkpoint. Every checkpoint was evaluated on the same 16,384 WikiText-2 test targets. Among the final releases, **Pile** had the lowest perplexity at **24.94**. Lower perplexity means better next-token prediction on this sample.

## Final releases

The table orders the releases by test perplexity. Each α is an arithmetic mean weighted by Gram effective rank. Each block plot shows the individual key and query fits at release. The numbered training checkpoints are analyzed separately, so a release can differ from the lowest-perplexity checkpoint of its run.

| Training data | Release step | PPL | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | K and Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [Pile](results/pile/) | 73,243 | 24.94 | 2.692 | 2.516 | 5.250 | 2.384 | 2.118 | 4.010 | [Block plot](results/pile/release.jpg) |
| [SlimPajama](results/slimpajama/) | 73,243 | 25.73 | 2.737 | 2.617 | 5.161 | 2.352 | 2.126 | 4.020 | [Block plot](results/slimpajama/release.jpg) |
| [DCLM](results/dclm/) | 73,243 | 26.42 | 2.828 | 2.598 | 4.899 | 2.358 | 2.134 | 4.026 | [Block plot](results/dclm/release.jpg) |
| [Nemotron-CC-HQ](results/nemotron-hq/) | 73,243 | 28.16 | 2.870 | 2.712 | 4.937 | 2.386 | 2.187 | 4.038 | [Block plot](results/nemotron-hq/release.jpg) |
| [HPLT 2.0](results/hplt-2_0/) | 73,243 | 28.17 | 2.751 | 2.647 | 4.878 | 2.389 | 2.165 | 4.091 | [Block plot](results/hplt-2_0/release.jpg) |
| [FineWeb-Edu](results/fineweb-edu-1_4t/) | 73,243 | 30.21 | 2.768 | 2.569 | 4.866 | 2.356 | 2.146 | 3.979 | [Block plot](results/fineweb-edu-1_4t/release.jpg) |
| [C4](results/c4/) | 73,243 | 30.47 | 2.876 | 2.645 | 4.915 | 2.416 | 2.170 | 3.961 | [Block plot](results/c4/release.jpg) |
| [CommonCorpus](results/commoncorpus/) | 73,243 | 43.39 | 2.602 | 2.600 | 4.724 | 2.295 | 2.093 | 3.833 | [Block plot](results/commoncorpus/release.jpg) |

[Compare whole-model averages](results/averages/) · [Averages report](results/averages/averages.pdf) · [All averages by checkpoint](results/averages/model_alpha.csv)

## The 130M and 400M size ladder

The [ladder folder](../opensci_ladder/) preserves the 130M plots and reports. These charts pair the two releases trained on each corpus at about 300B tokens. The publisher steps are 72,661 for 130M and 73,243 for 400M. The plots use the same WikiText-2 test targets at both sizes. The batch sizes differ across model sizes.

[Release measurements at both sizes](results/ladder_releases.csv) · [Slope-MP image](results/ladder_Slope_MP.jpg) · [MLE image](results/ladder_MLE.jpg)

![Matched releases with Slope-MP](results/ladder_Slope_MP.jpg)

## Through training

The charts omit each run’s first available numbered checkpoint and the separate release. Gaps mark missing observations. The horizontal scales align training steps across datasets. Each column uses the same vertical scale across runs. The numbers below each curve refer to its last numbered checkpoint.

![Perplexity and Slope-MP means through training](results/comparison_Slope_MP.jpg)

![Perplexity and MLE means through training](results/comparison_MLE.jpg)

## Does α move with perplexity?

The values below are within-run Spearman correlations over the **23 shared saves** from step 4,000 to 72,000. Positive values mean lower α tends to accompany lower test perplexity. Only paired, valid observations enter each correlation. The scatter plots linked by dataset use all its available steps after its first numbered save. Their estimates can therefore differ from the shared period.

| Training data | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all |
|---|---:|---:|---:|---:|---:|---:|
| [Pile](results/pile/perplexity.jpg) | -0.56 | +0.25 | -0.89 | -0.45 | +0.14 | -0.84 |
| [SlimPajama](results/slimpajama/perplexity.jpg) | -0.84 | -0.18 | -0.92 | -0.33 | +0.28 | -0.93 |
| [DCLM](results/dclm/perplexity.jpg) | -0.81 | +0.21 | -0.82 | -0.14 | +0.23 | -0.76 |
| [Nemotron-CC-HQ](results/nemotron-hq/perplexity.jpg) | -0.83 | -0.37 | -0.78 | -0.46 | -0.22 | -0.53 |
| [HPLT 2.0](results/hplt-2_0/perplexity.jpg) | -0.82 | -0.76 | -0.87 | -0.53 | -0.25 | -0.93 |
| [FineWeb-Edu](results/fineweb-edu-1_4t/perplexity.jpg) | -0.85 | -0.41 | -0.81 | -0.28 | +0.25 | -0.75 |
| [C4](results/c4/perplexity.jpg) | -0.84 | -0.65 | -0.81 | -0.44 | -0.27 | -0.75 |
| [CommonCorpus](results/commoncorpus/perplexity.jpg) | +0.23 | -0.05 | -0.63 | +0.23 | +0.62 | -0.66 |

![Perplexity on the shared WikiText-2 sample](results/comparison.jpg)

## Query α near the end of training

From step 60,000 to 72,000, Slope-MP query α fell at every one of the 6 transitions in **3 of 6** runs with complete coverage. MLE showed that pattern in **0 of 6** complete runs. Restricting Slope-MP to the same query blocks with valid fits throughout each plotted run gave **3 of 6** complete runs.

Fractions count declines among adjacent transitions with both endpoints observed. Missing saves break a sequence. The linked charts show how much the estimates vary across blocks. Shading spans the middle 50% of the observed block values.

| Training data | Slope-MP Q at 60,000 | At 72,000 | MLE declines | Slope-MP declines | Slope-MP fixed blocks |
|---|---:|---:|---:|---:|---:|
| [Pile](results/pile/blocks.jpg) | 2.216 | 2.141 | 3/6 | 5/6 | 5/6 |
| [SlimPajama](results/slimpajama/blocks.jpg) | 2.219 | 2.138 | 3/6 | 6/6 | 6/6 |
| [DCLM](results/dclm/blocks.jpg) | — | 2.140 | 3/5 | 4/5 | 5/5 |
| [Nemotron-CC-HQ](results/nemotron-hq/blocks.jpg) | 2.273 | 2.180 | 3/6 | 5/6 | 5/6 |
| [HPLT 2.0](results/hplt-2_0/blocks.jpg) | 2.274 | 2.191 | 3/4 | 3/4 | 3/4 |
| [FineWeb-Edu](results/fineweb-edu-1_4t/blocks.jpg) | 2.239 | 2.153 | 3/6 | 6/6 | 6/6 |
| [C4](results/c4/blocks.jpg) | 2.276 | 2.164 | 4/6 | 6/6 | 6/6 |
| [CommonCorpus](results/commoncorpus/blocks.jpg) | 2.161 | 2.095 | 4/6 | 5/6 | 5/6 |

## Fit coverage

Each estimator had **43,710** opportunities to fit a native matrix. MLE returned **43,710** valid α values and Slope-MP returned **40,632**. The missing Slope-MP counts are 2 for keys and 7 for queries. The matrix tables preserve failed fits and diagnostic flags. The counts below include the first save and release. “Plotted” counts only the numbered checkpoints in each training curve.

| Training data | Numbered saves | First step omitted | Plotted | MLE fits | Slope-MP fits | Matrices |
|---|---:|---:|---:|---:|---:|---|
| [Pile](results/pile/scores.csv) | 36 | 2,000 | 35 | 5,735/5,735 | 5,377/5,735 | [Matrix table](results/pile/matrices.csv.gz) |
| [SlimPajama](results/slimpajama/scores.csv) | 36 | 2,000 | 35 | 5,735/5,735 | 5,414/5,735 | [Matrix table](results/slimpajama/matrices.csv.gz) |
| [DCLM](results/dclm/scores.csv) | 27 | 2,000 | 26 | 4,340/4,340 | 4,016/4,340 | [Matrix table](results/dclm/matrices.csv.gz) |
| [Nemotron-CC-HQ](results/nemotron-hq/scores.csv) | 36 | 2,000 | 35 | 5,735/5,735 | 5,202/5,735 | [Matrix table](results/nemotron-hq/matrices.csv.gz) |
| [HPLT 2.0](results/hplt-2_0/scores.csv) | 34 | 2,000 | 33 | 5,425/5,425 | 5,048/5,425 | [Matrix table](results/hplt-2_0/matrices.csv.gz) |
| [FineWeb-Edu](results/fineweb-edu-1_4t/scores.csv) | 33 | 2,000 | 32 | 5,270/5,270 | 4,912/5,270 | [Matrix table](results/fineweb-edu-1_4t/matrices.csv.gz) |
| [C4](results/c4/scores.csv) | 36 | 2,000 | 35 | 5,735/5,735 | 5,288/5,735 | [Matrix table](results/c4/matrices.csv.gz) |
| [CommonCorpus](results/commoncorpus/scores.csv) | 36 | 2,000 | 35 | 5,735/5,735 | 5,375/5,735 | [Matrix table](results/commoncorpus/matrices.csv.gz) |

### Steps absent from the plotted grid

[Pinned checkpoints](plan.json) · [Public inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241196222) · [History check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241349481)

* **DCLM** missed 28k, 32k, 36k, 40k, 44k, 46k, 48k, 56k, 60k.
* **FineWeb-Edu** missed 28k, 52k, 56k.
* **HPLT 2.0** missed 42k, 70k.

These tags have no model weights in the public inventory or its checked history. All comparisons use observed values. No missing checkpoint or fit was imputed.

## Measurement protocol

WeightWatcher 0.9.5 at [1bdc370](https://github.com/CalculatedContent/WeightWatcher/tree/1bdc370e446a772f0c77f62ea8905817bab9ccc9) used one full CPU spectrum per matrix for both estimators and separate seeded shuffled spectra for correlation traps. Every checkpoint has 22 transformer blocks, seven projection matrices per block and one tied token matrix counted once. Trap counts repeat on the two estimator rows and count once in total.

The local adapter loads safetensors. The audit checks weight hashes, tensor identities, tokenizer, input and label digests, matrix inventory and both estimator rows. It recomputes test loss from the 64 disjoint windows of 256 targets and exponentiates that loss to recover perplexity. Model performance on other text can differ. The plan records a learning rate of 0.004 for Pile, SlimPajama, FineWeb-Edu, Nemotron-CC-HQ, HPLT 2.0, CommonCorpus. The plan records a learning rate of 0.006 for C4, DCLM. Each training dataset has one trajectory, so training recipe and dataset effects may overlap.

Gram effective rank is exp(−Σ p log p), with p proportional to squared singular values. The averages use valid fits only. The means tables also contain arithmetic means, counts, quartiles and estimates restricted to matrix identities with valid fits at every plotted step for the corresponding estimator.

[Source records](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/f5cd3c33a249acf25d17954bd0989a1305d234ec/ww_standard/opensci_400m/52241503237-1/collection) · [Measurement receipts](results/provenance.json) · [Result checksums](results/SHA256SUMS) · [Audit code](audit.py) · [Plotting code](figures.py)

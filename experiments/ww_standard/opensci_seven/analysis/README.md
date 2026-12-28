# What changes during training across eight Open-Sci 130M runs?

[Original experiment](../README.md) · [Trajectory plots](../results/comparison_Slope_MP.jpg) · [MLE plots](../results/comparison_MLE.jpg) · [Measured inputs](../results/) · [Query breakdown](tables/queries.csv)

**At release, the average Slope-MP query exponent is close to 2 for all eight runs. That is a much stronger result about the state of training than about the relative performance of the eight models.** The relationship depends on the estimator, the training phase and the weight type.

The eight runs include seven reference datasets and the multilingual CommonCorpus comparison, each at the nominal 300B token budget. They share a 22-block architecture and the same 16,384 WikiText-2 test targets. We use one run per dataset and one model size. These observations cannot establish causality or scaling behavior. All reported correlations are descriptive. Nearby checkpoints, blocks and related training datasets are dependent.

## Time and dataset answer different questions

[Open-Sci's original schedule](https://arxiv.org/pdf/2509.09009v1) in Table 4 specifies 25,000 warmup steps and 14,532 cooldown steps in a 72,661-step recipe. This implies a nominal transition near step 58,129. We did not directly recover the optimizer state or the executed learning rate at each step. C4 and DCLM configuration paths indicate a higher peak rate of 0.006 than the other six runs at 0.004.

| Pretraining data | Final PPL | Final Q α | Final K α | Stable ρ | Cooling ρ | Q α change | PPL change |
|---|---:|---:|---:|---:|---:|---:|---:|
| SlimPajama | 37.16 | 2.027 | 2.323 | +0.31 | +0.96 | -0.104 | -14.1% |
| DCLM | 38.32 | 2.054 | 2.357 | -0.48 | +0.89 | -0.138 | -15.5% |
| Pile | 38.64 | 1.983 | 2.318 | -0.04 | +0.96 | -0.123 | -15.0% |
| HPLT 2.0 | 40.52 | 2.033 | 2.366 | +0.16 | +1.00 | -0.137 | -11.0% |
| Nemotron-CC-HQ | 42.11 | 2.033 | 2.368 | +0.36 | +1.00 | -0.103 | -14.2% |
| FineWeb-Edu | 44.65 | 2.059 | 2.385 | -0.43 | +0.89 | -0.118 | -17.4% |
| C4 | 45.87 | 2.042 | 2.414 | -0.43 | +1.00 | -0.134 | -13.1% |
| CommonCorpus | 63.37 | 1.991 | 2.289 | -0.47 | +0.96 | -0.120 | -14.8% |

The table uses direct Gram effective-rank-weighted Slope-MP averages. Spearman ρ is computed separately for each series of mean query α and PPL at 28k–58k (16 saves) and 60k–72k (seven saves). Changes cover the last pre-cooldown save at 58k to 72k. The separate releases had the lowest measured PPL for all eight runs.

* **Within runs**, the median query correlation moved from −0.23 in the stable phase to +0.96 in cooldown. From 44k to 58k, weighted query α rose 0.008 on average and mean percentage PPL change was −2.4%. From 58k to 72k, α fell 0.122 and the mean PPL change was −14.4%. Each interval spans 14,000 steps.
* **Across runs**, the median Q correlation with PPL at the same training step was only +0.024 over 23 common saves. At release it was +0.12. Pile and CommonCorpus ended with Q α 1.983 and 1.991, respectively, with PPL 38.64 and 63.37. The PPL ordering at 28k was already identical to the release ordering, though the closest models traded places in between. A few hundredths of a PPL point should not be treated as a reliable ranking.
* **Beyond the common schedule**, removing both run and step means and restoring the grand mean separately for Q α and loss gives a residual Pearson correlation of −0.135. Across runs, the rank correlation between the signed changes in Q α and test loss from 58k to 72k was −0.071. The size of the spectral change does little to order the performance gains.

Of the variance in the balanced 8 × 23 panel, common step effects account for 54.3% of weighted Q α and 9.3% of test loss. Differences in mean levels between runs account for 41.8% of Q α and 90.0% of loss. Dropping CommonCorpus changes the loss fractions to 31.5% and 66.3%. These are descriptive partitions of this panel, including any differences in the training recipe.

## A center near 2 and a persistent depth profile

At release, 88 Slope-MP query estimates fell below 2 and 88 above it. Their arithmetic mean was 2.003 and median 2.0002. The average of eight rank-weighted Q means was 2.028. Only 58 of the 176 estimates fell between 1.9 and 2.1. No one matrix contributed more than 6.2% of its run's Q weight.

Every run had a weighted query mean above 2 in blocks 0–10 and below 2 in blocks 11–21. The two averages over runs were 2.140 and 1.905. Between 58k and 72k, 171 of 176 query exponents decreased. All 45 already below 2 moved further down, from 1.918 to 1.754 on average. The unweighted standard deviation across queries rose from 0.177 to 0.204. This is evidence for a shift of a broad distribution, with a clear counterexample to a layer-by-layer attraction to 2 over this interval.

The query effect persists with equal matrix weights (−0.128). For weights normalized within each run and each save, the exact change in weighted α is the sum of midpoint weights times changes in α, plus midpoint α values times changes in shares. The mean terms were −0.126 and +0.004. Weight changes attenuated the drop.

**An independent check on spectral concentration.** Normalize the squared singular values to fractions p and compute Gram effective rank as exp(−Σ p log p). It is invariant to uniform rescaling of a matrix and uses no fitted tail cutoff. Query rank fell from 169.94 to 158.28, decreasing in 174 of 176 individual matrices during 58k–72k and 86 in the preceding equal interval. Mean rank fell at every step in all eight runs in the later window. The average relative change was −6.86% for Q, −2.38% for K, +0.06% for V and +0.43% for the attention output. In the earlier interval 4k–24k, the seven available runs showed falling Q α with increasing rank. A smaller exponent can accompany distinct changes in the rest of the spectrum.

## Why the choice of estimator matters

Both fits used each matrix's same full CPU spectrum. MLE had a higher fitted lower cutoff than the [Slope-MP onset](https://github.com/CalculatedContent/WeightWatcher/blob/1bdc370e446a772f0c77f62ea8905817bab9ccc9/weightwatcher/WW_sharp_mp.py) for all 176 release queries. MLE gave a higher exponent in 175. These boundaries play different roles in the two estimators. The Spearman correlation between the log ratio of the cutoffs and MLE minus Slope-MP α was +0.931. Neither measure is independent of the fitted data.

On the HPLT 2.0 query at zero-based block 18, at 62k, 64k and 66k the MLE α sequence is 2.167, 4.186, 2.117. Its lower cutoff went from 17.14 to 107.64 and back to 13.09. Slope-MP α was 1.988, 1.997 and 1.999. Effective rank and test PPL kept decreasing. Of 56 adjacent MLE jumps exceeding one α unit across 3,872 valid query pairs, 55 coincided with a more than twofold change in the ratio of cutoff to largest eigenvalue. Slope-MP had zero such jumps over 3,870 valid pairs. A common fixed spectral range would test the cutoff explanation. Smoothness by itself does not establish estimator accuracy.

The key correlation at release was +0.26 across all eight runs. Among the seven reference datasets, excluding the multilingual comparison, it was +0.89. Removing any other single dataset instead gives +0.14 to +0.25. The seven-run correlation reverses to −0.50 with MLE. Both Slope-MP Q and K reach +0.90 on the five reference runs with a reported rate of 0.004. These small subset checks are exploratory. Test them on fresh runs with a fixed inclusion rule before using α for dataset selection.

## Coverage and the whole model

The 284 sets of weights contain 44,020 unique matrix observations. All MLE fits and 40,992 Slope-MP fits passed. The only Slope-MP K gaps were HPLT block 9 and FineWeb-Edu block 4 at 2k. C4 Q block 17 at 68k was the only Q gap. Means exclude failed fits. Restricting Q to the same identities for all 23 shared steps preserves positive correlations for all eight runs. No failure was imputed.

Across the full available trajectory after the first numbered save, whole-model α and test PPL correlate negatively in every run under both estimators. At release, queries account for 8.1% of valid Slope-MP weight and the three MLP projections for 56.2%. Excluding the tied vocabulary matrix moves each final mean by less than 0.005. The all-weight mean is sensitive to changes in fit coverage. On SlimPajama, restricting to the 89 continuously fitted matrices changes ρ from −0.46 to +0.52 over the matched interval. That restriction itself selects a different sample of matrices. MLE has full coverage and still shows the opposite sign to the proposed simple relation over the full trajectories.

At release, 85 of 1,240 Slope-MP fits were missing and 76 more hit the 6.5 upper bound within 0.00001. All were outside K and Q. Out of 47 correlation traps, 39 were in MLP layers and three in FineWeb-Edu Q block 0. No key had a release trap. Counts are taken once per matrix.

## Mechanisms worth testing

1. **Cooling.** The [Open-Sci team](https://laion.ai/blog/open-sci-ref-001/) reported performance acceleration during the final 20% of training. [Wen et al.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html) relate a loss drop to smaller oscillations when the learning rate falls. We hypothesize that persistent query directions then carry a larger share of spectral energy. Branch from the same state with identical optimizer state, token order and batch size. Move cooldown earlier or later and include a constant-rate control. Check if the rank and exponent shift follows the schedule.
2. **Query specialization.** Later queries may specialize in a narrower set of retrieval directions, while keys can serve many different queries. With [per-head QK normalization](../../opensci.py), measure normalized activation spectra and attention scores on paired inputs. A causal test would perturb matched singular directions in early and late blocks and measure the loss response.
3. **Domain alignment.** [SlimPajama includes Wikipedia](https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama), the source domain of [WikiText](https://huggingface.co/datasets/Salesforce/wikitext). CommonCorpus is a multilingual raw pool. Equal token budgets need not give equal exposure to English reference text. The publisher’s broader suite favored Nemotron-CC-HQ and DCLM. Test on independent domains and on multilingual data, checking for overlap. No document overlap was measured here.

## Reproduction

From this directory, with Python 3.12 and numpy 2.3.5, pandas 2.2.3 and scipy 1.17.0, run the following commands.

```bash
python study.py
python diagnostics.py
```

The scripts read the [existing score and matrix tables](../results/) after checking their SHA-256 hashes. The exploratory summary tables are in [tables](tables). The scripts also generate the full trajectory, layer snapshots and jump records locally. A first save at 2k for seven datasets and 24k for CommonCorpus is excluded from training plots and trajectory correlations. CommonCorpus has no weights at 26k. Final releases are analyzed separately. The original [measurements](../README.md) preserve all saved checkpoints. To rebuild the eight-page analysis run `python report.py` after both scripts with matplotlib, reportlab, PyMuPDF and Pillow installed. For matching typography point INTER_DIR to the Inter regular and bold TTF directory. All calculations run locally with no model downloads.

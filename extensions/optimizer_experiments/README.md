# RG optimizer experiments on MNIST, Fashion-MNIST and Shakespeare

Open **RG_Optimizer_Extension.pdf** for the ten-page review. It preserves the manuscript's numbering, so the appendix follows page 33 on page 39. Open **main.pdf** for the integrated 41-page paper. Section 7 starts on page 25, Shakespeare starts on page 33, and Appendix B gives the reproduction instructions. Figure 19 plots Shakespeare SGDM test perplexity against the confidence-weighted relative-tail mean α. Its five-seed minimum is 5.400 ± 0.030 at 33,000 updates, where α is 1.967 ± 0.036. By 100,000 updates, test perplexity reaches 5.805 ± 0.029. The ± values give one standard error across seeds. The full paper includes the existing WW-PGD section after the insert.

## Build the paper

Open `main.tex` as the root document in Overleaf or use a standard TeX Live installation with pdfLaTeX. Keep `figures/` and `optimizer_images/` beside the source. Run the following command twice or use `latexmk -pdf main.tex`.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

For the ten-page review, use `RG_Optimizer_Extension.tex` as the root file and compile twice. It contains the full insert and appendix text in one file and uses the five PDFs in `optimizer_images/`. Its citation numbers and page counters match this version of the host manuscript.

## Insert into the parent paper

Copy `optimizer_experiments.tex`, `shakespeare_experiments.tex`, `optimizer_appendix.tex` and `optimizer_images/` beside the parent manuscript. The attached parent version already has the two required input lines shown below. The first includes Shakespeare at the end of the optimizer comparisons. The second belongs in the appendices before the bibliography.

```tex
\input{optimizer_experiments}
\input{optimizer_appendix}
```

The equation label `eq:rgopt:126` points to the displayed Eq. (127) in this version. Section 5.8.1 derives an equal-weight product of band gains. Section 7.3 explains the empirical weighting used to compare fitted exponents. The empirical rule uses `(k/N)/(D_KS+0.02)` for each layer, forms one model average within each seed and checkpoint, then gives each seed equal weight. The abstract and the adjacent WW-PGD text identify model averages and layer measurements separately.

## Reproduce the data and figures

The full source ZIP contains `reproduction/`. Its README covers the inputs, environments and original training folders. With Python 3.12, run the following commands from `reproduction/`. This CPU replay needs no training.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The experiment folder on GitHub carries the same replay, data tables, plots and README. Each study folder contains its own provenance and results. The `selection/` folder reproduces the comparison that chose the relative-tail rule. The `confidence/` folder reproduces the image-score audit. The `shakespeare/` folder includes separate AdamW pilot plots and the earlier validation and layer views. To reproduce Figure 19, exponentiate each SGDM seed’s test cross-entropy, then calculate the mean and standard error across the five seeds at each update. To reproduce the table in Section 7.8, apply the same calculation to each seed’s sampled training and full validation scores. The single-run legacy Muon panel uses the archived image. Its notebook supplies individual layer measurements and cannot supply a between-seed error bar or the relative-tail model mean.

- [Reproduction code, fitted data and results](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/experiments/relative_tail_paper)
- [Manuscript source and figures](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/extensions/optimizer_experiments)

## Reproduce the 100,000-update Shakespeare AdamW comparison

The ZIP contains the long-run data and replay in `reproduction/shakespeare_long_adamw/`. The experiment repository includes the same files under `experiments/relative_tail_paper/shakespeare_long_adamw/`. The continuations resume the original five seeds per optimizer at 20,000 updates. The separate pilot plots use seven exact replays and three same-seed numerical reproductions. Both optimizers retain the base rate of 0.0001 and zero weight decay. On all 16 attention and feedforward weight matrices, modified AdamW keeps the AdamW direction and takes the step length that SGD with momentum 0.9 would take on the same gradients, with a reference rate of 0.04. Embeddings, biases and normalization parameters use AdamW. The fixed-budget comparison subtracts native from modified test perplexity within each seed and uses four degrees of freedom for its two-sided 95% Student t interval.

At 100,000 updates the mean exponents are 2.883 (native) and 2.943 (modified). Selecting the lowest validation perplexity within each seed gives test perplexities of 5.042 and 5.092, with mean exponents of 2.458 and 2.507, respectively.

- [Original observations at 2,000 updates](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/sgdm_reference.csv)
- [Per-seed continuation data](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/seed_trajectories.csv)
- [Endpoint and validation-selected means](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/selection_summary.csv)
- [Minima of the 20,000–100,000-update mean curves](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/common_window_mean_curve_minima.csv)
- [Paired comparison table](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/paired_modified_minus_native_summary.csv)
- [Native AdamW figure](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/native_test_vs_relative_alpha.pdf)
- [Modified AdamW figure](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/modified_test_vs_relative_alpha.pdf)
- [CPU analysis command and checkpoint-selection rules](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/ANALYSIS.md)

## Check the Shakespeare layer fits

Table 8 in Section 7.8 reports the relative-tail mean and one standard error across five seeds at each optimizer’s minimum mean test perplexity within 20,000–100,000 updates. It compares the original fits with two Fix-Fingers reconstructions. One tests only layers whose raw exponent exceeds six. The other tests every layer. SGDM gives the mean closest to two with either of the first two rules. Modified AdamW does so when every layer is eligible. Both AdamW minima occur at the first recorded step in this window. Appendix B explains the acceptance rule and how to reproduce the table. The [checkpoint and lower-cutoff checks](https://github.com/CalculatedContent/rg_optimizers/blob/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/why_modified_20k/README.md) reproduce the 21,000-update estimate and the restored-spectrum comparison. The ZIP includes these files in `reproduction/shakespeare_clip_xmax6/trajectories/why_modified_20k/`.

To repeat the check on a CPU, open `reproduction/shakespeare_clip_xmax6/` in the ZIP. Run the commands below from that folder in a Python 3.12 environment. The last command identifies which modified AdamW matrices received an accepted correction despite an original exponent below six. Its before and after columns average the same affected seeds.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python summarize_modified_layers.py
```

The fitted data include all 18 matrices from each of five seeds per optimizer. The first block's MLP input changed in all five modified AdamW runs. Its mean exponent fell from 5.06 to 1.33. Removing the top two or three eigenvalues shifted the fitted region from 13.8 eigenvalues on average to all 125 or 126 that remained. The KS distance increased on the new support in each of the 30 affected fits with an original exponent below six. The 11-matrix table lists the affected seed IDs, both exponents and both KS distances.

- [Clipping study, full spectra and settings](https://github.com/CalculatedContent/rg_optimizers/tree/f0a39ae2fb4a593968e0d2a97561c155bf94d673/experiments/relative_tail_paper/shakespeare_clip_xmax6)
- [Modified AdamW layers with accepted corrections below six](https://github.com/CalculatedContent/rg_optimizers/blob/paper/relative-tail-extension/experiments/relative_tail_paper/shakespeare_clip_xmax6/results/modified_below6_by_layer.csv)

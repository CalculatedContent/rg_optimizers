# RG optimizer experiments on MNIST, Fashion-MNIST and Shakespeare

Open **RG_Optimizer_Extension.pdf** for the ten-page review. It preserves the manuscript's numbering, so the appendix follows page 33 on page 39. Open **main.pdf** for the integrated 41-page paper. Section 7 starts on page 25, Shakespeare starts on page 33, and Appendix B gives the reproduction instructions. Figure 19 plots Shakespeare SGDM test perplexity against the confidence-weighted relative-tail mean α. Its five-seed minimum is 5.400 ± 0.030 at 33,000 updates, where α is 1.967 ± 0.036. By 100,000 updates, test perplexity reaches 5.805 ± 0.029. All uncertainties give one standard error across seeds. The full paper includes the existing WW-PGD section after the insert.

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

The full source ZIP contains `reproduction/`. Its README covers the inputs, environments and original training folders. With Python 3.12, run the following commands from `reproduction/`. This CPU replay needs no training. With dependencies installed it took about 12 seconds in our environment.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The experiment folder on GitHub carries the same replay, data tables, plots and README. Each study folder contains its own provenance and results. The `selection/` folder reproduces the comparison that chose the relative-tail rule. The `confidence/` folder reproduces the image-score audit. The `shakespeare/` folder includes separate AdamW pilot plots and the earlier validation and layer views. To reproduce Figure 19, exponentiate each SGDM seed’s test cross-entropy, then calculate the mean and standard error across the five seeds at each update. To reproduce the table in Section 7.8, apply the same calculation to each seed’s sampled training and full validation scores. The single-run legacy Muon panel uses the archived image. Its notebook supplies individual layer measurements and cannot supply a between-seed error bar or the relative-tail model mean.

- [Reproduction code, fitted data and results](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/experiments/relative_tail_paper)
- [Manuscript source and figures](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/extensions/optimizer_experiments)

# Rebuild the v9-format figures from the fitted data

Each modeled checkpoint uses the normalized layer weights (k/N)/(D + 0.02). Here k is the retained tail count, N is the full number of eigenvalues of the layer, and D is the fitted Kolmogorov–Smirnov distance. We first average over layers in one checkpoint. When we report a seed mean, we give each complete checkpoint at that setting one vote. The Muon notebook recorded layer exponents without the required tail counts and distances. Its displayed averages remain explicitly unweighted.

From the paper bundle, run the following in the reproduction directory. The plotting inputs are included. With the Python dependencies already installed, the figures and tables can be rebuilt on a CPU without downloading a checkpoint or training a model.

```sh
python -m pip install -r requirements.txt
python rebuild.py --paper ..
```

For the standalone copy of this experiment folder in GitHub, omit `--paper ..` to generate the paper outputs locally. [MLP fits, plot conventions and results](mlp/README.md) · [Numerical checks against the original rule](numbers/README.md) · [Shakespeare source data and fitting rules](reproduce_shakespeare/README.md)

## MLP

The records cover 1,170 checkpoints and 3,510 fitted layers. Figure 15 shows the 1,153 noncollapsed checkpoints. Its filled dots show individual observations. The open points and whiskers show means and one seed standard error at matched settings. The green triangles identify individual best-accuracy checkpoints. Reweighting preserved the identities of all six triangles. Figure 16 uses individual layer exponents and retained ranks. Figures 17 and 18 show published Muon layer results. These three plates use the original v9 graphics. In Figure 16 two panel headings now read “Corrected AdamW.” The original figure plates, source code and inputs are archived in the [optimizer paper experiment collection](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified). The [confidence audit](confidence/README.md) uses the original test predictions.

The [archived validation screen](selection/README.md) records the comparison of 12 candidate weighting rules. The same experiments informed this choice.

## Shakespeare

The SGDM trajectory uses untrimmed fits. The step-length-corrected AdamW trajectory tests a Fix-Fingers refit for every matrix before applying the same relative-tail rule. In the archived records, `modified` denotes corrected AdamW and `native` denotes standard AdamW. The three-rule table applies each rule to each optimizer. The saved per-seed records reproduce the reported means and standard errors. The input files distinguish measured checkpoints from the full grid of held-out performance measurements. [Optimizer comparisons and spectra](https://github.com/CalculatedContent/rg_optimizers/tree/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories) · [Complete spectra, cutoff analysis and seed-specific replay study](https://github.com/CalculatedContent/rg_optimizers/tree/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/why_modified_20k)

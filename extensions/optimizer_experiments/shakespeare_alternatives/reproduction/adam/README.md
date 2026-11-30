# Tiny Shakespeare AdamW comparison

Each panel shows one optimizer at the same five archived checkpoints, 20k through 100k updates at 20k intervals. The raw and refitted curves use exactly the same trained states. The held-out test perplexity for a seed is the exponential of its mean test cross-entropy in nats per character. Each fitted matrix receives weight `(k/N)/(D+0.02)`. Fix-Fingers can revise the tail exponent, its retained size and the KS distance. The sum of weighted exponents divided by the sum of weights gives that seed's model estimate. Coordinates show the mean across five seeds. Error bars show one sample standard error on both axes.

To regenerate the PDF and plot-ready means, install NumPy, pandas and Matplotlib, keep the script beside `adamw_checkpoint_seeds.csv`, then run

```sh
python plot_adamw.py
```

`adamw_checkpoint_seeds.csv` includes both original (`off`) and all-matrices-eligible (`strict_six`) estimates for the five paired seeds at each checkpoint. The optimizer IDs `native` and `modified` stand for standard and step-length-corrected AdamW. To recreate that file, download the [archived per-seed coordinates](https://github.com/CalculatedContent/rg_optimizers/blob/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/seed_curves.csv) and pass its path with `--source`. The [underlying spectra, refit code and controls](https://github.com/CalculatedContent/rg_optimizers/tree/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories) reproduce the per-matrix inputs.

The [full held-out evaluation series](https://github.com/CalculatedContent/rg_optimizers/blob/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_long_adamw/results/seed_trajectories.csv) has 161 observations per seed and optimizer from 20k through 100k at 500-update intervals. That series locates each optimizer's minimum mean test perplexity in the window at 20k. Filled markers identify that checkpoint on both fitting rules.

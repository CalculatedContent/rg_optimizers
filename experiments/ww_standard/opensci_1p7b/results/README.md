# Open-Sci 1.7B trajectories

296 of 296 pinned checkpoints passed the audit. Each scored 16,384 WikiText-2 test targets before both WeightWatcher 0.9.5 fits on 169 matrices. See [coverage gaps](gaps.csv) for absent releases or measurements.

[Scores](scores.csv) · [Releases](ladder_releases.csv) · [Averages and fit counts](means.csv) · [Late correlations](late_correlations.csv) · [All figures](averages/averages.pdf)

The figures use 1 + Σw / Σ[w/(α−1)] with w = k/N, where N is the larger dimension. Release K, Q and K+Q columns use Gram effective-rank weights. A successful fit requires a finite α above one. A missing ERG diagnostic is counted separately. The tied token matrix enters once.

Each run has its own Spearman correlations over available numbered steps from 60k through 72k. Fixed membership retains the same eligible matrices throughout this window, separately by estimator and method. Whiskers show sensitivity to removing one checkpoint. Missing values remain blank. Releases are excluded from training curves and correlations.

- [C4](c4/overview.jpg) · 37/37 pinned saves
- [CommonCorpus](commoncorpus/overview.jpg) · 37/37 pinned saves
- [DCLM](dclm/overview.jpg) · 37/37 pinned saves
- [FineWeb-Edu](fineweb-edu-1_4t/overview.jpg) · 37/37 pinned saves
- [HPLT 2.0](hplt-2_0/overview.jpg) · 37/37 pinned saves
- [Nemotron-CC-HQ](nemotron-hq/overview.jpg) · 37/37 pinned saves
- [Pile](pile/overview.jpg) · 37/37 pinned saves
- [SlimPajama](slimpajama/overview.jpg) · 37/37 pinned saves

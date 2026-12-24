# Pico mean α and Paloma perplexity

All 60 within-model Spearman correlations of mean α with perplexity are positive after initialization. Lower α can mean a larger deviation from 2. For Tiny queries, every Slope-MP mean has a negative correlation between absolute distance from 2 and perplexity. Checkpoints are serially dependent, and the trends are descriptive.

## All checkpoints

![Keys](K_all.png)
![Queries](Q_all.png)

## Training detail

[All trained keys](K_trained.png) · [All trained queries](Q_trained.png) · [Keys from 10k](K_late.png) · [Queries from 10k](Q_late.png)

## At each model’s lowest observed perplexity

| size | step | paloma | role | estimator | arithmetic | inverse_ks | tail_fraction | harmonic | rg_multiplicative |
|---|---|---|---|---|---|---|---|---|---|
| medium | 124000 | 30.0749 | K | mle | 3.0836 | 3.0362 | 2.3231 | 2.7434 | 2.9234 |
| medium | 124000 | 30.0749 | K | slope_mp | 2.7238 | 2.5311 | 2.4200 | 2.4431 | 2.5830 |
| medium | 124000 | 30.0749 | Q | mle | 2.7581 | 2.6597 | 2.4440 | 2.6117 | 2.6821 |
| medium | 124000 | 30.0749 | Q | slope_mp | 2.1171 | 2.0506 | 2.0878 | 2.0852 | 2.1011 |
| small | 125000 | 42.2434 | K | mle | 3.1494 | 3.1162 | 2.6171 | 2.9213 | 3.0422 |
| small | 125000 | 42.2434 | K | slope_mp | 2.5304 | 2.5756 | 2.4077 | 2.4242 | 2.4745 |
| small | 125000 | 42.2434 | Q | mle | 2.3712 | 2.4464 | 2.2026 | 2.2990 | 2.3354 |
| small | 125000 | 42.2434 | Q | slope_mp | 1.9958 | 1.9813 | 1.9428 | 1.9578 | 1.9770 |
| tiny | 126000 | 135.9768 | K | mle | 2.2516 | 2.2329 | 2.1408 | 2.1841 | 2.2189 |
| tiny | 126000 | 135.9768 | K | slope_mp | 2.2054 | 2.2260 | 2.2093 | 2.1720 | 2.1888 |
| tiny | 126000 | 135.9768 | Q | mle | 2.0342 | 2.0410 | 1.9320 | 1.9877 | 2.0113 |
| tiny | 126000 | 135.9768 | Q | slope_mp | 1.8260 | 1.7978 | 1.7882 | 1.8027 | 1.8147 |

## Spearman correlation between mean α and perplexity after initialization

| size | role | estimator | arithmetic | inverse_ks | tail_fraction | harmonic | rg_multiplicative |
|---|---|---|---|---|---|---|---|
| medium | K | mle | 0.4319 | 0.6024 | 0.9719 | 0.9068 | 0.7505 |
| medium | K | slope_mp | 0.8330 | 0.8146 | 0.9650 | 0.9414 | 0.9148 |
| medium | Q | mle | 0.7373 | 0.8079 | 0.9312 | 0.9147 | 0.8865 |
| medium | Q | slope_mp | 0.9726 | 0.9903 | 0.9837 | 0.9851 | 0.9812 |
| small | K | mle | 0.2832 | 0.2263 | 0.6620 | 0.4657 | 0.3901 |
| small | K | slope_mp | 0.9533 | 0.9280 | 0.9820 | 0.9593 | 0.9625 |
| small | Q | mle | 0.8844 | 0.8958 | 0.9008 | 0.9217 | 0.9099 |
| small | Q | slope_mp | 0.9760 | 0.9746 | 0.9895 | 0.9841 | 0.9806 |
| tiny | K | mle | 0.5947 | 0.6865 | 0.5730 | 0.6103 | 0.6028 |
| tiny | K | slope_mp | 0.9603 | 0.9016 | 0.9701 | 0.9656 | 0.9644 |
| tiny | Q | mle | 0.8975 | 0.9236 | 0.8581 | 0.8906 | 0.8942 |
| tiny | Q | slope_mp | 0.9767 | 0.9747 | 0.9889 | 0.9814 | 0.9791 |

## Method and audit

Each mean is across the valid native blocks of one projection, model, revision and estimator. No clipping or pooling across K and Q. Arithmetic uses equal weights. Inverse KS uses normalized 1/D as a fit-quality proxy, without a tail factor. D is the native WeightWatcher distance, not a calibrated confidence probability. Tail fraction uses normalized k/N, where k is num_pl_spikes and N is the larger matrix dimension, constant within each group. Harmonic uses the reciprocal of the mean reciprocal. RG multiplicative uses exp(mean(log(α))).

All 382 weight saves are included. Each model has two saves at 50k with identical native α. Statistics use one primary save per step, giving 379 model-steps including three initializations. All 18,336 native records were checked for coverage and all valid input weights checked against the archived native metrics. Every mean was checked with an independent arithmetic expression. The original per-checkpoint Paloma scores are used directly.

Of 1,528 projection-estimator groups, 1,503 have all 12 fits, 23 have partial coverage, and two (Tiny K and Q at step 0 with Slope-MP) have no valid fit. Those two groups retain missing means. The all-step panels show the initial MLE and available Slope-MP estimates. Vertical and horizontal limits vary by panel.

- [averages.csv](averages.csv) has all five means, revision, valid count, missing blocks, and perplexity.
- [best.csv](best.csv) shows the 12 combinations at minimum perplexity.
- [layer_weights.csv.gz](layer_weights.csv.gz) includes normalized shares and fit inputs.
- [correlations.csv](correlations.csv) covers all steps, post-initialization, complete 12-fit post-initialization, and step 10,000 onward. Positive rho_distance means |mean α − 2| tends to shrink as perplexity falls.
- [Reproduction code](../../../../experiments/ww_pico/averages.py) reads the original [Pico archive](../).

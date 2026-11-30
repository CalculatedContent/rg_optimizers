# What finger clipping changes in the relative-tail average

The study pairs the raw and strict-six fits of the same matrix, training seed and checkpoint. It covers all 18 unique matrices in each of five seeds for each optimizer, using 10 SGDM snapshots and five snapshots per AdamW arm. The common grid runs from 20k to 100k in steps of 20k. The minimum perplexity in that window occurs at 33k for SGDM and 20k for native and modified AdamW. The 33k result uses validated replay spectra.

A crossing means the raw exponent was at least two and the accepted strict-six fit fell below two. Count records in layer_pairs.csv or use counts_by_seed_and_layer.csv. The newly admitted lower support equals the clipped retained count minus the original tail count plus the number removed at the top; the script checks that the new lower cutoff never increases. The new_fraction_med column gives the median fraction of the new fitted support drawn from below the old xmin. Range in decades is log10(xmax/xmin). Changed fits may choose a different support, so a larger KS distance does not establish a likelihood ratio between identical samples.

The model calculations normalize (k/N)/(D+0.02) inside each individual seed checkpoint. The raw_weights counterfactual replaces the individual exponents while holding raw weights fixed. Strict then uses both clipped exponents and the recomputed weights. Gate applies strict fits only to raw exponents above six and uses the raw fit for every other matrix. The change attributed to recomputing weights depends on keeping this order explicit. For cross-seed variation, model_stats.csv reports sample SD; the figure's whiskers report the corresponding SEM. temporal_by_seed.csv reports direct first differences and absolute midpoint interpolation residuals in each estimator's own series at the three interior checkpoints of the common coarse grid. They quantify coarse temporal smoothness, distinct from sensitivity of a layer fit to changing xmin.

Run from this directory with the paired archive:
    
    python crossing_analysis.py --fits /path/to/layer_fits.csv --output .
    python plot_mechanism.py .

# Does spectral curvature recur across seeds?

An isolated irregularity can distort a single matrix fit. A separate prediction question asks whether a curve learned on other training seeds also describes the held-out matrix better than a single slope. We studied 18 homologous matrices in each of five runs and repeated this question at fixed spectral ranks. This analysis uses the original spectra without finger clipping or KS-based cutoff selection.

For each matrix, we took the upper quarter, half or 90% of eligible eigenvalues. Each fraction specifies a common count across the five seeds. We divided all the retained eigenvalues by the smallest retained value, omitted that unit-valued anchor and took logarithms. This fixes a common rank range and removes overall scale. We fitted two models to the pooled log ratios from four seeds. A single-slope Pareto density for the eigenvalues corresponds to an exponential distribution for these log ratios. The second model uses a continuous survival function and two exponential rates joined at one breakpoint. The training observations alone determine both rates and the breakpoint. We choose among 23 training-only quantiles between 35% and 90% by maximizing the fitted log score. We measure mean log density on the omitted seed, then repeat for each held-out seed. Positive score difference favors the two-rate model. We use these scores descriptively, since eigenvalues in one matrix can be dependent.

The upper-half result recurs in every modified AdamW matrix. At 20k, the two-rate model had higher predictive scores for all 18 layers in each of their five held-out seeds. The same result held at 40k, 60k, 80k, and 100k. For SGDM at 33k the model had higher mean predictive scores for 17 of 18 layers and improved every held-out seed in 16 of the layers. Native AdamW also improved in 18 of 18 layers across every seed at 20k. These are observations of repeatable curvature over the measured rank ranges. The procedure does not identify a two-power-law asymptotic distribution, measure the importance of an individual eigenvalue for prediction, or declare the trained weights defective.

```sh
python heldout_shape.py --source ../.. --output /tmp/shape_test
```

[Scores by layer and held-out seed](shape_by_layer_seed.csv) · [Layer means](shape_by_layer.csv) · [Results at all three prespecified rank fractions](shape_summary.csv)

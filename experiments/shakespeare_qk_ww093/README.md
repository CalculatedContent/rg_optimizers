# Shakespeare query–key spectra in WeightWatcher 0.9.3

The workflow in `.github/workflows/shakespeare-qk-ww093.yml` reads the archived AdamW checkpoints on one standard CPU runner. It ranks the native 100k experiment's five seeds by their best validation perplexities. It selects seed 1340 at step 24,000 from `progress.best_state` and checks step 19,500 from the earlier run as a sensitivity analysis. Both steps follow the same training trajectory. The workflow verifies both archives and the two weight digests.

For each of the four blocks, split the packed PyTorch projection along rows into Q, K, V, then into four heads with 32 rows each. For every head compute M = Qᵀ K, a 128 × 128 matrix. A probe checks X M Xᵀ / √32 against the scores computed from the original packed projection. The full product is the sum of four such matrices. Use this sum only for comparison because softmax is applied separately in each head.

## Measurement

- Analyze the eigenvalues of Mᵀ M by float64 SVD. The score-scaled spectrum divides those eigenvalues by 32. Keep all modes in the CSV and flag the 96 forced zeros per head. Normalize the density over positive modes, pooling only for display.
- Call WeightWatcher 0.9.3 fit_powerlaw on each unscaled spectrum using WWFit and Slope_MP with their own cutoffs. Record eligible counts, fit status, tail size, onset and KS. Head tails can be very small. Treat alpha as descriptive.
- Compare M to Qᵀ R K with 999 independent Haar orthogonal rotations per head and block, reusing the draws at both steps. Each rotation preserves the separate Q and K singular spectra and input Gram matrices. Divide energy by the analytic null mean, the product of squared Frobenius norms divided by 32. Use add-one one-sided Monte Carlo p-values. Refit the first 64 controls per head and sum at the selected step.
- This experiment measures score operators. It does not evaluate prompt activations, KV compression, downstream loss or causality.

## Output

Download the Shakespeare-QK-WW093 artifact for the PDF and plots, all 40 products in Shakespeare_QK.csv, all 120 matrix fits in fits.csv, all 9,216 modes in Shakespeare_QK_spectra.csv, operator arrays, controls, identity checks, versions and checkpoint provenance. Block and head indices start at zero.

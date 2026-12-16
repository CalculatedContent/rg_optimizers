# Modern-29M validation case study (Appendix M)

From experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42 with Python 3.12 run

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8
    python case/replay.py results/step-00043452
    python case/plots.py case

The paper bundle instead uses python analysis/case/replay.py and python analysis/case/plots.py from the LaTeX root. The paper includes case.tex with the macros in paper.tex. The replay overwrites results.csv and profile.csv. The plots use generated CSVs. The GitHub workflow modern29m-case.yml saves all outputs as modern29m-case.

## Inputs and interpretation

Commit 828c3bb5c0c876b88aced93019ec807213276300 contains the validation archive. We use spectra.npz, layers.csv, refits.csv.gz and SHA256SUMS. The two examples were selected to illustrate disagreements in one seed. Block indices start at zero. The replay verifies paired draw hashes and recalculates the conditional tail KS excluding the cutoff itself, exceedance counts, failure bounds and fitted CDF errors. No weights are trained and no new bootstrap samples are drawn.

Results.csv (lowercase filename) contains archived estimates and recomputed diagnostics. Each matrix CSV gives bin edges and densities. The corresponding _cdf.csv gives every measured eigenvalue and midpoint empirical and predicted cumulative fractions. A zero predicted bin is omitted on logarithmic axes. The red line is the MLE density weighted by the selected fraction.

Profile.csv (lowercase filename) reports separate local optimizations within the Silverstein family. Fraction is the population tail mass. Exponentiate log_relative_scale and multiply by the observed median to recover bulk scale. Multiply that scale by exp(log_ratio) to recover the population onset. Numerical libraries can change the last digits. This sensitivity check uses the same observed data for fitting and scoring. The key favors the low candidate within that family while the MLP favors the steep candidates. Neither comparison identifies ground truth.

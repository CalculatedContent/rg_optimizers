# Original MNIST AdamW and Muon trajectories

## What this figure shows

The top row follows train and test accuracy and three individual layer exponents for the first 20 epochs. The bottom row follows the same observables for the 500-epoch Muon run. Each plotted curve traces one run. The figure has no across-seed error estimate. Muon’s FC1 exponent uses WeightWatcher's `fix_fingers="clip_xmax"` fit when available. The run selected seed 1337, widths 784–512–256–10, GELU hidden activations, and Muon for the three weight matrices. AdamW updated the biases in the Muon run.

The absolute or relative tail weight does not enter any panel. The original notebook records the layer exponents but omits per-layer fitted tail counts and marginal Kolmogorov–Smirnov distances from its epoch table. It also omits the observed per-layer spectrum counts. The columns `intra_dist_12` and `intra_dist_23` refer to adjacent-layer distances and have a different meaning. The data cannot supply a relative-fraction, confidence-weighted model exponent. Do not treat the spread of the three layer exponents as uncertainty across seeds.

## Reproduction

Run `python figure17_muon.py` with NumPy, Pillow and Matplotlib installed. The script verifies the SHA-256 digest of the supplied original image and writes the print PDF and preview PNG to `figures/`. It keeps the archived curves and adds a sample-size line. Use `--refresh` to fetch both pinned sources and rebuild the compact numeric audit table, or `--notebook PATH` to rebuild that table offline from the same notebook.

The original four-panel PNG matches the submitted v9 figure byte for byte. The PDF embeds the full-resolution raster (3761 × 2991 source pixels). The compact table contains all eleven unique optimizer/epoch records printed in the notebook, at the published precision. Intermediate rows hidden by the pandas display are unavailable in these outputs. The original upper-right panel provides the 20-epoch AdamW trajectories. The final saved notebook cell instead uses one AdamW epoch and 500 Muon epochs. Set the former to 20 to run a fresh 20-epoch AdamW comparison; exact numerical replay of the published upper panels is not established. Running the plotting script reproduces the actual archived panels directly.

- [Archived four-panel PNG, pinned RG paper commit](https://github.com/CalculatedContent/rg_theory_paper_arxiv/blob/2d5e752c65188bf8a194163a01b76839b516252d/figures/figure9_mnist_optimizer_comparison_panelgrid.png)
- [Executed training and WeightWatcher notebook, pinned commit](https://github.com/CalculatedContent/WeightWatcher-Examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/AdamWvsMuon.ipynb)

## Suggested caption

The top row compares AdamW and Muon on MNIST for 20 epochs. The bottom row follows Muon for 500 epochs. The left panels show training and test accuracy. The right panels show the fitted exponent for each matrix. Muon’s FC1 fit clips upper-end outliers when the fit permits. Each curve follows a single run, so the data provide no across-seed error estimate.

## Suggested text

Muon’s test accuracy changed little while its layer exponents continued to fall. Between epochs 200 and 500, test accuracy moved from 99.23% to 99.22%. Over that interval, FC1 moved from 2.53 to 2.14, FC2 from 2.66 to 2.29 and FC3 from 2.02 to 1.95.

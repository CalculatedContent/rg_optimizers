# MNIST Muon experiments

These two experiments measure each fully connected layer separately. Their plotted layer exponents and gaps do not use a model-wide average. The historical notebooks do not supply the per-layer tail fractions and marginal-fit Kolmogorov–Smirnov distances needed to compute that average.

## Rebuild the figures

Use Python 3 with Matplotlib, NumPy, pandas and Pillow. From this directory run

```sh
python reproduce.py
```

The command writes two PDFs and two PNGs to `figures/`. It uses the included inputs and runs on a CPU without downloads or retraining. To verify the online inputs and rebuild the two CSVs, install lxml and run

```sh
python figure17_muon.py --refresh
python extract_muon30.py
python reproduce.py
```

Each extractor checks the SHA-256 digest of its pinned source before using the data.

## One-run comparison through 500 epochs

The four-panel figure follows individual training runs. The upper panels compare AdamW and Muon on MNIST over 20 epochs. The lower panels follow Muon to epoch 500. This network has hidden widths 512 and 256, uses GELU and applies Muon to the three weight matrices. Each curve follows one run, so these data cannot estimate variation across seeds.

The source below supplies the complete four-panel image. The local input preserves every original pixel. The plotting script places this image in a PDF and adds a sample-size label. Its companion CSV contains all 11 distinct numeric checkpoint rows printed by the executed comparison notebook. That notebook ran AdamW for one epoch and Muon for 500. It does not export the full raw trajectories used to draw the panel. The archived `intra_dist` fields compare adjacent weight matrices and cannot substitute for the marginal fit distances used in the paper's model average.

- [Original four-panel image](https://github.com/CalculatedContent/rg_theory_paper_arxiv/blob/2d5e752c65188bf8a194163a01b76839b516252d/figures/figure9_mnist_optimizer_comparison_panelgrid.png)
- [Executed notebook with checkpoint values](https://github.com/CalculatedContent/WeightWatcher-Examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/AdamWvsMuon.ipynb)
- [Companion AdamW notebook](https://github.com/CalculatedContent/WeightWatcher-Examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/MLP3-MNIST-AdamW.ipynb)
- [Companion Muon notebook](https://github.com/CalculatedContent/WeightWatcher-Examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/MLP3-MNIST-Muon.ipynb)

## Three-seed comparison through 30 epochs

This separate MNIST network uses two 512-unit ReLU hidden layers. Muon updates the hidden matrices and AdamW updates the output head. Three seeds (1337, 2027, 31415) share a fixed split. The saved notebook reports the mean, sample standard deviation, standard error, extrema and Student-t confidence limits for every layer and epoch. The input CSV contains all 186 published summary rows for the fitted exponent and ERG gap from epoch 0 through 30, at the notebook's displayed precision.

The figure shows the mean and one standard error across seeds for each layer. Ribbons span one standard error on either side of the mean. Capped bars show the same interval every five epochs. The dotted horizontal rules mark exponent 2 and gap 0. The CSV retains the extrema and confidence limits as separate fields. The notebook does not include raw per-seed tail diagnostics in its displayed summary table. The included extractor verifies that each group covers all 31 epochs and that every reported standard error agrees with the sample standard deviation divided by the square root of three.

- [Executed notebook and published summary](https://github.com/CalculatedContent/rg_optimizers/blob/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/baseline/notebooks/MNIST_MLP3_SGD_Momentum_Muon_Horizon_Optimized.out.ipynb)

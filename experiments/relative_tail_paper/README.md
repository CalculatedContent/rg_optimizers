# Relative tail weighting in the RG optimizer experiments

This release reproduces the MLP and Shakespeare figures in the [paper extension](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/extensions/optimizer_experiments). It includes the observations behind the plots, each study's analysis, and the rendered figures. The compact replay runs on a CPU. It uses the stored fits and evaluations, so it requires no training, model downloads, or GPU.

## Rebuild the figures

With Python 3.12, download the experiment folder and install the dependencies in a virtual environment. The following commands use a sparse checkout to download just this folder.

```sh
git clone --depth 1 --filter=blob:none --sparse --branch paper/relative-tail-extension https://github.com/CalculatedContent/rg_optimizers.git
cd rg_optimizers
git sparse-checkout set experiments/relative_tail_paper
cd experiments/relative_tail_paper
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The replay reads the included measurements and requires no network after dependency installation. The long AdamW step uses the SGDM seed table written by the preceding Shakespeare step.

The same Python commands work in a hosted coding session with the extracted experiment folder. Each study also has its own entry point. From the study folder, run `python reproduce.py` with the environment active. The study README files identify the input columns, measurement units, and the outputs.

## Compute the checkpoint average

For layer $i$, let $k_i$ count the fitted tail eigenvalues and $N_i$ denote the full eigenvalue count recorded for that layer's spectrum. Let $D_i$ denote the fitted tail's Kolmogorov–Smirnov distance. Compute $w_i=(k_i/N_i)/(D_i+0.02)$ and then $\bar\alpha=\sum_i w_i\alpha_i/\sum_i w_i$ over the eligible layer fits. Compute this average separately for each checkpoint and training seed. Only then summarize the runs. The study notes give the eligibility rule, seed count and interval construction for each figure.

The original screen compared twelve candidate rules across nine dataset–optimizer cells. It selected the relative tail fraction by its mean absolute distance from two at the lowest seed-mean validation loss. The same datasets informed the choice and therefore do not independently confirm it. [Selection data, code and the frozen decision](selection/)

## Check sensitivity to clipping

The [Shakespeare clipping study](shakespeare_clip_xmax6/) refits all 18 matrices at each optimizer’s observed minimum mean test perplexity in the 20k–100k window. It compares the original fit with WeightWatcher's public clipping setting and with a cap of six actual removals. The [modified AdamW layer table](shakespeare_clip_xmax6/results/modified_below6_by_layer.csv) lists the matrices and seeds that the six-removal rule clips even though their original exponents are below six. The [original study revision](https://github.com/CalculatedContent/rg_optimizers/tree/f0a39ae2fb4a593968e0d2a97561c155bf94d673/experiments/relative_tail_paper/shakespeare_clip_xmax6) preserves the archived comparison.

For this optional CPU replay, activate the Python 3.12 environment and run the following from the experiment folder. The clipping study lists its own [dependencies](shakespeare_clip_xmax6/requirements.txt).

```sh
(cd shakespeare_clip_xmax6 && python -m pip install -r requirements.txt && python reproduce.py && python plot.py && python summarize_modified_layers.py)
```

## Read the image-classifier results

At epoch 120, the matched central settings used five digit seeds, three original Fashion seeds, and two Fashion continuation seeds. The table gives the relative-tail exponent for batch 256 at the baseline learning rate. The underlying tables also report accuracy, cross-entropy, and seed uncertainty. [Central seed means](mlp/results/central_seed_means.csv)

| Dataset and schedule | SGD with momentum | AdamW | Modified AdamW |
| --- | ---: | ---: | ---: |
| MNIST | 2.179 | 2.215 | 2.275 |
| Fashion-MNIST, original | 1.941 | 2.283 | 2.362 |
| Fashion-MNIST, continuation | 2.149 | 2.057 | 2.355 |

## Read the Shakespeare result

Figure 19 plots the five-seed mean test perplexity against the relative-tail weighted mean α. Each seed contributes the exponential of its own mean test cross-entropy. Test perplexity reaches its lowest observed mean at 33,000 updates. At 32,500 and 33,500 updates the mean is 5.412 and 5.406, respectively. The uncertainties below give one standard error across seeds.

| Update | Relative-tail mean α | Test perplexity |
| ---: | ---: | ---: |
| 20,000 | 1.863 ± 0.017 | 5.442 ± 0.019 |
| 33,000 | 1.967 ± 0.036 | 5.400 ± 0.030 |
| 100,000 | 2.231 ± 0.031 | 5.805 ± 0.029 |

The native and modified AdamW pilot plots cover 20,000 updates. The [long AdamW comparison](shakespeare_long_adamw/) continues both optimizers from those checkpoints to 100,000 updates and reports the five paired seeds at a fixed training budget. Each optimizer has its own perplexity plot. The [original Shakespeare tables](shakespeare/results/) preserve the measured pilot and SGDM results.

## Find the source records

| Study | Local replay | Original records |
| --- | --- | --- |
| MNIST and Fashion-MNIST | [MLP](mlp/) | [Runs, fitted layers and checkpoint files](https://github.com/CalculatedContent/rg_optimizers/tree/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/experiments/adamw_modified) |
| MNIST and Fashion-MNIST confidence audits | [Epoch 60–120 replay](confidence/) | [Per-run counts and Fashion scores](https://github.com/CalculatedContent/rg_optimizers/tree/3c311af2a36cc11c324c3dd11a2c1931435c3178/experiments/adamw_modified/comparisons/rg_paper/inputs) |
| MNIST optimizer comparisons | [Muon](muon/) | [WeightWatcher notebooks](https://github.com/CalculatedContent/WeightWatcher-Examples/tree/098c7626261b0134ba1e2124744b92051fc0c4b4), [SGD and Muon horizon notebook](https://github.com/CalculatedContent/rg_optimizers/blob/46f8c4e50380a1c87e7f23280d6e14ff70cacefd/baseline/notebooks/MNIST_MLP3_SGD_Momentum_Muon_Horizon_Optimized.out.ipynb) |
| Shakespeare, SGD with momentum | [Shakespeare](shakespeare/) | [100,000-update study](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k) |
| Shakespeare, AdamW | [Shakespeare](shakespeare/) | [AdamW replay](https://github.com/CalculatedContent/rg_optimizers/tree/163980048ab7381e02b97a8620b25ddefa52b613/short_test_adamw_graft/experiments/2026-11-24_adamw_replay) |
| Shakespeare, modified AdamW | [Shakespeare](shakespeare/) | [Five-seed graft study](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds) |

The legacy Muon comparisons report individual layers. The 500-epoch figure preserves the archived panel and labels the single run per curve. The separate 30-epoch figure reports one standard error across three seeds. See the Muon README for the limits of the archived data.

The [original 1,170-checkpoint MLP catalog](https://github.com/CalculatedContent/rg_optimizers/blob/3c311af2a36cc11c324c3dd11a2c1931435c3178/experiments/adamw_modified/comparisons/rg_paper/optimizer_checkpoints.csv) records the published MLP selection and its original measurements.

The source directories document full training and checkpoint recovery. Full training costs depend on the study and extend beyond the CPU figure replay above.

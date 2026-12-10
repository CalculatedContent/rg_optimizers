# Spectral onset and attention compression

The [frozen comparison plan](PLAN.md) preceded the [three successful GitHub Actions jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48649522788). Those jobs cover the original WW selection, the empirical step corrections and the matched Q and K budgets in transfer.py. The MP search, 1,600-draw holdout, operator factorizations, compressed exports and numerical checks are subsequent local analyses. No weights were retrained.

## Main results

- 15 checkpoints contain 360 projection matrices, with five shared seed labels under three training conditions. In 76 projections the fourth-order MSD estimate was within 0.10 of 2. The two exact WW–ERG rank matches changed 124 and 258 test predictions when truncated individually. See [zero_gap.csv](zero_gap.csv).
- A sharp-onset search fitting three MP backgrounds greatly improves rank estimates in matched synthetic models. On 400 fresh sharp cases, only 183 passed the shape and stability checks. In those cases rank MAE fell from 36.67 to 1.56. The filter has smaller slope error on smooth population mixtures. Of 400 lognormal controls, 64 had filtered exponents within 0.10 of two. Do not infer a Pareto tail from the slope alone. See [holdout.csv](holdout.csv), [adaptive](adaptive/README.md) and [simulation comparison](synthetic/README.md).
- None of the five near-two MNIST FC1 layers passed the sharp-fit screen. Retain the existing WW and ERG reports alongside any experimental estimate. Every method in the trained comparison is a candidate compression rule, with no known true onset in these data.
- At 65,536 Q/K scalars the per-head score-product SVD reduced predictive KL relative to every tested separate-matrix allocation in all 15 checkpoints. This is a fixed-budget exploratory result. The compact width varies by head while the score multiplier remains 1/√32. Across all test passes the padded and reduced computations agreed on every predicted class. [Storage comparison](storage.csv), [compact model checks](compact.csv), [alternative ranks](product.csv).

## Use the prototype

Run in the extension directory with Python 3.12 and dependencies from ../shakespeare/requirements.txt. The standalone interface depends on ../weightwatcher_msd.py. The aspect ratio convention uses N ≥ M. A rank of None means the onset was not resolved.

~~~python
from msd_diagnostic import diagnose, diagnose_esd, compress_qk
import numpy as np
with np.load('input/adamw/seed_1340/final.npz') as saved:
    q,k,v = np.split(saved['transformer.h.2.attn.c_attn.weight'],3)
print(diagnose(k))
print(diagnose_esd(np.linalg.svd(k.astype(float),compute_uv=False)**2,128))
# A single block example. The reported experiment pools all 16 heads.
pairs = compress_qk(q,k,budget=64,head_width=32)
~~~

A sharp candidate uses the finite-count corrected lower-fit slope. Otherwise the filtered slope is exploratory, except that white-compatible spectra return no selected exponent. Only 128×128, 128×512, 300×784 and 100×300 have a finite-size null calibration. Other shapes return an uncalibrated status. The interface requires distinct positive squared singular values and at least 16 modes. White compatibility, a good fit and a stable estimated rank do not establish a genuine correlation mechanism.

## Data and verification

- See [input/README.md](input/README.md) and the [previous replication](../README.md) for upstream sources. The five longer SGDM runs continue the five 20k checkpoints. Evaluation uses the final 5% of Tiny Shakespeare, 55,769 test targets. Earlier comparisons used the preceding validation text. These training runs share the same test text. Historical full models had already been scored on it.
- The primary comparison includes 309 interventions. The AdamW 1343 endpoint has no near-two layers and is omitted only for that group. All submitted GitHub Actions prediction arrays, ranks and scores agreed with the local computation. See [action_check.csv](action_check.csv). One historical PyTorch endpoint, long seed 1341, has 29,337 correct under its original test evaluation and 29,336 in NumPy. Float64 changes two decisions without changing this count. See [precision.csv](precision.csv). Comparisons always use paired local baselines. Accuracy deltas are in percentage points. KL is the mean of KL(full || compressed), in nats per target.
- The download edition contains the original checkpoint exports, the text, all tables, prediction arrays, scripts and PDF. The compact checkpoints are in the separate compact package. Extract both at the same root to use score.py. Existing trained tables can be read without recalculation. In a branch checkout, use the inputs and versions in the transfer workflow, including the prior MNIST archives for the optional MNIST calculation.
- For the simulation studies, run the steps under synthetic and adaptive. The extra independent check is python holdout.py. The holdout's N column in holdout.csv counts draws. Each family has 200 per shape. Upper exponents are sampled from 1.45, 1.85, 2.00, 2.35 and 3.25. A lognormal control sets row scale to exp(0.75 Z) for standard normal Z. The lower-fit status can reject an onset even when its forced point estimate is close.
- In a working copy, run python transfer.py, then python zero_gap.py and python precision.py. Run python attention_budget.py and python product_tails.py for the operator comparison. The adaptive trained.csv table is needed before python bulk_inference.py. The last function in bulk_inference.py recalculates MNIST, requiring the two earlier SETOL archives extracted at the parent experiment root. The distributed results include its complete table. Use python compact_export.py to regenerate all compressed checkpoints, then python score.py to evaluate the default model. See [reduced/README.md](reduced/README.md).
- Run python audit_transfer.py to verify predictions, eligibility and ranks. To also compare original Actions files, extract the three cutoff-COHORT artifacts under remote/cutoff-COHORT, where COHORT is sgdm, adamw or long. Regenerate figures and the frozen report using python plots.py and python study.py. They use DejaVu Sans on Linux and optionally Inter. The prose summarizes the original run.


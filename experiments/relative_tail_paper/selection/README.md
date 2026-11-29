# How the experiment selected the relative tail fraction

The original analysis compared 12 arithmetic means. Each candidate weight was proportional to $k^p (k/N)^q/(D+0.02)$. The candidate and exponent pairs are in `rules.py` and the original selection record, `frozen_choice.json`.

The selection used nine validation cells from MNIST, Fashion-MNIST and Shakespeare under SGD with momentum, AdamW and modified AdamW. It found the lowest seed-mean validation loss for each cell, assigned equal weight to tied checkpoints, and scored each rule by the absolute distance of its average exponent from two. Each cell had the same weight in the final score. The relative tail fraction scored 0.3468, compared with 0.3646 for the full count and 0.5425 for its square root. These same studies informed the choice, so they provide descriptive comparisons. They do not provide independent confirmation of the rule.

The MLP screen used eight common batch-size and rate settings at measured, post-initialization checkpoints. It excluded batch 128 at twice the baseline rate and retained the two matched Fashion seeds. The Shakespeare SGDM series covered 20,000–100,000 updates, while the two AdamW pilots covered measured post-initialization checkpoints through 20,000. These matched records define the original selection sample. The broader checkpoint catalog serves the manuscript figures.

`archive_means.csv` preserves the original per-setting, seed-mean trajectories and the twelve weighted exponents. Run `python reproduce.py` to select the validation checkpoints, write `validation_optima.csv`, and check every score against the frozen record. The script uses only the validation loss column to choose the rule. The test columns in the archived table are kept for provenance.

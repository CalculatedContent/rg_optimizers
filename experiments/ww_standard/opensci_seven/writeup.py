"""Write descriptive results only after verification."""
from pathlib import Path
import pandas as pd
from inputs import RUN, REPO, PREFIX, HF_REPO

GH = f"https://github.com/{REPO}"
HF = f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{PREFIX}"
C4 = "https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/aa08f517cd5528948753338a3b62b15dc22173d5/ww_standard/opensci_c4_130m/52224750812-1/collection"


def writeup(stats,scores,means,trends):
    recent = stats[stats.slug.ne("c4")]
    ranked = stats.sort_values("release_ppl")
    first = ranked.iloc[0]
    total = int(recent.expected_per_estimator.sum())
    count = int(recent.releases.sum())
    def decreases(column, frame=recent):
        return int((frame[column] == 6).sum())
    body = f"""# Open-Sci 130M across eight pretraining datasets

[Seven new trajectories]({GH}/actions/runs/{RUN}) · [C4 reference]({GH}/actions/runs/52224750812) · [Hugging Face data]({HF}) · [Scores](results/scores.csv) · [Means](results/means.csv) · [Trends](results/trends.csv) · [Full summary](results/summary.csv)

We measured {count} distinct sets of weights across seven additional datasets. Including the original 37 C4 checkpoints gives {len(scores)}. Each test used the same 16,384 WikiText-2 targets. **{first.dataset}** had the lowest release perplexity at **{first.release_ppl:.2f}**. Lower perplexity means better next-token predictions on this sample.

## Final releases

The publisher’s conversion paths identify the releases as iteration 72,661. The table sorts them by test perplexity. The charts end at step 72,000, the last explicitly numbered save. Each dataset link opens its training curves, α versus perplexity plots, block variation and individual layer heatmaps.

| Dataset | Saves incl. release | Test PPL | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | Valid Slope-MP fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for _,r in ranked.iterrows():
        row = [f"[{r.dataset}](results/{r.slug}/)", str(r.releases), f"{r.release_ppl:.2f}"]
        row.extend(f"{r[k+'_release']:.3f}" for k in ("mle_K","mle_Q","mle_native","slope_K","slope_Q","slope_native"))
        row.append(f"{r.slope_native_n}/155")
        body += "| " + " | ".join(row) + " |\n"
    body += f"""
## Does query α decline as it did in C4?

C4’s Slope-MP query mean declined at every transition from 60,000 through 72,000. Over these same six transitions, {decreases('slope_Q_decreases')} of seven new runs had a strictly decreasing query mean. Restricting each run to query blocks with valid fits throughout its plotted trajectory gave {decreases('slope_Q_decreases_fixed')} of seven. MLE showed an uninterrupted decline in {decreases('mle_Q_decreases')} of seven. The counts describe this specific interval, chosen from the earlier C4 result.

![Perplexity and Slope-MP means through training](results/comparison_Slope_MP.jpg)

![Perplexity and MLE means through training](results/comparison_MLE.jpg)

## Association with test perplexity

Spearman ρ compares the direct effective-rank-weighted α with test perplexity over 23 common saves from step 28,000 through 72,000. A positive sign means lower α generally accompanies lower perplexity. The dataset plots use all available numbered steps after the first and can therefore have different coefficients. These observations come from successive checkpoints in a single trajectory per training set.

| Dataset | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | Slope-MP Q at 60k | At 72k | Declines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for _,r in stats.iterrows():
        row = [r.dataset] + [f"{r[k+'_rho_common']:+.2f}" for k in ("mle_K","mle_Q","mle_native","slope_K","slope_Q","slope_native")]
        row += [f"{r.slope_Q_60000:.3f}",f"{r.slope_Q_72000:.3f}",f"{r.slope_Q_decreases}/6"]
        body += "| " + " | ".join(row) + " |\n"
    body += f"""
![Test perplexity on the held-out WikiText-2 sample](results/comparison.jpg)

## Coverage and limitations

* Each of the seven new sets passed the test gate at every pinned save. Of {total:,} native matrix measurements, MLE returned {int(recent.valid_mle.sum()):,} valid α values and Slope-MP returned {int(recent.valid_slope_mp.sum()):,}. Slope-MP was missing {int(recent.slope_K_misses.sum())} keys and {int(recent.slope_Q_misses.sum())} queries across the seven. There were {int(recent.diagnostic_flags_with_valid_alpha.sum()):,} additional diagnostic flags on valid α rows. The full tables preserve failures and diagnostic flags.
* CommonCorpus has no public refs for steps 2,000–22,000. The [26,000 upload](https://huggingface.co/open-sci/open-sci-ref-v0.01-0.13b-commoncorpus-300B-4096/tree/0bbf8058088655c1b77af65f04a4e3f8b4c38fde) contains no model weights. It contributed 24 numbered saves and the release. All other datasets contributed 36 numbered saves and a release each. No missing step was interpolated.
* Each curve omits the first available numbered checkpoint, 24,000 for CommonCorpus and 2,000 for the others. Separate release scores are retained. The common window avoids comparing disjoint sections of training.
* Publisher configuration paths indicate a learning rate of 0.006 for the selected C4 and DCLM variants and 0.004 for the other six. This is an observational comparison. Dataset, training recipe and test-domain differences can all affect results. See the [inventory]({GH}/actions/runs/52228450862), [history check]({GH}/actions/runs/52228540642) and [pinned inputs](plan.json).

## Method and data

WeightWatcher 0.9.5 at [1bdc370](https://github.com/CalculatedContent/WeightWatcher/tree/1bdc370e446a772f0c77f62ea8905817bab9ccc9) used one full CPU spectrum per matrix for MLE and Slope-MP, with separately seeded shuffled spectra for traps. Each checkpoint has 22 blocks with seven projections per block and one tied input and output matrix, for 155 physical matrices. The loader reads safetensors through the local architecture adapter. We checked weight digests, canonical tensor uniqueness, the tokenizer and input and label digests. The audit recomputed perplexity from 64 disjoint 256-target window losses and checked the paired estimator rows.

Means weight each valid matrix by the effective rank of its Gram matrix. For eigenvalues normalized to fractions p, the weight is exp(−Σ p log p). Means tables also include arithmetic means, counts, unweighted quartiles and a sensitivity analysis restricted to the same matrix identities across all plotted saves for each estimator. Shaded bands show variation across blocks. Shared trap counts appear on both estimator rows and are counted once in summaries.

[Raw data for the seven runs]({HF}) · [C4 data]({C4}) · [Input receipts](results/provenance.json) · [Result checksums](results/SHA256SUMS)

The archive contains the score records, full matrices in Parquet, original checkpoint files, means, trends and SHA-256 manifests. Only derived measurements and metadata are redistributed. [Audit code](audit.py) and [plotting code](figures.py) reproduce the tables and figures. Use Python 3.12 and the pinned scientific packages in [requirements.txt](../requirements.txt). To recreate a single run, expand its checkpoints.zip and map each tag to its zero-based plan position. Then call audit on those numbered directories. The full workflow is in [the reporting job](../../../.github/workflows/ww-opensci-seven-report.yml).
"""
    Path("README.md").write_text(body)
    Path("release/README.md").write_text(f"""# Open-Sci 130M checkpoint diagnostics

[Measurements]({GH}/actions/runs/{RUN}) · [Methods, plots and code]({GH}/tree/experiment/ww-opensci-130m-seven-1227/experiments/ww_standard/opensci_seven) · [C4 source]({C4})

Each of the seven folders holds one trajectory. checkpoints.zip contains original records and per-checkpoint matrix tables grouped by tag. records.jsonl contains each checkpoint's verified identities and 64 window losses, and metrics.parquet contains every estimator row. Keep one copy of trap counts per matrix. The root summaries also include the previous C4 reference. The publisher iteration is stored separately for the release, which has no numbered tag. In total {count} new checkpoints passed test evaluation before the WeightWatcher measurements. The input exceptions in plan.json account for unavailable CommonCorpus data.
""")

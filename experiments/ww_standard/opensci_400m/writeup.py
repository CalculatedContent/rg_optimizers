"""Generate result pages from the audited Open-Sci 400M checkpoint tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from inputs import RUN, REPO, PREFIX, HF_REPO

GH = f"https://github.com/{REPO}"
HF = f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{PREFIX}"
CODE = f"{GH}/tree/experiment/ww-opensci-400m-eight-1227/experiments/ww_standard/opensci_400m"
EST = ("MLE", "Slope-MP")
COLS = [(est, scope) for est in EST for scope in ("K","Q","native")]


def _show(v, fmt=".3f"):
    return format(v,fmt) if pd.notna(v) and np.isfinite(v) else "—"


def _table(rows):
    return "".join("| " + " | ".join(str(x) for x in row) + " |\n" for row in rows)


def _rho(g):
    pairs = g[["gram_weighted","ppl"]].dropna()
    if len(pairs) < 3 or pairs.nunique().min() < 2:
        return "—"
    return _show(spearmanr(pairs.gram_weighted, pairs.ppl).statistic,"+.2f")


def _changes(x):
    values = x.to_numpy(dtype=float, na_value=np.nan)
    delta = np.diff(values)
    return int(np.sum(delta < 0)), int(np.isfinite(delta).sum())


def writeup(stats,scores,means,trends):
    slugs = stats.set_index("dataset").slug.to_dict()
    release = scores[scores.tag.eq("main")].sort_values("test_ppl")
    numbered = scores[scores.step.notna() & scores.tag.ne("main")].copy()
    shown = numbered[numbered.plotted]
    by_run = {d:set(x.step.astype(int)) for d,x in shown.groupby("dataset")}
    assert len(slugs) == len(by_run) == release.dataset.nunique() == len(release)
    shared = sorted(set.intersection(*by_run.values()))
    if len(shared) < 3:
        raise ValueError("Need at least three shared numbered saves to compare runs")
    grid = sorted(set.union(*by_run.values()))
    late = grid[-7:]
    plan = json.loads(Path("plan.json").read_text())
    inputs = ["[Pinned checkpoints](plan.json)"]
    for key, label in (("inventory_run","Public inventory"),("history_run","History check")):
        if plan.get(key):
            inputs.append(f"[{label}]({GH}/actions/runs/{plan[key]})")
    rates = {}
    for spec in plan["series"].values():
        if spec.get("lr") is not None:
            rates.setdefault(spec["lr"], []).append(spec["label"])
    recipes = " ".join(f"The plan records a learning rate of {lr:g} for {', '.join(names)}." for lr,names in sorted(rates.items()))
    omissions = []
    for d in sorted(by_run):
        missing_steps = sorted(set(grid)-by_run[d])
        if missing_steps:
            steps = ", ".join(f"{s//1000}k" if s%1000 == 0 else f"{s:,}" for s in missing_steps)
            omissions.append(f"* **{d}** missed {steps}.")
    notes = "\n".join(omissions) if omissions else "All runs have the same plotted steps."
    eligible = means[means.step.isin(shared) & means.tag.ne("main")]
    end = means[means.tag.eq("main")].set_index(["dataset","estimator","scope"])
    native = means[means.scope.eq("native")]
    nblocks = sorted(set(means.loc[means.scope.eq("K"),"expected"].astype(int)))
    counts = sorted(set(native.expected.astype(int)))
    total = int(native[native.estimator.eq("MLE")].expected.sum())
    assert len(nblocks) == len(counts) == 1 and total == len(scores) * counts[0]
    assert total == int(native[native.estimator.eq("Slope-MP")].expected.sum())
    n_runs = len(slugs)
    best = release.iloc[0]
    final_rows, corr_rows, coverage, late_rows = [], [], [], []
    down = {"MLE":0,"Slope-MP":0,"fixed":0}
    complete = dict.fromkeys(down, 0)
    for row in release.itertuples(index=False):
        d = row.dataset
        folder = f"results/{slugs[d]}"
        label = f"[{d}]({folder}/)"
        vals = [end.loc[(d,e,s)] for e,s in COLS]
        final_rows.append([label, _show(row.publisher_step,",.0f"), _show(row.test_ppl,".2f"),
                           *[_show(v.gram_weighted) for v in vals],
                           f"[Block plot]({folder}/release.jpg)"])
        g = eligible[eligible.dataset.eq(d)].sort_values("step")
        grouped = {(e,s):g[g.estimator.eq(e) & g.scope.eq(s)] for e,s in COLS}
        assert all(list(v.step)==shared for v in grouped.values())
        corr_rows.append([f"[{d}]({folder}/perplexity.jpg)", *[_rho(grouped[k]) for k in COLS]])
        q = means[means.dataset.eq(d) & means.scope.eq("Q") & means.step.isin(late) & means.tag.ne("main")]
        queries = {e:q[q.estimator.eq(e)].set_index("step").reindex(late) for e in EST}
        decreases = {e:_changes(q.gram_weighted) for e,q in queries.items()}
        decreases["fixed"] = _changes(queries["Slope-MP"].fixed_weighted)
        for k, pair in decreases.items():
            complete[k] += int(pair[1] == len(late)-1)
            down[k] += int(pair == (len(late)-1, len(late)-1))
        aa = queries["Slope-MP"].gram_weighted
        late_rows.append([f"[{d}]({folder}/blocks.jpg)", _show(aa.iloc[0]), _show(aa.iloc[-1]),
                          *[f"{a}/{b}" if b else "—" for a,b in decreases.values()]])
        sn = numbered[numbered.dataset.eq(d)]
        run_native = native[native.dataset.eq(d)]
        fits = []
        for e in EST:
            rows = run_native[run_native.estimator.eq(e)]
            fits.append(f"{int(rows.valid.sum()):,}/{int(rows.expected.sum()):,}")
        coverage.append([f"[{d}]({folder}/scores.csv)",len(sn),f"{int(sn.step.min()):,}",
                         len(by_run[d]),*fits,f"[Matrix table]({folder}/matrices.csv.gz)"])
    sm = means[means.estimator.eq("Slope-MP")]
    missing = {s:int((g.expected-g.valid).sum()) for s,g in sm.groupby("scope")}
    ml = means[means.estimator.eq("MLE") & means.scope.eq("native")]
    nm,ns = int(ml.valid.sum()),int(sm[sm.scope.eq("native")].valid.sum())
    body = f"""# Open-Sci 400M across {n_runs} pretraining datasets

[Measurement run]({GH}/actions/runs/{RUN}) · [Hugging Face archive]({HF}) · [Pinned checkpoints](plan.json) · [Test scores](results/scores.csv) · [Means](results/means.csv) · [Trends](results/trends.csv) · [Full summary](results/summary.csv) · [130M run](../opensci_seven/README.md)

The audit covers **{len(scores):,} checkpoints** with {counts[0]} unique weight matrices per checkpoint. Every checkpoint was evaluated on the same 16,384 WikiText-2 test targets. Among the final releases, **{best.dataset}** had the lowest perplexity at **{best.test_ppl:.2f}**. Lower perplexity means better next-token prediction on this sample.

## Final releases

The table orders the releases by test perplexity. Each α is an arithmetic mean weighted by Gram effective rank. Each block plot shows the individual key and query fits at release. The numbered training checkpoints are analyzed separately, so a release can differ from the lowest-perplexity checkpoint of its run.

| Training data | Release step | PPL | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all | K and Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{_table(final_rows)}
[Compare whole-model averages](results/averages/) · [Averages report](results/averages/averages.pdf) · [All averages by checkpoint](results/averages/model_alpha.csv)

## The 130M and 400M size ladder

The [ladder folder](../opensci_ladder/) preserves the 130M plots and reports. These charts pair the two releases trained on each corpus at about 300B tokens. The publisher steps are 72,661 for 130M and 73,243 for 400M. The plots use the same WikiText-2 test targets at both sizes. The batch sizes differ across model sizes.

[Release measurements at both sizes](results/ladder_releases.csv) · [Slope-MP image](results/ladder_Slope_MP.jpg) · [MLE image](results/ladder_MLE.jpg)

![Matched releases with Slope-MP](results/ladder_Slope_MP.jpg)

## Through training

The charts omit each run’s first available numbered checkpoint and the separate release. Gaps mark missing observations. The horizontal scales align training steps across datasets. Each column uses the same vertical scale across runs. The numbers below each curve refer to its last numbered checkpoint.

![Perplexity and Slope-MP means through training](results/comparison_Slope_MP.jpg)

![Perplexity and MLE means through training](results/comparison_MLE.jpg)

## Does α move with perplexity?

The values below are within-run Spearman correlations over the **{len(shared)} shared saves** from step {shared[0]:,} to {shared[-1]:,}. Positive values mean lower α tends to accompany lower test perplexity. Only paired, valid observations enter each correlation. The scatter plots linked by dataset use all its available steps after its first numbered save. Their estimates can therefore differ from the shared period.

| Training data | MLE K | MLE Q | MLE all | Slope-MP K | Slope-MP Q | Slope-MP all |
|---|---:|---:|---:|---:|---:|---:|
{_table(corr_rows)}
![Perplexity on the shared WikiText-2 sample](results/comparison.jpg)

## Query α near the end of training

From step {late[0]:,} to {late[-1]:,}, Slope-MP query α fell at every one of the {len(late)-1} transitions in **{down["Slope-MP"]} of {complete["Slope-MP"]}** runs with complete coverage. MLE showed that pattern in **{down["MLE"]} of {complete["MLE"]}** complete runs. Restricting Slope-MP to the same query blocks with valid fits throughout each plotted run gave **{down["fixed"]} of {complete["fixed"]}** complete runs.

Fractions count declines among adjacent transitions with both endpoints observed. Missing saves break a sequence. The linked charts show how much the estimates vary across blocks. Shading spans the middle 50% of the observed block values.

| Training data | Slope-MP Q at {late[0]:,} | At {late[-1]:,} | MLE declines | Slope-MP declines | Slope-MP fixed blocks |
|---|---:|---:|---:|---:|---:|
{_table(late_rows)}
## Fit coverage

Each estimator had **{total:,}** opportunities to fit a native matrix. MLE returned **{nm:,}** valid α values and Slope-MP returned **{ns:,}**. The missing Slope-MP counts are {missing["K"]:,} for keys and {missing["Q"]:,} for queries. The matrix tables preserve failed fits and diagnostic flags. The counts below include the first save and release. “Plotted” counts only the numbered checkpoints in each training curve.

| Training data | Numbered saves | First step omitted | Plotted | MLE fits | Slope-MP fits | Matrices |
|---|---:|---:|---:|---:|---:|---|
{_table(coverage)}
### Steps absent from the plotted grid

{" · ".join(inputs)}

{notes}

These tags have no model weights in the public inventory or its checked history. All comparisons use observed values. No missing checkpoint or fit was imputed.

## Measurement protocol

WeightWatcher 0.9.5 at [1bdc370](https://github.com/CalculatedContent/WeightWatcher/tree/1bdc370e446a772f0c77f62ea8905817bab9ccc9) used one full CPU spectrum per matrix for both estimators and separate seeded shuffled spectra for correlation traps. Every checkpoint has {nblocks[0]} transformer blocks, seven projection matrices per block and one tied token matrix counted once. Trap counts repeat on the two estimator rows and count once in total.

The local adapter loads safetensors. The audit checks weight hashes, tensor identities, tokenizer, input and label digests, matrix inventory and both estimator rows. It recomputes test loss from the 64 disjoint windows of 256 targets and exponentiates that loss to recover perplexity. Model performance on other text can differ. {recipes} Each training dataset has one trajectory, so training recipe and dataset effects may overlap.

Gram effective rank is exp(−Σ p log p), with p proportional to squared singular values. The averages use valid fits only. The means tables also contain arithmetic means, counts, quartiles and estimates restricted to matrix identities with valid fits at every plotted step for the corresponding estimator.

[Source records]({HF}) · [Measurement receipts](results/provenance.json) · [Result checksums](results/SHA256SUMS) · [Audit code](audit.py) · [Plotting code](figures.py)
"""
    Path("README.md").write_text(body, encoding="utf-8")
    Path("release/README.md").write_text(f"""# Open-Sci 400M checkpoint diagnostics

[Measurement run]({GH}/actions/runs/{RUN}) · [Methods, plots and code]({CODE})

This archive covers {len(scores)} evaluated checkpoints in {n_runs} training trajectories. Each dataset directory holds records.jsonl with checkpoint identities and per-window test losses, metrics.parquet with all matrix fits, and checkpoints.zip with the original measurement records grouped by tag. The file results.zip contains the comparison tables, model averages, block plots and PDF. The pretraining weights remain with the publisher. See plan.json for the input revisions and SHA256SUMS for integrity checks.

Test perplexity uses the same 64 × 256 WikiText-2 targets throughout. The numbered training curves omit each run’s first available save. Each main release is reported separately. WeightWatcher 0.9.5 measured {counts[0]} unique matrices per checkpoint with MLE and Slope-MP. The estimators share each matrix’s trap count. Count it once.
""", encoding="utf-8")

# Tiny Shakespeare: warmup-rule search

Controlled ablation on the frozen five-seed character-level Shakespeare experiment. No changes to the Pythia reproduction.

## Design

- AdamW and SGDM, original optimizer recipes.
- Five matched seeds: 1340–1344.
- Linear warmup durations: 100, 200, 500, 1000, 2000 updates.
- 100,000 total updates and cosine decay through step 100,000 to 10% of peak learning rate for every arm.
- Same initialization, data split, batch size (12), context length (64), and model as the frozen control.
- 50 fresh trajectories. Intermediate results at 20k, 40k, 60k, 80k and 100k. No elimination based on early performance.
- The separate 10,000-update warmup experiment is an existing reference; it is not duplicated here.

## Ranking

Rank each optimizer's warmup candidates by the minimum five-seed mean validation perplexity. Also report final perplexity, validation-selected individual-seed checkpoints and descriptive test metrics. Neither test perplexity nor alpha selects a winner. A winning tested duration is not proof of a global optimum.

## Diagnostics

Reuse the verified long-warmup training instrumentation: per-update loss, LR and gradient norm; detailed gradient, weight, update and optimizer statistics every 100 updates; full validation and test perplexity, WeightWatcher and fixed validation activation statistics every 500; full training perplexity every 2,000. Preserve all 18 native matrix fits, CW k/N and CW sqrt(k/N) estimates; checkpoint every 250 updates.

Intermediate stage artifacts retain the full checkpoint and diagnostics. Analysis CSVs and plots are committed after each stage. Final histories, diagnostics and model/optimizer checkpoints are archived to the experiment branch.

The warmup experiment deliberately changes only warmup length relative to the separate 100k long-warmup experiment. Comparisons with older 17k-annealing controls also change the annealing horizon and are not isolated warmup comparisons.

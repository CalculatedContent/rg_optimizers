# Standard Muon: frozen November Tiny Shakespeare grid

25 matched trials, at most five GitHub-hosted CPU runners active at once, no fail-fast. Each trial uses seed 1340, the original corpus/split, architecture, initialization, training batch, 100-update warmup, cosine decay, 20,000 updates, and evaluations every 500 updates. Native Muon on the 16 block matrices; original AdamW on all other parameters, with fixed original peak LR 0.001. Weight decay zero, five Newton-Schulz steps, Nesterov on. Only Muon peak LR and momentum vary. 

- Peak LR: 0.005, 0.01, 0.02, 0.04, 0.08.
- Momentum: 0.85, 0.90, 0.95, 0.97, 0.99.

Each trial uses the original pinned WeightWatcher fits (no additional spectral computation), records full train/validation/test metrics and saves all weights every 500 updates. Rank by minimum post-update validation perplexity, not test perplexity or alpha. One seed is used for screening; matched multi-seed confirmation is needed before generalizing. The original independent pilot is unchanged. The grid includes the pilot setting as a matched replication.

Per-trial artifacts retain raw diagnostics and weights for 90 days. The final archive job copies raw JSON/log files and validation-ranked summary to the experiment branch. Each trial is isolated so a failure does not cancel others.

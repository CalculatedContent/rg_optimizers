# Pythia-14M / WikiText-103 — eight-chip TPU baseline

A single seed-42 AdamW experiment, from random initialization. This is an
intermediate architecture between Tiny Shakespeare and Pythia-70M. Use the
same pinned WikiText-103 raw v1 tokenizer, corpus bytes, train/validation/test
splits, packing, and evaluation as the 70M reproduction. No pretrained weights.

Architecture: official Pythia-14M config, six layers, width 128, four heads
(head dimension 32), MLP width 512, vocab 50,304, untied embeddings:
14,067,712 total parameters. The config is vendored from
https://huggingface.co/EleutherAI/pythia-14m/blob/d31f659f077f9ea500c4d7faa999893d7f28cbdf/config.json.
The original Pythia suite uses The Pile, a much larger token budget and a
different initialization recipe. This experiment is NOT a reproduction of
the official 300B-token benchmark or of the published 70M perplexity target.

## First run

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas 0.9/0.95, matrix decay 0.1 |
| Global batch / physical microbatch | 128 / 32 sequences (4 per chip) |
| Context | 1024 |
| Epochs | 50 |
| Warmup | 10% of full schedule (computed from verified corpus; expected 4,550 updates) |
| Peak LR | 0.001 (published Pythia-14M starting LR; NOT tuned on WikiText) |
| Schedule | Cosine decay to 0.1 x peak |
| Gradient clipping | 1.0 |
| Seed | 42 |

The schedule is fixed across all segments and resumes. There is no restart
of warmup at epoch boundaries. This single run establishes an initial
AdamW baseline; it does not establish the optimal hyperparameters.

## Existing TPU VM — no new resource provisioning

Do not stop the 70M job by suspending its process: it may retain all eight
chips. Terminate the supervisor and its training/analysis child cleanly
after a durable checkpoint, then verify they have exited. Do not remove its
work directory or detach/delete the disk.

On the existing TPU VM, create a separate Git worktree to avoid changing
the 70M checkout:

```bash
cd /mnt/disks/rg-data/wiki103-tuned/rg_optimizers
git fetch origin wikitext103-pythia14m-20261206
git worktree add --detach /mnt/disks/rg-data/wiki103-pythia14m-src FETCH_HEAD
cd /mnt/disks/rg-data/wiki103-pythia14m-src
EXP=baseline/experiments/wikitext103_pythia14m
bash "$EXP/setup_tpu.sh" verify
nohup bash "$EXP/setup_tpu.sh" start > /mnt/disks/rg-data/wiki103-pythia14m/launcher.log 2>&1 < /dev/null &
```

Use the same checkout for resume. `setup_tpu.sh status` is read-only;
`setup_tpu.sh pause` requests a stop after the next analyzed epoch boundary.
To resume a paused or interrupted campaign, use `resume` instead of
`start`. If the existing Python 3.11 XLA 2.6 / Python 3.12 native TPU
WeightWatcher environments are missing, use `setup_tpu.sh install`, which
delegates to the existing standard pinned installer in an isolated work
directory. Never modify the shared 70M environments. The launch script
checks the exact filesystem label, mounts the attached disk if necessary
without formatting it, verifies the corpus, takes the known 70M campaign
locks, and refuses to launch alongside the old job. It also runs a
14M-shaped eight-chip flash-vs-math attention forward/backward test and the
native WeightWatcher PR 403 SVD smoke test. If any preflight fails, inspect
launcher.log rather than bypass it.

## Persistent outputs

All outputs are beneath /mnt/disks/rg-data/wiki103-pythia14m. The data
symlink points to the verified original corpus; no file there is modified.
The driver retains model, optimizer and RNG checkpoints at initialization,
quarter-epoch and epoch boundaries, and retains all intermediate diagnostics.
Each checkpoint is evaluated for validation and test perplexity. Each epoch
boundary also receives full-corpus fixed-model training perplexity and
token-weighted online training perplexity. Select checkpoints by validation,
not test. The driver runs WeightWatcher with ERG=True, randomize=True,
clip_xmax, native TPU SVD, and the same 36 non-embedding transformer
matrices (split Q/K/V plus O and both MLP weights) as the 70M experiment.

Under runs/adamw-pythia14m-b128-lr0.001-e50:

- training.log, metrics-*.json, step-*.pt, protocol.json
- diagnostics/steps and diagnostics/layers: LR, loss, gradient norms,
  clipping, optimizer state and update statistics
- spectral_records: all raw native WW columns, exact eigenvalues, ERG
  fields, fit validity, alpha, k, D, and trace-normalized spectral metrics
- layers.csv, trajectory.csv, epoch_reports.csv and epoch_reports/*.json
- activation_records: fixed held-out activation/attention probes
- train_full_ppl_vs_alpha.png, validation_ppl_vs_alpha.png,
  test_ppl_vs_alpha.png (where valid fitted alpha is available)

Primary alpha weighting is (k/M)/(D+0.02), identical to the 70M pipeline.
A zero-valid-fit checkpoint keeps its raw spectra and null alpha rather
than inventing a fitted value. Width 128 can reduce tail-fit reliability.
All analysis is sequential with training so the two TPU runtimes do not
compete. Expect significant checkpoint/evaluation overhead; actual runtime
must be measured on the TPU. No TPU run or hardware preflight is performed
by committing these files.

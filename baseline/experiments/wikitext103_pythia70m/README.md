# Single-seed WikiText-103 pilot with Pythia-70M

Train the Pythia-70M architecture from random initialization on WikiText-103 raw v1. The official model config and tokenizer and the corpus revision are pinned in run.py. Both arms use seed 42, the same token order, context 1024, global batch 128, and three passes over the complete-update prefix of the training stream. Each epoch omits fewer than 131,072 trailing training tokens. Data preparation stores all three splits on disk and records their checksums. Model dimensions are 6 blocks, width 512 and 8 heads.

Sieber et al., NeurIPS 2024, Appendix J.3, trained this architecture for 50 epochs. Their AdamW sweep selected peak LR 0.003. This pilot uses a shorter horizon with 10% linear warmup and cosine decay, AdamW betas (0.9, 0.95), matrix decay 0.1 and clip 1. SGDM uses conventional momentum 0.9, zero decay, and a proposed peak LR 0.03. That SGDM setting is a pilot choice. See https://proceedings.neurips.cc/paper_files/paper/2024/file/f271a36160097fbdb06a9adeb1605343-Paper-Conference.pdf

From this directory with Python 3.11 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Choose the CUDA build appropriate to your GPU host, or the cpu wheel for CPU execution.
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
WORK="$HOME/wiki103-pythia-pilot"
python run.py prepare --work "$WORK"
python run.py train --arm adamw --work "$WORK" --device cuda
python run.py analyze --arm adamw --work "$WORK"
```

To run the matching SGDM seed, substitute sgdm for adamw in the last two commands. For CPU use the PyTorch cpu wheel index and --device cpu. The launcher uses a single local device. It has no cloud provisioning or automatic training trigger. Choose a durable work path with room for the prepared corpus and all 13 model/optimizer checkpoints per arm (allow 15 GiB per arm). Use the same work directory and microbatch when resuming. A repeated train command starts at the latest saved optimizer step. Evaluation covers every next-token target in each held-out stream with disjoint context windows. Test values are descriptive; use validation to select checkpoints. All perplexities are per Pythia tokenizer token.

Analyze runs on CPU after training or on a partial set of saved checkpoints. Under runs/adamw or runs/sgdm, trajectory.csv pairs step, tokens and per-split perplexities with the clipped mean alpha. Each valid layer receives weight (k/M)/(D+0.02), with k and KS distance D from the same clipped fit and M the smaller matrix dimension. layers.csv contains individual fits across all 36 transformer matrices. Input and output embeddings are excluded. The training value is the global minibatch perplexity for the update ending at the checkpoint. Initialization has validation and test metrics only.

Use a fresh work directory if changing the protocol. One seed describes a pair of trajectories and does not estimate seed variability.

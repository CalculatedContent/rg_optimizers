# TinyStories 15M checkpoint pilot

Stage the released six-block, width-288 model before training any optimizer. Python 3.11+, CPU. The checkpoint inventory verifies the upstream SHA-256 and all 42 attention and feed-forward matrices. Fitting is a separate, explicitly invoked step. Keep the tied embedding outside the block average.

From this directory in the experiment branch:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r ../stock_gpt2_sgdm_december_20261204/requirements-cpu.txt
curl -fL --retry 3 https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.pt -o stories15M.pt
.venv/bin/python checkpoint.py stories15M.pt
```

When ready to measure the reference weights, use the pinned WeightWatcher backend:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python checkpoint.py stories15M.pt --fit > reference_layers.csv
```

The intended follow-up compares one freshly initialized AdamW seed with one matched SGDM seed. Use the same training stream, validation stories, global batch and token budget. The released weights are a reference for spectral coverage. Training a trajectory from scratch is a separate stage.

Model and original training implementation: https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb

Checkpoint: https://huggingface.co/karpathy/tinyllamas/blob/main/stories15M.pt

# Tiny Shakespeare models with compact attention

Run with Python 3.12, NumPy and SciPy. For a single-thread CPU, run this from the directory with score.py.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python score.py --model sgdm_1340
~~~

Choose sgdm, long or adamw followed by an underscore and seed 1340 through 1344. The first two are 20,000- and 100,000-update SGDM models. The last is AdamW at 20,000 updates. All five seeds have the same vocabulary and split. Input comes from [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

Each NumPy archive is an inference model with 738,560 unique float32 weights. It retains 256 head modes across four blocks. Each head keeps a different width for Q and K, and 32 for V. Scores always use the original denominator √32. The output head reuses the token embedding. Rank metadata and archive overhead are excluded from the parameter savings. A standard unmodified GPT loader cannot unpack this layout. The included score.py implements inference directly, using 64-character windows. Checkpoint fingerprints, per-head ranks and reference scores are in compact.csv.

The source [SGDM endpoints](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641625757), [continuations](https://github.com/CalculatedContent/rg_optimizers/actions/runs/46210513189) and [AdamW endpoints](https://github.com/CalculatedContent/rg_optimizers/actions/runs/45393623223) are distinct from these reduced models. No training or fine-tuning was used in compression. See the full experimental bundle for the reconstruction and evaluation code.

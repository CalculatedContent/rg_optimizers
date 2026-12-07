#!/usr/bin/env python3
"""Native WeightWatcher + the existing per-layer ERG/randomization analysis, and PPL plots."""
import argparse
import csv
import math
from pathlib import Path
import sys

P70 = Path(__file__).resolve().parent.parent / "wikitext103_pythia70m"
sys.path.insert(0, str(P70))

def spectra(root):
    from modern_spectra import analyze
    try:
        analyze(root, native_tpu=True)
    except RuntimeError as exc:
        # Small matrix dimensions mean some checkpoints may have no reliable fitted power-law
        # tails. Preserve the exact spectra and explicit nulls; do not invent alpha.
        if str(exc) != "A checkpoint has no successful clipped fits. Inspect layers.csv.":
            raise
        print("WARNING: at least one checkpoint has zero valid clipped fits; "
              "its alpha is undefined. See layers.csv and raw spectral records.", flush=True)

def plots(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (root / "trajectory.csv").open() as f:
        rows = list(csv.DictReader(f))
    def value(row, key):
        try:
            v = float(row[key])
            return v if math.isfinite(v) else None
        except (KeyError, ValueError, TypeError):
            return None
    for label, key in (("Training (full corpus)", "train_full_ppl"),
                       ("Validation", "validation_ppl"), ("Test", "test_ppl")):
        points = [(value(r, "fixed_alpha_conf_k_over_M"), value(r, key),
                   value(r, "step")) for r in rows]
        points = [(x, y, s) for x, y, s in points if x is not None and y is not None]
        if not points:
            continue
        x, y, s = zip(*points)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.axvline(2, color="gray", linestyle="--", linewidth=1)
        sc = ax.scatter(x, y, c=s, cmap="viridis", s=18)
        fig.colorbar(sc, ax=ax, label="Optimizer update")
        ax.set(xlabel="Confidence-weighted alpha, (k/M)/(D+0.02)",
               ylabel=label + " perplexity", title="Modern AttnRes / WikiText-103 / AdamW")
        fig.tight_layout()
        fig.savefig(root / (key + "_vs_alpha.png"), dpi=180)
        plt.close(fig)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("spectra", "plots"))
    p.add_argument("run_dir", type=Path)
    a = p.parse_args()
    globals()[a.action](a.run_dir)

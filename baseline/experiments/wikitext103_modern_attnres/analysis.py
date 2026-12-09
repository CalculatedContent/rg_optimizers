#!/usr/bin/env python3
"""Native WeightWatcher + the existing per-layer ERG/randomization analysis, and PPL plots."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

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
    protocol_path = root / "protocol.json"
    metadata = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    mode = metadata.get("model", {}).get("residual_mode", "full")
    title = f"WikiText-103 · AdamW · {mode} residual mode"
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
               ylabel=label + " perplexity", title=title)
        fig.tight_layout()
        fig.savefig(root / (key + "_vs_alpha.png"), dpi=180)
        plt.close(fig)

    # The archived 29M analysis uses tail fraction alone for its preferred
    # role averages. Keep the historical KS-adjusted trajectory as a separate series.
    groups = defaultdict(list)
    with (root / "layers.csv").open() as f:
        for row in csv.DictReader(f):
            if row["status"] != "success":
                continue
            alpha, k, m = (value(row, key) for key in ("alpha_fixed", "k", "M"))
            if alpha is None or alpha <= 0 or k is None or m is None or not 0 < k <= m:
                continue
            role = row["matrix"].split("_", 1)[1]
            groups[int(row["step"])].append((role, alpha, k / m))

    series = []
    for row in rows:
        step = int(row["step"])
        point = {"step": step, "validation_ppl": value(row, "validation_ppl"),
                 "test_ppl": value(row, "test_ppl")}
        for group, roles in (("all", None), ("q", {"Q"}), ("k", {"K"}), ("qk", {"Q", "K"})):
            fits = [(a, w) for role, a, w in groups[step] if roles is None or role in roles]
            denom = math.fsum(w for _, w in fits)
            point[f"{group}_alpha_k_over_M"] = math.fsum(a*w for a, w in fits)/denom if fits else None
            point[f"{group}_valid"] = len(fits)
        series.append(point)
    if not series:
        return
    summary = root / "alpha_k_over_M.csv"
    temp = summary.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=series[0])
        writer.writeheader()
        writer.writerows(series)
    temp.replace(summary)
    steps = [p["step"] for p in series]
    fig, (ax_alpha, ax_ppl) = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    for group in ("q", "k", "qk"):
        ax_alpha.plot(steps, [p[f"{group}_alpha_k_over_M"] for p in series],
                      label=group.upper(), marker=".", linewidth=1)
    ax_alpha.axhline(2, color="gray", linestyle="--", linewidth=1)
    ax_alpha.set(ylabel="Fixed α (k/M weighted)", title=title)
    ax_alpha.legend()
    for key, label in (("validation_ppl", "Validation"), ("test_ppl", "Test")):
        ax_ppl.plot(steps, [p[key] for p in series], label=label, linewidth=1)
    ax_ppl.set(xlabel="Optimizer update", ylabel="Perplexity", yscale="log")
    ax_ppl.legend()
    fig.tight_layout()
    fig.savefig(root / "qk_alpha_and_ppl_vs_step.png", dpi=160)
    plt.close(fig)
    points = [p for p in series if p["qk_alpha_k_over_M"] is not None and p["validation_ppl"]]
    if points:
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter([p["qk_alpha_k_over_M"] for p in points],
                        [p["validation_ppl"] for p in points], c=[p["step"] for p in points],
                        s=18, cmap="viridis")
        ax.axvline(2, color="gray", linestyle="--", linewidth=1)
        ax.set(xlabel="Q and K fixed α (k/M weighted)", ylabel="Validation perplexity",
               yscale="log", title=title)
        fig.colorbar(sc, ax=ax, label="Optimizer update")
        fig.tight_layout()
        fig.savefig(root / "validation_ppl_vs_qk_alpha.png", dpi=160)
        plt.close(fig)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("spectra", "plots"))
    p.add_argument("run_dir", type=Path)
    a = p.parse_args()
    globals()[a.action](a.run_dir)

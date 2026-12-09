"""Matched-step spectral and gate diagnostics, separate from training."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

ROLES = ("Q", "K", "V", "O", "MLP_GATE", "MLP_IN", "MLP_OUT")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spectra = defaultdict(list)
    individual = defaultdict(list)
    for row in read(root/"layers.csv"):
        a,k,m = (number(row.get(x)) for x in ("alpha_fixed","k","M"))
        if row["status"] != "success" or a is None or k is None or m is None or not 0 < k <= m:
            continue
        step = int(row["step"])
        role = row["matrix"].split("_",1)[1]
        spectra[step].append((role,a,k/m))
        individual[row["matrix"]].append((step,a))
    rows = []
    for step, fits in sorted(spectra.items()):
        for label, roles in [(role,{role}) for role in ROLES] + [("QK",{"Q","K"}),("all",set(ROLES))]:
            sel = [(a,w) for role,a,w in fits if role in roles]
            if sel:
                n = len(sel)
                mean = math.fsum(a for a,_ in sel)/n
                row = dict(step=step, role=label, valid=n,
                    alpha_k_over_M=math.fsum(a*w for a,w in sel)/math.fsum(w for _,w in sel),
                    alpha_mean=mean, alpha_std=math.sqrt(math.fsum((a-mean)**2 for a,_ in sel)/n),
                    mean_abs_distance_from_2=math.fsum(abs(a-2) for a,_ in sel)/n)
                rows.append(row)
    write(root/"role_alpha_k_over_M.csv", rows)
    if individual:
        fig, axes = plt.subplots(2,1,sharex=True,figsize=(8,7))
        for ax, role in zip(axes,("K","Q")):
            for i in range(6):
                pairs = sorted(individual.get(f"L{i}_{role}",[]))
                if pairs:
                    x,y = zip(*pairs)
                    ax.plot(x,y,label=f"L{i}",linewidth=1)
            ax.axhline(2,linestyle="--",color="gray",linewidth=1)
            ax.set_ylabel(f"{role} fixed alpha")
            ax.legend(ncol=3)
        axes[-1].set_xlabel("Optimizer updates")
        fig.tight_layout()
        fig.savefig(root/"individual_qk_alpha_vs_step.png",dpi=150)
        plt.close(fig)
    gates = []
    for path in sorted((root/"routing_records").glob("step-*.csv")):
        saved = read(path)
        past = defaultdict(float)
        for r in saved:
            if r["kind"] == "depth_kv_head":
                block = r["destination"].rsplit(".q",1)[0]
                if r["source"] != block:
                    past[r["destination"]] += float(r["mean"])
        for r in saved:
            if r["kind"] == "depth_gate_head" and r["source"] == "depth_path":
                block, head = r["destination"].split(".attn.q")
                gates.append(dict(step=int(r["step"]), block=int(block.split("_")[-1]),
                                  head=int(head), mean_gate=float(r["mean"]),
                                  gate_std=float(r["std"]), mean_direct_past_weight=past[r["destination"]]))
    write(root/"head_gate_trajectory.csv", gates)
    if gates:
        fig, axes = plt.subplots(5,1,sharex=True,figsize=(8,10))
        for block, ax in enumerate(axes,1):
            for head in range(6):
                g = sorted((r["step"], r["mean_direct_past_weight"]) for r in gates
                           if r["block"]==block and r["head"]==head)
                if g:
                    x,y = zip(*g)
                    ax.plot(x,y,label=f"Q{head}",linewidth=1)
            ax.set(ylabel=f"L{block} past mass",ylim=(0,1))
        axes[0].legend(ncol=3)
        axes[-1].set_xlabel("Optimizer updates")
        fig.tight_layout()
        fig.savefig(root/"head_depth_weights_vs_step.png",dpi=150)
        plt.close(fig)
    # Exact matched token counts only; do not silently compare unmatched steps.
    old = root.parents[2]
    paths = {
      "full": old/"wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50/trajectory.csv",
      "depth": old/"wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50/trajectory.csv",
    }
    ref = {name: {(int(r["step"]),int(r["tokens_seen"])):r for r in read(path)}
           for name,path in paths.items() if path.is_file()}
    comparison = []
    for r in read(root/"trajectory.csv"):
        key = int(r["step"]),int(r["tokens_seen"])
        row = dict(step=key[0],tokens_seen=key[1])
        for name, table in [("head_gated_depth",{key:r}), *ref.items()]:
            for field in ("validation_ppl","test_ppl","train_full_ppl"):
                row[f"{name}_{field}"] = number(table.get(key,{}).get(field))
        comparison.append(row)
    write(root/"matched_perplexity.csv", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    report(p.parse_args().run_dir)

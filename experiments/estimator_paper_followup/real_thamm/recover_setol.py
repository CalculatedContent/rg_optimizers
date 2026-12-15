"""Recover trained SETOL matrices at peak observed test accuracy.

The CPU loop follows CalculatedContent/rg_optimizers commit
50809b5004564ed7d326a5015ab38196cbe9952e, file
experiments/setol_msd/2026-12-10_replication/replay.py. Source run 48641196478
saved only the initial and final models. An existing final model that reached
the highest recorded score takes priority. Otherwise replay the complete
trajectory, capture its first accuracy maximum and use it only after exact
checks of the initialization, every history entry and the final model.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

FILES = (
    ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
)
ARTIFACTS = {1: 16453828565, 2: 16454061949, 4: 16454201748,
             8: 16453258137, 16: 16454066605, 32: 16452838159}
SEED_COUNT = 5


def load_mnist(root):
    import torch
    arrays = []
    for filename, expected in FILES:
        blob = (root / filename).read_bytes()
        if hashlib.md5(blob).hexdigest() != expected:
            raise ValueError(f"Unexpected MNIST bytes for {filename}")
        images = "images" in filename
        raw = np.frombuffer(gzip.decompress(blob), dtype=np.uint8,
                            offset=16 if images else 8).copy()
        x = torch.from_numpy(raw)
        arrays.append(x.view(-1, 784).float() / 255 if images else x.long())
    return arrays


def build():
    from torch import nn
    net = nn.Sequential(nn.Linear(784, 300), nn.ReLU(), nn.Linear(300, 100),
                        nn.ReLU(), nn.Linear(100, 10))
    for c in net:
        if isinstance(c, nn.Linear):
            nn.init.xavier_normal_(c.weight)
            nn.init.zeros_(c.bias)
    return net


def state(net):
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def exact(weights, reference):
    return (set(weights) == {k for k in reference if k.endswith(('.weight', '.bias'))}
            and all(a.shape == reference[k].shape and a.dtype == reference[k].dtype
                    and a.tobytes() == reference[k].tobytes() for k, a in weights.items()))


def replay(factor, seed, mnist, initial, final, history, peak, audit):
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    X, Y, Te, Ty = load_mnist(mnist)
    val = np.random.permutation(60000)[:6000]
    tr = np.setdiff1d(np.arange(60000), val)
    vx, vy = X[val], Y[val]
    X, Y = X[tr], Y[tr]
    net = build()
    labels = F.one_hot(Y, 10).float()
    opt = torch.optim.SGD(net.parameters(), lr=factor * .01,
                          momentum=0., weight_decay=0.)
    audit["initial_exact"] = int(exact(state(net), initial) and
                                 np.array_equal(val, initial["val"]))
    if not audit["initial_exact"]:
        audit["first_divergence"] = 0
        return None
    saved = None
    best, counter = float("inf"), 0
    for e, recorded in enumerate(history, 1):
        net.train()
        loss_sum = 0.
        for i, ix in enumerate(torch.randperm(54000).split(32)):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(X.index_select(0, ix)), labels.index_select(0, ix))
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        trend = loss_sum / (i + 1)
        counter = 0 if trend < best - .0001 else counter + 1
        if not counter:
            best = trend
        with torch.no_grad():
            net.eval()
            pv, pt = net(vx), net(Te)
            rec = dict(epoch=e, training_loss=trend,
                       val_ce=F.cross_entropy(pv, vy).item(),
                       test_ce=F.cross_entropy(pt, Ty).item(),
                       val_correct=int((pv.argmax(1) == vy).sum()),
                       test_correct=int((pt.argmax(1) == Ty).sum()),
                       patience=counter)
        if rec != recorded or ((counter >= 3 or e == 1000) != (e == len(history))):
            audit['history_exact'] = 0
            audit['first_divergence'] = e
            print(f"LR {factor} seed {seed} diverged at epoch {e}", rec, recorded, flush=True)
            return None
        if e == peak:
            saved = state(net)
        if e == 1 or e % 20 == 0:
            print(f"LR {factor} seed {seed} matched through epoch {e}", flush=True)
    audit["history_exact"] = 1
    audit["final_exact"] = int(exact(state(net), final))
    if not audit["final_exact"]:
        audit["first_divergence"] = len(history)
        return None
    return saved


def load_state(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def select(job):
    factor, seed, original, mnist, reference = job
    folder = original / f"LR_{factor}" / f"seed_{seed}"
    initial = load_state(folder / "initial.npz")
    last_path = folder / "final.npz"
    final = load_state(last_path)
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
    peak = max(history, key=lambda r: r["test_correct"])
    final_epoch = len(history)
    if (not np.array_equal(initial["val"], final["val"])
            or int(initial["epoch"]) != 0 or int(final["epoch"]) != final_epoch
            or any(int(d["seed"]) != seed or float(d["lr"]) != factor * .01
                   for d in (initial, final))
            or any(row["epoch"] != e for e, row in enumerate(history, 1))):
        raise ValueError(f"Bad original data in {folder}")
    sha = hashlib.sha256(last_path.read_bytes()).hexdigest()
    if reference and (sha != reference["sha256"]
                      or float(reference["best_test_accuracy"]) != peak["test_correct"]/10000
                      or int(reference["best_test_epoch"]) != peak["epoch"]
                      or float(reference["test_accuracy"]) != history[-1]["test_correct"]/10000):
        raise ValueError(f"Source record mismatch in {folder}")
    audit = dict(initial_exact="", history_exact="", final_exact="", first_divergence="",
                 final_epoch=final_epoch, final_test_accuracy=history[-1]["test_correct"]/10000,
                 original_final_sha256=sha)
    selected, model, status = history[-1], final, "saved_best"
    if selected["test_correct"] != peak["test_correct"]:
        candidate = replay(factor, seed, mnist, initial, final, history, peak["epoch"], audit)
        if candidate is None:
            status = "fallback_final"
        else:
            selected, model, status = peak, candidate, "verified_replay"
    prefix = f"setol_lr{factor}_seed{seed}_"
    rows, spectra = [], {}
    for fc in (1, 2, 3):
        key = prefix + f"fc{fc}"
        w = model[f"{2*(fc-1)}.weight"].astype(np.float64)
        x = np.linalg.svd(w, compute_uv=False)**2
        if not np.isfinite(x).all() or len(x) != min(w.shape) or np.any(x <= 0):
            raise ValueError(f"Invalid spectrum for {key}")
        spectra[key] = x
        rows.append(dict(id=key, cohort="setol", run=f"setol-LR-{factor}", seed=seed,
                         step=selected["epoch"], layer=f"FC{fc}", m=w.shape[0], n=w.shape[1],
                         split="test", metric="accuracy", value=selected["test_correct"]/10000,
                         source="https://github.com/CalculatedContent/rg_optimizers/actions/"
                                f"runs/48641196478/artifacts/{ARTIFACTS[factor]}",
                         best_test_accuracy=peak["test_correct"]/10000,
                         best_test_epoch=peak["epoch"], status=status, **audit))
    print(f"LR {factor} seed {seed} {status}, epoch {selected['epoch']}", flush=True)
    return rows, spectra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("factor", type=int, choices=sorted(ARTIFACTS))
    p.add_argument("--original", type=Path, default=Path("original"))
    p.add_argument("--mnist", type=Path, default=Path("mnist"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reference", type=Path,
                   default=Path(__file__).resolve().parent/"inputs"/"setol_selection.csv")
    args = p.parse_args()
    refs = {}
    if args.reference.is_file():
        with args.reference.open(newline="") as f:
            refs = {int(row["seed"]): row for row in csv.DictReader(f)
                    if row["run"] == f"setol-LR-{args.factor}"}
        if set(refs) != set(range(SEED_COUNT)):
            raise ValueError("Incomplete SETOL references")
    jobs = [(args.factor, seed, args.original, args.mnist, refs.get(seed))
            for seed in range(SEED_COUNT)]
    rows, spectra = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for data, values in pool.map(select, jobs):
            rows.extend(data)
            spectra.update(values)
    if len(rows) != 15 or len(spectra) != 15:
        raise RuntimeError("Incomplete SETOL factor")
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/"spectra.npz", **spectra)
    with (args.out/"selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

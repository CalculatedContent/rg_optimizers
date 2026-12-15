"""WikiText-103 Modern Full AttnRes 29M. Analyze original weights read only."""

import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import mle
import numpy as np
import weightwatcher as ww
from weightwatcher.constants import EVALS_THRESH
from weightwatcher.WW_powerlaw import pl_fit
from weightwatcher.WW_sharp_mp import (
    fit_sharp_mp,
    frobenius_erg,
    selected_tail_ks,
    sharp_mp_erg,
)
from weightwatcher.WW_silverstein import fit_silverstein

PIN = "bc8ce561b4952fbee1d4a0ac1bea52e3ad594645"
METHODS = ("WWFit", "Slope_MP", "Silverstein", "Thamm_MLE")
ROLES = {
    "Q": "attention.q",
    "K": "attention.k",
    "V": "attention.v",
    "O": "attention.o",
    "MLP_GATE": "mlp.gate",
    "MLP_IN": "mlp.up",
    "MLP_OUT": "mlp.down",
}
NAMES = {f"L{i}_{r}": f"layers.{i}.{s}.weight" for i in range(6) for r, s in ROLES.items()}
RUN = "wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50"
DRAWS = 360
CHUNK = 10
NPROC = max(
    1,
    min(
        24,
        (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        - 1,
    ),
)
HERE = Path(__file__).resolve().parent


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return list(map(clean, v))
    if hasattr(v, "tolist"):
        return clean(v.tolist())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write(path, v):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(v), allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(p, rows):
    if not rows:
        return
    tmp = p.with_suffix(".tmp")
    with (gzip.open if p.name.endswith(".gz") else open)(tmp, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow(clean(r))
    tmp.replace(p)


def esfingerprint(x):
    return hashlib.sha256(np.sort(x).astype("<f8").tobytes()).hexdigest()


def resolved(a):
    return isinstance(a, (int, float)) and np.isfinite(a) and a > 0


def fit(x, shape, name, observed):
    """Input x ascending. Indices and all stored spectra use descending order."""
    res = {
        "method": name,
        "alpha_kind": "population" if name == "Silverstein" else "sample",
        "test_status": "ok",
        "fit_status": "ok",
        "bound": False,
    }
    ids = []
    z = {}
    try:
        if name == "WWFit":
            y = x[x > EVALS_THRESH]
            if len(y) < 8:
                raise ValueError("WWFit has fewer than 8 resolved values")
            f = pl_fit(data=y, pl_package="ww")
            a, t = f.alpha, f.xmin
            k = int(np.sum(x >= t))
            onset = t
            res.update(native_D=f.D, sigma=f.sigma, ww_input=len(y))
        elif name == "Thamm_MLE":
            a, t, k, d = mle.fit(x)
            onset = t
            res.update(native_D=d)
        elif name == "Slope_MP":
            z = fit_sharp_mp(x, shape, backend="cpu")
            a = z["alpha"]
            onset = z["tail_onset"]
            edge = z["bulk_mean"] * (1 + np.sqrt(z["q"])) ** 2
            t = max(onset, edge)
            k = int(len(x) - np.searchsorted(x, t))
            ids = z["posterior_indices"]
            res.update(native_D=z["tail_ks"], mp_edge=edge)
        elif name == "Silverstein":
            z = fit_silverstein(x, shape, backend="cpu")
            a = z["population_alpha"]
            onset = z["population_onset"]
            k = int(z["k"])
            t = z["empirical_cutoff"]
            res.update(native_D=z["cdf_ks"])
        else:
            raise KeyError(name)
        if name != "Slope_MP":
            ids = list(range(k))
        res.update(
            alpha=a,
            k_test=k,
            k_keep=len(ids),
            test_cutoff=t,
            onset=onset,
            bound=z.get("alpha_at_bound", False),
            short_tail=k < 10,
        )
        if observed:
            res.update({"fit_" + key: v for key, v in z.items() if np.isscalar(v)})
        if not z.get("converged", True) or not np.isfinite(a) or a <= 1:
            res.update(test_status="invalid_fit", fit_status="invalid_fit")
            return res, []
        if observed and ids:
            ek = x[::-1][ids].sum() / x.sum()
            old = frobenius_erg(x, len(ids))
            new = sharp_mp_erg(x, a, onset, len(ids))
            res.update(
                keep_fraction=len(ids) / len(x),
                energy_keep=ek,
                relative_F_error=np.sqrt(max(0.0, 1 - ek)),
                contiguous=ids == list(range(len(ids))),
                erg_rank_old=old["num_ERG_spikes_old"],
                erg_gap_old=old["ERG_gap_old"],
                erg_rank_new=new["num_ERG_spikes"],
                erg_gap_new=new["ERG_gap"],
            )
            if name == "Silverstein":
                res["erg_gap_new_empirical"] = sharp_mp_erg(x, a, t, len(ids))["ERG_gap"]
        if k < 2 or not np.isfinite(t) or t <= 0:
            res.update(test_status="invalid_test_tail")
        else:
            tail = x[-k:][::-1]
            ks = selected_tail_ks(tail, a)
            if not np.isfinite(ks):
                res.update(test_status="invalid_ks")
            elif name in ("Slope_MP", "Silverstein") and k < 10:
                res.update(test_status="short_tail")
            res["ks"] = ks
            if observed:
                y = np.log((np.arange(k) + 0.5) / k)
                mse = np.mean((y - (1 - a) * np.log(tail / t)) ** 2)
                res.update(
                    loglog_rmse=np.sqrt(mse),
                    loglog_r2=1 - mse / np.var(y),
                    energy_test=tail.sum() / x.sum(),
                    test_fraction=k / len(x),
                    decades=np.log10(tail[0] / t),
                )
        return res, ids
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as err:
        res.update(
            test_status="fit_failed", fit_status="failed", error=f"{type(err).__name__} {err}"[:240]
        )
        return res, []


def metrics(job):
    name, shape, x = job
    x = np.sort(np.array(x, dtype=np.float64))
    if (
        len(shape) != 2
        or len(x) != min(shape)
        or x.ndim != 1
        or not np.isfinite(x).all()
        or x[0] < 0
    ):
        raise ValueError(f"Invalid spectrum for {name}")
    rows = []
    sel = {}
    for m in METHODS:
        r, ids = fit(x, shape, m, True)
        if r["fit_status"] == "ok":
            sel[m] = ids
        rows.append(r)
    return name, clean(rows), sel


def sample(rng, x, base):
    # Match the RNG order and null in rg_optimizers e4f34b1, real_thamm/run.py.
    bulk = x[x < base["test_cutoff"]]
    nb = int(np.sum(rng.rand(len(x)) < len(bulk) / len(x)))
    u = rng.rand(len(x) - nb)
    tail = base["test_cutoff"] * np.maximum(u, 1.0e-300) ** (1 / (1 - base["alpha"]))
    return np.sort(np.r_[rng.choice(bulk, size=nb), tail])


def refit_batch(job):
    path, name, shape, seed, start, draws, methods = job
    results = []
    for j, x in enumerate(draws, start):
        digest = esfingerprint(x)
        for m in methods:
            r, _ = fit(x, shape, m, False)
            row = {"matrix": name, "rep": j, "seed": seed, "sample_sha256": digest}
            row.update(
                {
                    k: r.get(k)
                    for k in (
                        "method",
                        "test_status",
                        "ks",
                        "alpha",
                        "test_cutoff",
                        "k_test",
                        "bound",
                        "error",
                    )
                }
            )
            results.append(row)
    write(path, results)
    return name


def bounds(obs, sims, b):
    if obs["test_status"] != "ok" or len(sims) == 0:
        return {"decision": "unavailable", "requested": 0}
    if len(sims) != b or {r["rep"] for r in sims} != set(range(b)):
        raise RuntimeError("Incomplete resampling")
    good = [r for r in sims if r["test_status"] == "ok"]
    h = sum(r["ks"] >= obs["ks"] for r in good)
    bad = b - len(good)
    lo = (1 + h) / (b + 1)
    hi = (1 + h + bad) / (b + 1)
    return {
        "requested": b,
        "valid": len(good),
        "exceed": h,
        "failed": bad,
        "p_lower": lo,
        "p_upper": hi,
        "p_value": lo if not bad else None,
        "decision": "pass" if lo >= 0.05 else ("fail" if hi < 0.05 else "unresolved"),
    }


def boot(pool, rows, arr, cache, out, b):
    tasks = []
    manifests = []
    paths = []
    for name, (shape, vals) in arr.items():
        x = np.sort(vals)
        obs = {r["method"]: r for r in rows if r["matrix"] == name}
        base = obs["Thamm_MLE"]
        if base["test_status"] != "ok":
            print("No valid historical null", name, flush=True)
            continue
        active = [m for m in METHODS if obs[m]["test_status"] == "ok"]
        ident = "wiki103_modern29m_full_seed42_" + str(base["step"]) + "_" + name
        seed = int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        manifests.append(
            {
                "matrix": name,
                "seed": seed,
                "draws": b,
                "active": ",".join(active),
                "sha256": esfingerprint(x),
            }
        )
        for i in range(0, b, CHUNK):
            draws = [sample(rng, x, base) for _ in range(i, min(i + CHUNK, b))]
            path = cache / f"{hashlib.sha256(ident.encode()).hexdigest()[:16]}-{i:04d}.json"
            if not path.exists():
                tasks.append(pool.submit(refit_batch, (path, name, shape, seed, i, draws, active)))
            paths.append(path)
    table(out / "bootstrap_plan.csv", manifests)
    if not paths:
        raise RuntimeError("No bootstrap null on any matrix")
    print(
        f"Bootstrap {len(paths) - len(tasks)}/{len(paths)} batches cached, {b} draws per matrix",
        flush=True,
    )
    for i, task in enumerate(as_completed(tasks), 1):
        name = task.result()
        if i % 5 == 0 or i == len(tasks):
            print("Refit batches", i, "of", len(tasks), "last", name, flush=True)
    sims = defaultdict(list)
    hashes = {}
    raw = []
    for p in paths:
        for r in read(p):
            key = (r["matrix"], r["rep"])
            if hashes.setdefault(key, r["sample_sha256"]) != r["sample_sha256"]:
                raise ValueError("Unpaired sample")
            sims[r["matrix"], r["method"]].append(r)
            raw.append(r)
    for row in rows:
        d = sims[row["matrix"], row["method"]]
        if (
            row["test_status"] == "ok"
            and row["matrix"] in {v["matrix"] for v in manifests}
            and len(d) != b
        ):
            raise RuntimeError("Missing bootstrap replicates")
        row.update(bounds(row, d, b))
    table(out / "refits.csv.gz", raw)


def inventory(root):
    import torch

    def steps(directory, pat):
        out = {}
        for p in directory.glob(pat):
            s = p.stem.split("-")[1]
            if not s.isdigit():
                continue
            if int(s) in out:
                raise RuntimeError(f"Duplicate step files: {p.name}")
            out[int(s)] = p
        return out

    c = steps(root, "step-*.pt")
    a = steps(root / "spectral_records", "step-*.json")
    perf = steps(root, "metrics-*.json")
    hist = {}

    def merge(s, d):
        if int(d["step"]) != s:
            raise ValueError(f"Metric step mismatch at {s}")
        row = hist.setdefault(s, {"step": s, "saved": s in c, "archive": s in a})
        for k, v in d.items():
            if not isinstance(v, (float, int)) or not math.isfinite(v):
                continue
            if k in row and not math.isclose(float(row[k]), v, rel_tol=1e-7, abs_tol=1e-8):
                raise RuntimeError(f"Conflicting metrics at step {s}: {k}")
            row[k] = v

    for s in sorted(set(c) | set(a) | set(perf)):
        merge(s, {"step": s})
        if s in perf:
            merge(s, read(perf[s]))
        if s in a:
            merge(s, read(a[s])["summary"])
        if s in c and s > 0 and not resolved(hist[s].get("validation_ppl")):
            merge(s, torch.load(c[s], map_location="cpu", weights_only=True)["metrics"])
    candidates = [
        (m["validation_ppl"], s)
        for s, m in hist.items()
        if s > 0 and resolved(m.get("validation_ppl"))
    ]
    saved = [item for item in candidates if item[1] in c]
    if not saved:
        raise RuntimeError(
            "No trained step-*.pt with finite validation_ppl. Vectors require saved weights."
        )
    _, step = min(saved)
    cp = torch.load(c[step], map_location="cpu", weights_only=True)
    merge(step, cp["metrics"])
    choice = {
        "best_recorded": min(candidates),
        "best_saved": min(saved),
        "checkpoint": c[step].name,
        "sha256": sha(c[step]),
        "archive_sha256": sha(a[step]) if step in a else None,
        "selection": "min(validation_ppl,step) over trained saved states",
        "saved_count": len(c),
    }
    return choice, hist, cp["model"], read(a[step]) if step in a else {}, a


def run(root, out, b=DRAWS, workers=NPROC):
    import scipy
    import torch

    from appendix_report import make_report
    from vectors import profiles

    torch.set_num_threads(1)
    root = root.resolve()
    out = out.resolve()
    if root == out or root in out.parents or out in root.parents:
        raise ValueError("Overlap of input and output directories")
    if ww.__version__ != "0.9.1":
        raise ValueError("Wrong WW version")
    if not root.is_dir():
        raise FileNotFoundError(root)
    out.mkdir(exist_ok=True, parents=True)
    choice, hist, state, archive, archives = inventory(root)
    step = choice["best_saved"][1]
    print("Selection", choice, "CPU processes", workers, flush=True)
    required = dict(NAMES, EMBED="embed.weight")
    if not set(required.values()) <= set(state):
        raise ValueError("Missing expected matrices " + repr(set(required.values()) - set(state)))
    for key, v in state.items():
        if torch.is_tensor(v) and v.ndim == 2 and key not in required.values():
            required["extra_" + key] = key
    sources = {f.name: sha(f) for f in HERE.glob("*.py") if not f.name.startswith("test_")}
    conf = dict(
        ww_version=ww.__version__,
        ww_revision=PIN,
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        python=sys.version,
        draws=b,
        script_sha256=sources,
        run=RUN,
        model="Original Full AttnRes, AdamW, seed 42",
        **choice,
    )
    for p in (
        root / "protocol.json",
        root.parents[1] / "protocol.json",
        root.parents[1] / "source-sha",
    ):
        if p.is_file():
            conf[str(p.relative_to(root.parents[1]))] = sha(p)
            if p.name == "source-sha" and len(p.read_text().strip()) == 40:
                conf["training_rev"] = p.read_text().strip()
    cache = (
        out.parent / "cache" / hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
    )
    cache.mkdir(exist_ok=True, parents=True)
    table(out / "history.csv", list(hist.values()))
    write(out / "provenance.json", conf)
    table(
        out / "parameter_inventory.csv",
        [
            {
                "name": k,
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "elements": v.numel(),
                "matrix": v.ndim == 2,
            }
            for k, v in state.items()
            if torch.is_tensor(v)
        ],
    )
    if archive.get("layers"):
        table(out / "previous_measurements.csv", archive["layers"])
    simple = {
        k: v for k, v in hist[step].items() if k.endswith(("_loss", "_ppl", "_accuracy", "_acc"))
    }
    rows = []
    all_modes = []
    summary = []
    nulls = {}
    esds = {}
    assignments = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        pending = []
        for name, key in required.items():
            W = state[key].detach().cpu().to(dtype=torch.float64).numpy()
            if W.ndim != 2 or not np.all(np.isfinite(W)):
                raise ValueError(key)
            U, S, Vh = np.linalg.svd(W, full_matrices=False)
            x = S**2
            old = archive.get("exact_spectra", {}).get(name)
            if old is not None:
                ref = np.sort(np.asarray(old["eigenvalues"], float))[::-1]
                if len(x) != len(ref) or not np.allclose(
                    x / x.sum(), ref / ref.sum(), rtol=2e-3, atol=1e-7
                ):
                    raise ValueError("Archived spectrum disagrees with " + name)
            shape = W.shape
            esds[name] = (shape, x)
            job = pool.submit(metrics, (name, shape, x))
            pending.append((name, key, job, U.T, Vh, x, shape, old is not None))
            del W, U, Vh
        for name, key, job, uT, vh, x, shape, verified in pending:
            _, fits, keep = job.result()
            block = int(name.split("_")[0][1:]) if name in NAMES else None
            role = name.split("_", 1)[1] if name in NAMES else name
            meta = dict(
                matrix=name,
                role=role,
                block=block,
                parameter=key,
                step=step,
                rows=shape[0],
                cols=shape[1],
                archive_agrees=True if verified else None,
                spectrum_sha256=esfingerprint(x),
                **simple,
            )
            trace = x.sum()
            if trace > 0:
                p = x[x > 0] / trace
                meta.update(
                    stable_rank=trace / x[0],
                    effective_rank=np.exp(-p @ np.log(p)),
                    lambda_max=x[0],
                    lambda_min=x[-1],
                    trace=trace,
                )
            rows.extend(dict(meta, **r) for r in fits)
            modes, stats, thresholds = profiles(uT, vh, x, keep)
            all_modes.extend(dict(matrix=name, **r) for r in modes)
            summary.extend(dict(matrix=name, **r) for r in stats)
            nulls.update(thresholds)
            assignments[name] = keep
            print(
                name,
                shape,
                [(r["method"], r["test_status"], r.get("alpha")) for r in fits],
                flush=True,
            )
        del pending, uT, vh, state
        if len(rows) != len(required) * len(METHODS) or len(all_modes) != 2 * sum(
            len(x) for _, x in esds.values()
        ):
            raise RuntimeError("Incomplete fit or singular-vector coverage")
        if any(
            not any(r["method"] == m and r["fit_status"] == "ok" for r in rows) for m in METHODS
        ):
            raise RuntimeError("An estimator failed on every matrix")
        table(out / "observed.csv", rows)
        table(out / "modes.csv.gz", all_modes)
        table(out / "vectors.csv", summary)
        write(out / "null_thresholds.json", nulls)
        write(out / "membership.json", assignments)
        np.savez_compressed(out / "spectra.npz", **{name: x for name, (_, x) in esds.items()})
        boot(pool, rows, esds, cache, out, b)
    table(out / "layers.csv", rows)
    make_report(out, rows)
    coverage = {
        "step": step,
        "matrices": len(esds),
        "backbone": len(NAMES),
        "observed_rows": len(rows),
        "left_right_rows": len(all_modes),
        "bootstrap_draws": b,
        "methods": {},
    }
    for method in METHODS:
        part = [r for r in rows if r["method"] == method]
        coverage["methods"][method] = {
            "fit_status": Counter(r["fit_status"] for r in part),
            "test_status": Counter(r["test_status"] for r in part),
            "decision": Counter(r["decision"] for r in part),
            "draws": sum(r["requested"] for r in part),
            "failed_refits": sum(r.get("failed", 0) for r in part),
        }
    write(out / "coverage.json", coverage)
    print(json.dumps(coverage, indent=1), flush=True)
    # Preserve the training trajectory without substituting vectors for pruned steps.
    exact = {}
    catalog = []
    for s, path in sorted(archives.items()):
        for name, z in read(path).get("exact_spectra", {}).items():
            if name not in NAMES:
                continue
            vals = np.sort(np.array(z["eigenvalues"], dtype=float))[::-1]
            shape = z["shape"]
            label = f"s{s}_{name}"
            if len(vals) != min(shape) or not np.isfinite(vals).all() or vals[-1] < 0:
                continue
            exact[label] = vals
            catalog.append(
                {
                    "step": s,
                    "matrix": name,
                    "key": label,
                    "rows": shape[0],
                    "cols": shape[1],
                    "sha256": esfingerprint(vals),
                }
            )
    if exact:
        np.savez_compressed(out / "archived_spectra.npz", **exact)
        table(out / "archive_index.csv", catalog)
    return coverage


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

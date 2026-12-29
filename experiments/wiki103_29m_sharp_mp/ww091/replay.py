#!/usr/bin/env python3
"""Offline WW 0.9.1 replay. Never modifies checkpoints or trains a model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import sys
import time
from functools import lru_cache

import numpy as np

# Reuse only the existing audit's serialization, architecture and inventory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit import NAMES, ROLES, atomic, table, read, sha, inventory, clean

PIN = "bc8ce561b4952fbee1d4a0ac1bea52e3ad594645"
VERSION = "0.9.1"
METHODS = ("ww", "sharp_mp", "silverstein")
NATIVE_FIELDS = ("alpha", "Lambda", "xmin", "xmax", "D", "sigma",
                 "num_pl_spikes", "num_fingers", "raw_alpha", "status", "warning")
LABELS = {"ww": "empirical_tail", "sharp_mp": "empirical_tail",
          "silverstein": "population_covariance"}
EXPECTED = {v: k for k, v in NAMES.items()}
EXPECTED["embed.weight"] = "EMBED"
MIN_MODES = {"ww": 8, "sharp_mp": 12, "silverstein": 20}


def numeric(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and np.isfinite(x)


def verify(backend):
    import weightwatcher as ww
    if ww.__version__ != VERSION:
        raise RuntimeError(f"Expected WW {VERSION}, found {ww.__version__}")
    origin = json.loads(md.distribution("weightwatcher").read_text("direct_url.json") or "{}")
    actual = origin.get("vcs_info", {}).get("commit_id")
    if actual != PIN:
        raise RuntimeError(f"Expected WW commit {PIN}, found {actual}; run setup.sh")
    if backend != "cpu":
        from weightwatcher.WW_fit_backends import resolve_backend
        selected = resolve_backend(backend)
        if selected is None or selected.name != backend:
            raise RuntimeError(f"Requested {backend} but got {selected}")
    return {"ww_version": VERSION, "ww_commit": actual, "fit_backend": backend}


def validate_esd(x, shape):
    x = np.sort(np.asarray(x, dtype=np.float64))
    if (len(shape) != 2 or x.ndim != 1 or len(x) != min(shape) or
            not len(x) or not np.isfinite(x).all() or np.any(x < 0)):
        raise ValueError(f"Incomplete or invalid ESD: {shape}, {x.shape}")
    return x


def rank_energy(x, rank):
    if not numeric(rank) or int(rank) != rank or not 0 < rank <= len(x) or x.sum() <= 0:
        return None, None
    fraction = float(x[-int(rank):].sum() / x.sum())
    return fraction, math.sqrt(max(0., 1. - fraction))


def spectrum_metrics(x):
    total = float(x.sum())
    p = x[x > 0] / total if total > 0 else np.array([])
    return dict(lambda_max=float(x[-1]), lambda_min=float(x[0]),
                trace=total, mean_eigenvalue=float(x.mean()),
                stable_rank=total / x[-1] if x[-1] > 0 else None,
                effective_rank=float(np.exp(-np.sum(p*np.log(p)))) if len(p) else None,
                resolved_rank=int(np.count_nonzero(x > x[-1]*1e-12)),
                spectral_entropy=float(-np.sum(p*np.log(p))) if len(p) else None)


def fit_spectrum(x, shape, method, backend, omit):
    from weightwatcher import WeightWatcher
    from weightwatcher.WW_sharp_mp import frobenius_erg, sharp_mp_erg
    row = dict(method=method, alpha_kind=LABELS[method],
               D_kind="full_esd_ks" if method == "silverstein" else "conditional_tail_ks",
               requested_backend="cpu" if method == "ww" else backend,
               omitted_top=omit, status="insufficient_modes")
    if len(x)-omit < MIN_MODES[method] or x[-1] <= 0:
        return row
    extra = {}
    options = dict(pl_package=method, plot=False, savefig=False,
                   xmax=-omit if omit else None)
    if method != "ww":
        options.update(matrix_shape=tuple(shape), pl_backend=backend)
        options[method+"_details"] = extra
    start = time.perf_counter()
    try:
        values = WeightWatcher().fit_powerlaw(x.copy(), **options)
        if len(values) != len(NATIVE_FIELDS):
            raise RuntimeError(f"Unexpected fit tuple length {len(values)}")
        row.update(zip(NATIVE_FIELDS, values))
        row.update(extra)
        if method == "ww":
            row["pl_backend_used"] = "cpu"
        elif row["status"] == "success" and row.get("pl_backend_used") != backend:
            raise RuntimeError(f"Unexpected fit backend {row.get('pl_backend_used')}")
        if row["status"] != "success":
            return row
        alpha, k = row["alpha"], row["num_pl_spikes"]
        if not numeric(alpha) or alpha <= 1 or not numeric(k) or int(k) != k or not 0 < k <= len(x)-omit:
            row.update(status="invalid_fit", error="Invalid alpha or fitted rank")
            return row
        retained = int(k)+omit
        row.update(candidate_retained_rank=retained, tail_fraction=float(k/len(x)),
                   retained_fraction=float(retained/len(x)))
        row.update(frobenius_erg(x, retained))
        if method == "ww":
            row["ERG_gap"] = row["ERG_gap_old"]
            row["num_ERG_spikes"] = row["num_ERG_spikes_old"]
        else:
            onset = row.get("silverstein_population_onset") if method == "silverstein" else row.get("sharp_mp_tail_onset")
            if numeric(onset):
                erg = sharp_mp_erg(x, alpha, onset, k, omit_top=omit)
                if method == "silverstein":
                    erg["silverstein_erg_log_scale"] = erg.pop("sharp_mp_erg_log_scale")
                    erg["silverstein_erg_retained"] = erg.pop("sharp_mp_erg_retained")
                row.update(erg)
                row.update(ERG_gap_new=erg["ERG_gap"], num_ERG_spikes_new=erg["num_ERG_spikes"])
            if method == "silverstein" and numeric(row.get("silverstein_empirical_cutoff")):
                e = sharp_mp_erg(x, alpha, row["silverstein_empirical_cutoff"], k, omit_top=omit)
                row.update(ERG_gap_new_empirical_cutoff=e["ERG_gap"],
                           num_ERG_spikes_new_empirical_cutoff=e["num_ERG_spikes"])
        for name, rank in (("candidate", retained), ("erg_old", row.get("num_ERG_spikes_old")),
                           ("erg_new", row.get("num_ERG_spikes_new"))):
            energy, error = rank_energy(x, rank)
            row[name+"_energy_fraction"] = energy
            row[name+"_svd_relative_frobenius_error"] = error
        if numeric(row.get("D")) and 0 <= row["D"] <= 1:
            row["native_confidence_weight"] = row["tail_fraction"]/(row["D"]+.02)
        return row
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        return row
    finally:
        row["fit_seconds"] = time.perf_counter()-start


def holder(weight):
    import torch
    # Assign directly, without initializing a second huge embedding matrix.
    # Linear wrapper also gives tied embedding and other rank-two tensors the
    # same documented WW matrix-analysis path. No training or mutation.
    matrix = weight.detach().to(device="cpu", dtype=torch.float64).contiguous()
    model = torch.nn.Sequential(torch.nn.Linear(matrix.shape[1], matrix.shape[0],
                                bias=False, device="meta", dtype=torch.float64))
    model[0].weight = torch.nn.Parameter(matrix, requires_grad=False)
    return model


@lru_cache(maxsize=64)
def entropy_threshold(length, quantile, draws):
    from weightwatcher.weightwatcher import _mode_entropy
    rng = np.random.default_rng(np.random.SeedSequence([42, int(length)]))
    values = []
    for _ in range(draws):
        v = rng.standard_normal(length)
        v /= np.linalg.norm(v)
        values.append(_mode_entropy(v))
    return float(np.quantile(values, quantile))


def vector_metrics(frame, row, quantile, draws):
    if frame is None:
        return {}
    # WW analyze_vectors returns ascending eigenvalues, and its U/V
    # conventions are those of the extracted Wmat (record actual lengths).
    x = frame["eigenvalue"].to_numpy()
    out = {}
    for side in ("u", "v"):
        length = int(frame[side+"_length"].iloc[0])
        threshold = entropy_threshold(length, quantile, draws)
        out[side+"_length"] = length
        out[side+"_entropy_threshold"] = threshold
        masks = {"all": np.ones(len(x), dtype=bool)}
        if row.get("status") == "success" and numeric(row.get("xmin")):
            masks["tail"] = x >= row["xmin"]
            masks["bulk"] = ~masks["tail"]
        # Cutoff-defined split, not a posterior membership claim.
        for region, mask in masks.items():
            out[region+"_vector_modes"] = int(mask.sum())
            for metric in ("vec_entropy", "loc_ratio", "part_ratio"):
                v = frame[side+"_"+metric].to_numpy()[mask]
                out[f"{region}_{side}_mean_{metric}"] = float(v.mean()) if len(v) else None
                out[f"{region}_{side}_var_{metric}"] = float(v.var()) if len(v) else None
            flags = frame[side+"_vec_entropy"].to_numpy()[mask] > threshold
            out[f"{region}_{side}_high_entropy_count"] = int(flags.sum())
            out[f"{region}_{side}_high_entropy_pct"] = float(100*flags.mean()) if len(flags) else None
    return out


def matrix_data(weight, archived, shape, args):
    from weightwatcher import WeightWatcher
    frame, native = None, {}
    if weight is None:
        if archived is None:
            return None, None, native, "unavailable"
        return validate_esd(archived["eigenvalues"], shape), None, native, "archived_exact_esd"
    model = holder(weight)
    watch = WeightWatcher(model=model)
    if args.vectors:
        frame = watch.analyze_vectors(fit_tail=False, plot=False, svd_method="accurate",
                                      min_evals=1, max_evals=max(shape))
        if len(frame) != min(shape):
            raise RuntimeError(f"WW vector coverage {len(frame)} != {min(shape)}")
        frame = frame.sort_values("eigenvalue", kind="stable").reset_index(drop=True)
        x = validate_esd(frame["eigenvalue"].to_numpy(), shape)
    else:
        x = validate_esd(np.linalg.svd(model[0].weight.detach().numpy(), compute_uv=False)**2, shape)
    if archived is not None:
        ref = validate_esd(archived["eigenvalues"], shape)
        if x.sum() <= 0 or ref.sum() <= 0 or not np.allclose(x/x.sum(), ref/ref.sum(), rtol=2e-3, atol=1e-7):
            raise RuntimeError("Checkpoint ESD disagrees with archived normalized spectrum")
    if args.traps and min(shape) >= 8:
        try:
            # Separate diagnostic from the paired estimator spectra; seed it
            # deterministically and keep every native WW field with prefix.
            import random
            import torch
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            d = watch.analyze(plot=False, svd_method="accurate", min_evals=1,
                              max_evals=max(shape), max_N=max(shape)+1,
                              traps=True, ERG=True, mp_fit=True)
            if len(d) != 1:
                raise RuntimeError(f"Native WW rows: {len(d)}")
            native = {"native_"+k: v for k,v in d.iloc[0].to_dict().items()}
            native["native_metrics_status"] = "ok"
        except Exception as exc:
            native = dict(native_metrics_status="error", native_metrics_error=f"{type(exc).__name__}: {exc}")
    return x, frame, native, "checkpoint_weight"


def merge_metrics(metrics, saved):
    for k, v in saved.items():
        if k in metrics and numeric(v) and numeric(metrics[k]) and not math.isclose(v, metrics[k], rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"Checkpoint/archive metric mismatch: {k}")
        metrics[k] = v


def read_checkpoint(path, step, metrics):
    import torch
    if path is None:
        return {}
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if int(ck["metrics"]["step"]) != step:
        raise ValueError(f"Checkpoint step mismatch: {path}")
    merge_metrics(metrics, ck["metrics"])
    state = ck["model"]
    if not set(NAMES.values()).issubset(state):
        raise ValueError("Missing original 42 backbone weights")
    return state


def source_id(path):
    return None if path is None else {"path": str(path.resolve()), "sha256": sha(path)}


def options_id(args):
    return {k: getattr(args,k) for k in ("backend","omit_top","vectors","traps",
                                         "entropy_quantile","entropy_draws")}


def summarize(rows, metrics, variant, step):
    out = []
    for method in METHODS:
        method_rows = [r for r in rows if r["method"] == method]
        for group in ("backbone","all_matrices","qk",*ROLES):
            subset = [r for r in method_rows if
                      group == "all_matrices" or
                      (group == "backbone" and r["role"] in ROLES) or
                      (group == "qk" and r["role"] in ("Q","K")) or r["role"] == group]
            good = [r for r in subset if r["status"] == "success" and numeric(r.get("alpha"))]
            s = dict(variant=variant, step=step, method=method, alpha_kind=LABELS[method],
                     group=group, expected=len(subset), valid=len(good),
                     interior_valid=sum(not r.get(method+"_alpha_at_bound", False) for r in good))
            s.update({k:v for k,v in metrics.items() if k not in s and not isinstance(v,(dict,list))})
            s["alpha_mean"] = float(np.mean([r["alpha"] for r in good])) if good else None
            for name, weight in (("tail_weighted","tail_fraction"),("confidence_weighted","native_confidence_weight")):
                valid = [r for r in good if numeric(r.get(weight)) and r[weight] > 0]
                s["alpha_"+name] = float(np.average([r["alpha"] for r in valid],weights=[r[weight] for r in valid])) if valid else None
            for k in ("ERG_gap_old","ERG_gap_new","candidate_svd_relative_frobenius_error",
                      "erg_new_svd_relative_frobenius_error","all_u_high_entropy_pct","all_v_high_entropy_pct"):
                vals = [r[k] for r in good if numeric(r.get(k))]
                s[k+"_mean"] = float(np.mean(vals)) if vals else None
                s[k+"_mean_abs"] = float(np.mean(np.abs(vals))) if vals else None
                s[k+"_valid"] = len(vals)
            out.append(s)
    return out


def run(args):
    import torch
    provenance = verify(args.backend)
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(provenance, **options_id(args), script_sha256=sha(Path(__file__)),
                  numpy=np.__version__, torch=str(torch.__version__), python=sys.version,
                  dependencies={name: md.version(name) for name in ("scipy","pandas","powerlaw")},
                  jax=None if args.backend=="cpu" else md.version("jax"))
    manifest = args.out/"config.json"
    if manifest.exists() and read(manifest) != config:
        raise RuntimeError("Output configuration changed; use a fresh --out directory")
    atomic(manifest, config)
    variants = [("full", args.full_run), ("depth", args.depth_run)]
    all_rows, all_summary, all_inventory, best = [], [], [], []
    for variant, root in variants:
        if args.variant not in ("both", variant):
            continue
        if not root.is_dir():
            raise FileNotFoundError(root)
        checkpoints, archives, metrics = inventory(root)
        known_steps = sorted(set(checkpoints) | set(archives))
        if not known_steps:
            raise RuntimeError(f"No checkpoint files or archived spectra: {root}")
        known = [(m["validation_ppl"],step) for step,m in metrics.items()
                 if step > 0 and numeric(m.get("validation_ppl"))]
        saved = [(p,s) for p,s in known if s in checkpoints]
        best.append(dict(variant=variant, best_recorded=min(known) if known else None,
                         best_saved=min(saved) if saved else None))
        if args.steps == "best":
            if not saved:
                raise RuntimeError(f"No saved validation-best checkpoint: {root}")
            steps = [min(saved)[1]]
        elif args.steps == "all":
            steps = known_steps
        else:
            steps = sorted(set(map(int,args.steps.split(","))))
            if not set(steps).issubset(known_steps):
                raise ValueError(f"Requested absent steps: {set(steps)-set(known_steps)}")
        for step in steps:
            cp, ar = checkpoints.get(step), archives.get(step)
            m = dict(metrics.get(step,{}))
            record_dir = args.out/"records"/variant/f"step-{step:08d}"
            record_dir.mkdir(parents=True, exist_ok=True)
            signature = dict(config=config, weights=source_id(cp), archive=source_id(ar))
            done = read(record_dir/"complete.json")
            if done and done["signature"] == signature:
                rows, inv, m = done["rows"], done["inventory"], done["metrics"]
            else:
                state = read_checkpoint(cp, step, m)
                archive = read(ar) if ar else {}
                exact = archive.get("exact_spectra", {})
                old = {r["matrix"]:r for r in archive.get("layers",[])}
                names = dict(EXPECTED)
                # Include extra matrices (e.g. depth attention) with original keys.
                for key,t in state.items():
                    if torch.is_tensor(t) and t.ndim == 2:
                        names.setdefault(key,key)
                inv = [dict(variant=variant,step=step,key=key,shape=list(t.shape),
                            disposition="matrix" if t.ndim==2 else "non_matrix")
                       for key,t in state.items() if torch.is_tensor(t)]
                rows = []
                for key, name in names.items():
                    w = state.get(key)
                    archived = exact.get(name)
                    shape = tuple(w.shape) if w is not None else tuple(archived["shape"]) if archived else None
                    role = name.split("_",1)[1] if name.startswith("L") and name.split("_",1)[0][1:].isdigit() else name
                    block = int(name.split("_",1)[0][1:]) if name.startswith("L") and name.split("_",1)[0][1:].isdigit() else None
                    meta = dict(variant=variant,step=step,matrix=name,parameter=key,role=role,block=block,
                                M=min(shape) if shape else None,N=max(shape) if shape else None,
                                original_shape=list(shape) if shape else None,weights_available=w is not None)
                    meta.update({k:v for k,v in m.items() if k not in meta and not isinstance(v,(dict,list))})
                    previous = old.get(name,{})
                    meta.update({"archived_"+k:v for k,v in previous.items()
                                 if k != "matrix" and not isinstance(v,(dict,list))})
                    receipt = record_dir/(hashlib.sha256(key.encode()).hexdigest()[:20]+".json")
                    saved_row = read(receipt)
                    if saved_row and saved_row["signature"] == signature:
                        rows.extend(saved_row["rows"])
                        continue
                    layer_rows = []
                    try:
                        x, frame, native, source = matrix_data(w, archived, shape, args) if shape else (None,None,{},"unavailable")
                        for method in METHODS:
                            if x is None:
                                row = dict(method=method,alpha_kind=LABELS[method],status="unavailable")
                            else:
                                row = fit_spectrum(x,shape,method,args.backend,args.omit_top)
                                row.update(spectrum_metrics(x))
                                row.update(vector_metrics(frame,row,args.entropy_quantile,args.entropy_draws))
                            layer_rows.append(dict(meta,esd_source=source,**native,**row))
                        # Store the complete exact spectrum and optional per-mode WW diagnostics.
                        payload = dict(signature=signature,rows=layer_rows,eigenvalues=None if x is None else x.tolist(),
                                       vectors=None if frame is None else frame.to_dict("records"))
                    except Exception as exc:
                        layer_rows = [dict(meta,method=method,alpha_kind=LABELS[method],status="error",
                                           error=f"{type(exc).__name__}: {exc}") for method in METHODS]
                        payload = dict(signature=signature,rows=layer_rows)
                    atomic(receipt,payload)
                    rows.extend(clean(layer_rows))
                    print(f"{variant} step {step} {name}: "+", ".join(f"{r['method']}={r['status']}" for r in layer_rows),flush=True)
                atomic(record_dir/"complete.json",dict(signature=signature,rows=rows,inventory=inv,metrics=m))
            all_rows.extend(rows); all_inventory.extend(inv)
            all_summary.extend(summarize(rows,m,variant,step))
            # Durable reports after each checkpoint; per-layer receipts support interrupted resume.
            table(args.out/"layers.csv",all_rows)
            table(args.out/"trajectory.csv",all_summary)
            table(args.out/"parameter_inventory.csv",all_inventory)
            atomic(args.out/"best.json",best)
    errors = [r for r in all_rows if r["status"]=="error" or r.get("native_metrics_status")=="error"]
    atomic(args.out/"coverage.json",dict(rows=len(all_rows),status_counts={s:sum(r["status"]==s for r in all_rows)
           for s in sorted(set(r["status"] for r in all_rows))},errors=len(errors)))
    if errors:
        raise RuntimeError(f"{len(errors)} execution errors; inspect layers.csv and receipts (scientific failed fits are separate)")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--disk",type=Path,default=Path("/mnt/disks/rg-data"))
    p.add_argument("--out",type=Path)
    p.add_argument("--full-run",type=Path)
    p.add_argument("--depth-run",type=Path)
    p.add_argument("--variant",choices=["full","depth","both"],default="full")
    p.add_argument("--backend",choices=["cpu","jax_cpu","gpu","tpu"],default="cpu")
    p.add_argument("--steps",default="all",help="all, best, or comma-separated saved step IDs")
    p.add_argument("--omit-top",type=int,choices=[0,1],default=0)
    p.add_argument("--vectors",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--traps",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--entropy-quantile",type=float,default=.95)
    p.add_argument("--entropy-draws",type=int,default=256)
    p.add_argument("--doctor",action="store_true")
    return p


def main():
    p=parser(); a=p.parse_args()
    if not 0 < a.entropy_quantile < 1 or a.entropy_draws < 64:
        p.error("Require 0 < entropy quantile < 1, at least 64 draws")
    if a.doctor:
        print(json.dumps(verify(a.backend),indent=2)); return
    a.full_run = a.full_run or a.disk/"wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50"
    a.depth_run = a.depth_run or a.disk/"wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50"
    a.out = a.out or a.disk/f"wiki103-29m-ww091-{a.backend}-omit{a.omit_top}"
    # Never write into the training directory; even CLI direct use is read-only.
    for source in (a.full_run,a.depth_run):
        if a.out.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(a.out.resolve()):
            p.error("Output must be separate from training run directories")
    run(a)


if __name__=="__main__":
    main()

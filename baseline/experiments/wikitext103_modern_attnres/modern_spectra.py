"""Fit saved checkpoints in a separate runtime after XLA releases the chips."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch

SEED = 42

def analyze(root, *, native_tpu=False):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "stock_gpt2_sgdm_december_20261204"))
    from metrics import WW_COMMON_OPTIONS, _frame_rows, _normalize_fit, _weightwatcher_analyzer
    if native_tpu:
        from weightwatcher import RMT_Util
        if getattr(RMT_Util._tpu_device, "type", None) != "tpu":
            raise RuntimeError("Native WeightWatcher TPU is unavailable")
    options = dict(WW_COMMON_OPTIONS)
    options["mp_fit"] = False
    if native_tpu:
        options["svd_method"] = "fast"
    summary, layers = [], []
    # Retain all measurements even when the large checkpoint is pruned.
    records = root / 'spectral_records'
    records.mkdir(exist_ok=True)
    for p in sorted(root.glob("step-*.pt")):
        record = records / (p.stem + ".json")
        if record.exists(): continue
        ck = torch.load(p,map_location="cpu",weights_only=True)
        state, scores = ck["model"], ck["metrics"]
        matrices = {}
        for i in range(6):
            prefix=f"layers.{i}."
            for role,key in (("Q","attention.q"),("K","attention.k"),("V","attention.v"),("O","attention.o"),("MLP_GATE","mlp.gate"),("MLP_IN","mlp.up"),("MLP_OUT","mlp.down")):
                matrices[f"L{i}_{role}"]=state[prefix+key+".weight"]
        if not matrices:
            raise ValueError("No NeoX block matrices")
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        frame=_weightwatcher_analyzer(matrices,**options,fix_fingers="clip_xmax")
        found,extra=_frame_rows(frame,list(matrices))
        if extra: raise ValueError("Unexpected WeightWatcher rows")
        weights,products=[],[]
        exact_spectra={}
        layers = []
        for key,w in matrices.items():
            fit=_normalize_fit(found.get(key),"clip_xmax")
            a,d,k,m=fit["alpha"],fit["D"],fit["n_tail"],min(w.shape)
            # Independent host-side exact spectrum, in addition to native WW fits.
            eigenvalues = torch.linalg.svdvals(w.detach().cpu().double()).square().numpy()
            trace = float(eigenvalues.sum())
            prob = eigenvalues / trace if trace > 0 else np.zeros_like(eigenvalues)
            positive = prob[prob > 0]
            spectral = dict(frobenius_norm=math.sqrt(trace),
                spectral_norm=math.sqrt(float(eigenvalues[0])),
                top1_energy=float(prob[0]),top10pct_energy=float(prob[:math.ceil(m/10)].sum()),
                participation_rank=float(1/np.sum(prob**2)) if trace>0 else None,
                entropy_rank=float(np.exp(-np.sum(positive*np.log(positive)))) if trace>0 else None,
                stable_rank=float(trace/eigenvalues[0]) if eigenvalues[0]>0 else None,
                mean_log_trace_normalized_eigenvalue=float(np.log(prob*m).mean()) if np.all(prob>0) else None,
                zero_eigenvalues=int(np.count_nonzero(eigenvalues==0)))
            weight=None
            if fit["status"]=="success" and 0<k<=m:
                weight=(k/m)/(d+.02)
                weights.append(weight); products.append(weight*a)
            layers.append(dict(step=scores["step"],matrix=key,alpha_fixed=a,KS_D=d,k=k,M=m,weight=weight,
                               status=fit["status"],reason=fit["reason"], num_traps=fit["native"].get("num_traps"), ERG_gap=fit.get("ERG_gap"), detX_num=fit["native"].get("detX_num"), num_pl_spikes=fit["native"].get("num_pl_spikes"), rand_num_spikes=fit["native"].get("rand_num_spikes"), native=fit, **spectral))
            exact_spectra[key]=dict(shape=list(w.shape),eigenvalues=eigenvalues.tolist())
        from metrics import json_safe, write_json
        row=dict(**scores,fixed_alpha_conf_k_over_M=math.fsum(products)/math.fsum(weights) if weights else None, valid=len(weights),expected=len(matrices))
        good=[x for x in layers if x["weight"] is not None]
        if good:
            ws=[math.sqrt(x["k"]/x["M"])/(x["KS_D"]+.02) for x in good]
            row["vanilla_alpha"]=math.fsum(x["alpha_fixed"] for x in good)/len(good)
            row["alpha_sqrt_kM_conf"]=math.fsum(w*x["alpha_fixed"] for w,x in zip(ws,good))/math.fsum(ws)
            row["fraction_alpha_lt2"]=sum(x["alpha_fixed"]<2 for x in good)/len(good)
            row["fraction_alpha_gt6"]=sum(x["alpha_fixed"]>6 for x in good)/len(good)
        traps=[x["num_traps"] for x in layers if x["num_traps"] is not None]
        row["num_traps_total"]=math.fsum(traps) if traps else None
        row["num_traps_available"]=len(traps)
        write_json(record, json_safe(dict(summary=row,layers=layers,raw=frame.to_dict(orient="records"),exact_spectra=exact_spectra)))
    summary, layers = [], []
    for record in sorted(records.glob("step-*.json")):
        item=json.loads(record.read_text()); summary.append(item["summary"]); layers.extend(item["layers"])
    for row in layers:
        row.pop("native",None)
    if any(row["expected"] != 42 for row in summary): raise ValueError("Expected 42 matrices")
    if not summary: raise ValueError("No checkpoints to analyze")
    for name,rows in (("layers",layers),("trajectory",summary)):
        with tempfile.NamedTemporaryFile("w",dir=root,delete=False,newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader();writer.writerows(rows)
        os.replace(f.name,root/(name+".csv"))

    if native_tpu and any(row["valid"] == 0 for row in summary):
        raise RuntimeError("A checkpoint has no successful clipped fits. Inspect layers.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--native-tpu", action="store_true")
    args = parser.parse_args()
    analyze(args.run_dir, native_tpu=args.native_tpu)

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
    if native_tpu:
        options["svd_method"] = "fast"
    summary, layers = [], []
    for p in sorted(root.glob("step-*.pt")):
        ck = torch.load(p,map_location="cpu",weights_only=True)
        state, scores = ck["model"], ck["metrics"]
        matrices = {}
        i = 0
        while f"gpt_neox.layers.{i}.attention.query_key_value.weight" in state:
            prefix=f"gpt_neox.layers.{i}."
            w=state[prefix+"attention.query_key_value.weight"]
            heads=json.loads((root/"protocol.json").read_text())["model"]["num_attention_heads"]
            # NeoX packs Q, K, V inside each head.
            for role, part in zip(("Q","K","V"),w.reshape(heads,3,-1,w.shape[1]).unbind(1)):
                matrices[f"L{i}_{role}"]=part.reshape(-1,w.shape[1])
            for role,key in (("O","attention.dense"),("MLP_IN","mlp.dense_h_to_4h"),("MLP_OUT","mlp.dense_4h_to_h")):
                matrices[f"L{i}_{role}"]=state[prefix+key+".weight"]
            i+=1
        if not matrices:
            raise ValueError("No NeoX block matrices")
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        frame=_weightwatcher_analyzer(matrices,**options,fix_fingers="clip_xmax")
        found,extra=_frame_rows(frame,list(matrices))
        if extra: raise ValueError("Unexpected WeightWatcher rows")
        weights,products=[],[]
        for key,w in matrices.items():
            fit=_normalize_fit(found.get(key),"clip_xmax")
            a,d,k,m=fit["alpha"],fit["D"],fit["n_tail"],min(w.shape)
            weight=None
            if fit["status"]=="success" and 0<k<=m:
                weight=(k/m)/(d+.02)
                weights.append(weight); products.append(weight*a)
            layers.append(dict(step=scores["step"],matrix=key,alpha_fixed=a,KS_D=d,k=k,M=m,weight=weight,
                               status=fit["status"],reason=fit["reason"]))
        summary.append(dict(**scores,fixed_alpha_conf_k_over_M=math.fsum(products)/math.fsum(weights) if weights else None,
                            valid=len(weights),expected=len(matrices)))
    if not summary: raise ValueError("No checkpoints to analyze")
    for name,rows in (("layers",layers),("trajectory",summary)):
        with tempfile.NamedTemporaryFile("w",dir=root,delete=False,newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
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

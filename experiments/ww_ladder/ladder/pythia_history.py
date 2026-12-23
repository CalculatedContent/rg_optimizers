"""Optional public EleutherAI training-history recovery. Run once, outside the shard matrix.

    python -m ladder.pythia_history /path/to/pythia-history.csv

Provenance: https://github.com/EleutherAI/pythia#models and Biderman et al.
(2023), https://arxiv.org/abs/2304.01373. The README's partial run map can
point to the earlier 4M-batch v0 runs. Select only the unique finished v2
standard-Pile training run matching each configuration, seed and horizon.
The match is based on published metadata, not a hash of the training run.
Train loss is the logged at-step training statistic, not an independent
re-evaluation of the saved weights. The Pile probe and WikiText probes are
independent measurements. No interpolation, summaries propagated to earlier
steps, inferred run continuations, deduplicated models or re-seeds.
"""
import csv
import json
import math
from pathlib import Path
import sys
import requests

from .plan import RECORDS, describe

# Run id, W&B group, heads, LR, first available step in the finished run.
STANDARD = {
    70: ("32t0zbcs", "v2 70M_1ephjcv4", 8, 1e-3, 1),
    160: ("3mvtbwii", "v2 160M_3j6ymzmx", 12, 6e-4, 1),
    410: ("12j05401", "v2-410m_1dz9o23i", 16, 3e-4, 35001),
}
KEYS = {"train/lm_loss":"train_nll", "validation/lm_loss":"validation_nll",
        "test/lm_loss":"test_nll", "validation/lm_loss_ppl":"validation_ppl",
        "test/lm_loss_ppl":"test_ppl"}


def request(body):
    query = 'query PublicPythia {project(name:"pythia",entityName:"eleutherai"){' + body + '}}'
    response = requests.post("https://api.wandb.ai/graphql", json={"query":query}, timeout=(15,75))
    response.raise_for_status()
    data = response.json()
    if data.get("errors"):
        raise RuntimeError("W&B public history query failed")
    return data["data"]["project"]


def verify(info, run):
    name, group, heads, lr, start = STANDARD[info["size_label_m"]]
    config = run["config"]
    checks = dict(seed=1234, train_batch_size=1024, seq_length=2048, train_iters=143000,
                  num_layers=info["depth"], hidden_size=info["width"], num_attention_heads=heads,
                  lr=lr, min_lr=lr/10, warmup=0.01, precision="fp16",
                  train_data_paths=["/fsx/pile/pile_20B_tokenizer_text_document"])
    if (run["name"] != name or run["group"] != group or run["state"] != "finished"
            or run["historyLineCount"] != 143001 - start
            or run["summary"].get("_step") != 143000
            or any((not math.isclose(config[k], v)) if type(v) is float else (config[k] != v)
                   for k,v in checks.items())):
        raise ValueError(f"Unexpected metadata for {name}")


def public_runs():
    criteria = {"group":{"$regex":"^v2[ -](70M|160M|410m)_"}, "state":"finished",
                "config.seed.value":1234, "config.train_iters.value":143000,
                "summary_metrics.train/lm_loss":{"$gt":0}}
    data = request('runs(first:32,filters:'+json.dumps(json.dumps(criteria))+')'
                   '{pageInfo {hasNextPage} edges {node {name group state historyLineCount config summaryMetrics}}}')["runs"]
    rows = [entry["node"] for entry in data["edges"]]
    if data["pageInfo"]["hasNextPage"] or sorted(r["name"] for r in rows) != sorted(v[0] for v in STANDARD.values()):
        raise ValueError("Recheck W&B source identity before extending the inventory")
    for row in rows:
        row["config"]={k:v.get("value") for k,v in json.loads(row["config"]).items()}
        row["summary"]=json.loads(row.pop("summaryMetrics"))
    return rows


def public_history(name, steps):
    # Ask for at most two neighboring steps per request window and then require
    # an exact _step match. In particular 35001 must never stand in for 35000.
    specs=[dict(keys=["_step","train/lm_loss"],minStep=s,maxStep=s+1,samples=3) for s in steps]
    specs.extend(dict(keys=["_step",k],minStep=0,maxStep=143000,samples=100)
                 for k in KEYS if k != "train/lm_loss")
    payload=json.dumps(list(map(json.dumps,specs)))
    return request('run(name:'+json.dumps(name)+'){sampledHistory(specs:'+payload+')}')["run"]["sampledHistory"]


def build(path, runs, fetch=public_history):
    rows=[]
    for size, (name, group, _, _, first) in STANDARD.items():
        repo=f"EleutherAI/pythia-{size}m"
        refs={r["step"]:describe(r) for r in RECORDS if r["repo"]==repo and r["step"]>0}
        meta=next(i for i in runs if i["name"]==name)
        verify(refs[143000],meta)
        values={s:{} for s in refs if s>=first}
        for segment in fetch(name,sorted(refs)):
            for item in segment:
                step=item["_step"]
                if step not in values:
                    continue
                for source, field in KEYS.items():
                    if source not in item:
                        continue
                    v=item[source]
                    if not math.isfinite(v) or v<=0 or values[step].setdefault(field,v)!=v:
                        raise ValueError(f"Invalid/conflicting history: {name}@{step} {field}")
        for step, losses in sorted(values.items()):
            info=refs[step]
            if "train_nll" not in losses:
                raise ValueError(f"Missing exact training history: {name}@{step}")
            for split in ("validation", "test"):
                loss=losses.get(split+"_nll")
                ppl=losses.get(split+"_ppl")
                if (loss is None)!=(ppl is None) or (loss is not None and not math.isclose(math.log(ppl),loss,abs_tol=1e-5)):
                    raise ValueError(f"Inconsistent evaluation: {name}@{step} {split}")
            if step==143000 and any(not math.isclose(meta["summary"][k],losses[v],abs_tol=1e-6) for k,v in KEYS.items()):
                raise ValueError(f"Final-step summary mismatch in {name}")
            rows.append(dict(uid=info["uid"],repo=repo,sha=info["sha"],revision=info["revision"],
                             size_label_m=size,seed=info["seed"],training_seed=1234,step=step,
                             nominal_tokens=info["nominal_tokens"], **losses,
                             train_ppl_from_nll=math.exp(losses["train_nll"]),
                             wandb_group=group,wandb_run=name,
                             source=f"https://wandb.ai/eleutherai/pythia/runs/{name}",
                             match_basis="unique_finished_v2_config_and_exact_step"))
    dest=Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=[*rows[0].keys(),"validation_nll","validation_ppl","test_nll","test_ppl"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__=="__main__":
    records=build(sys.argv[1], public_runs())
    print({k:sum(k in r for r in records) for k in KEYS.values()})

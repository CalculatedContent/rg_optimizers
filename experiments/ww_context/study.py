"""SmolLM2 context study. The sampling plan is frozen before any forward pass."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ww_standard"))
import campaign
from resolve import resolve, download

ROOT = Path("results")
MODELS = [
    ("smollm2", "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"),
    ("smollm2", "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints"),
]
SPEC = dict(dataset="Salesforce/wikitext", revision="b08601e04326c79dfdd32d625aee71d232d685c3",
            file="wikitext-2-raw-v1/test-00000-of-00001.parquet", column="text")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.temp')
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def plan():
    if (ROOT/'plan.json').exists():
        raise RuntimeError("Cannot replace a frozen plan")
    rows, errors, inventory = [], {}, {}
    for family, repo in MODELS:
        try:
            subset = resolve(repo, family, inventory)
            steps = [r["step"] for r in subset]
            assert steps == sorted(set(steps)) and min(steps) > 0
            assert steps == inventory[repo]["selected"]
            cadence = 240000 if "135M" in repo else 160000
            count = 8 if "135M" in repo else 16
            if inventory[repo]["steps"] != [cadence * j for j in range(1,count+1)]:
                raise ValueError("Unexpected releases, inspect the saved inventory")
            assert len(set(r["weight_sha256"] for r in subset)) == len(subset)
            print('PINNED', repo, len(subset), 'of', subset[0]['available'], steps, flush=True)
            rows.extend(subset)
        except Exception as e:
            errors[repo] = campaign.error(e)
            print("PLAN_ERROR", repo, errors[repo], flush=True)
    dump(ROOT/'inventory.json', inventory)
    dump(ROOT/'plan.json', rows)
    dump(ROOT/'plan_errors.json', errors)
    dump(ROOT/'test.json', SPEC)
    print("PLANNED", len(rows), "errors",len(errors))


def directory(row):
    return ROOT/'records'/(row['repo'].split('/')[-1]+'-'+str(row['step']))


def collect(row, dest, previous):
    import torch
    import pandas as pd
    from adapter import load_model
    meta = {k:v for k,v in row.items() if k != 'files'}
    meta.update(code=os.environ.get('GITHUB_SHA','local'), ww_commit=campaign.WW,
                context=256, preflight='skipped', issues=[], rows=0)
    name = row['repo'].split('/')[-1]
    try:
        with tempfile.TemporaryDirectory() as td:
            p = download(row, td)
            for key,filename in [('tokenizer','tokenizer.json'),('config','config.json')]:
                meta[key+'_sha256'] = hashlib.sha256((p/filename).read_bytes()).hexdigest()
            model,tok,projections = load_model(p,row['family'])
        meta.update(n_layers=model.config.num_hidden_layers, parameters=sum(p.numel() for p in model.parameters()),
                    architecture=model.config.model_type, model=name, bos='', nominal_M=sum(p.numel() for p in model.parameters())/1e6,
                    unit="step")
        for attempt in range(3):
            try:
                score=campaign.score_split(model,tok,meta,SPEC)
                break
            except (OSError,TimeoutError):
                if attempt==2: raise
                time.sleep(3*(attempt+1))
        campaign.check_score(score, 256)
        keys = (score["target_sha"],score["labels_sha"],meta["tokenizer_sha256"])
        if previous.setdefault(name,keys) != keys:
            raise ValueError('Evaluation inputs or tokenizer changed within run')
        meta.update(test=score, preflight="passed")
        dump(dest/"record.json",meta)
        print('PPL_PASS',name,row['step'],score['ppl'],score['labels_sha'][:12],flush=True)
        from contextprobe import paired_context
        text = campaign.cached_text(json.dumps(SPEC,sort_keys=True))
        meta["paired"] = paired_context(model, tok, text, score)
        dump(dest/"record.json",meta)
        print("CONTEXT_PASS", name, row['step'], meta["paired"]["gain_nats"], flush=True)
        # The shared analyzer does the first SVD only after all checks above.
        torch.set_num_threads(1)
        meta['rows'] = campaign.analyze_matrices(meta,model,lambda _: projections,dest,meta['issues'])
        frame=pd.read_parquet(dest/'metrics.parquet')
        frame=frame.rename(columns={'ww_block':'block','ww_role':'role','ww_estimator':'estimator'})
        frame.to_csv(dest/'metrics.csv',index=False)
        (dest/'metrics.parquet').unlink()
        print('RESULT',name,row['step'],score['ppl'],meta['rows'],len(meta["issues"]),flush=True)
    except Exception as e:
        meta['error']=campaign.error(e)
        print('CHECKPOINT_ERROR', name, row['step'],meta['error'],flush=True)
        traceback.print_exc(limit=4)
    dump(dest/'record.json',meta)
    return bool(meta.get('rows') and not meta.get('error'))


def run(i, start, stop):
    import gc
    rows=json.loads((ROOT/'plan.json').read_text())
    family,repo = MODELS[i]
    previous={}
    subset=[r for r in rows if r['repo']==repo][start:stop]
    print('MODEL',repo,len(subset),flush=True)
    for row in subset:
        dest=directory(row)
        if (dest/'record.json').exists():
            saved=json.loads((dest/'record.json').read_text())
            if saved.get('sha')!=row['sha']:raise ValueError('Pinned revision differs')
            if saved.get('test') and saved.get('paired') and saved.get('rows') and not saved.get('error') and (dest/'metrics.csv').is_file():
                campaign.check_score(saved['test'],256)
                previous[saved['model']]=(saved['test']['target_sha'],saved['test']['labels_sha'],saved['tokenizer_sha256'])
                print('KEEP',row['tag'])
                continue
        dest.mkdir(parents=True,exist_ok=True)
        collect(row,dest,previous)
        gc.collect()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('job',choices=['plan','0','1'])
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stop',type=int,default=None)
    args=ap.parse_args()
    job=args.job
    if job=='plan': plan()
    else: run(int(job), args.start, args.stop)

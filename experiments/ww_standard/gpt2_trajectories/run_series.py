"""Use the ladder protocol and the five-model summary schema for two frozen trajectories."""
import csv
import json
import os
import sys
import hashlib
import tempfile
import shutil
import traceback
import math
from pathlib import Path
from prepare import ROOT, seal, dump, table, sha
import campaign as c

BASE=ROOT/'series'
PLAN=list(csv.DictReader((BASE/'plan.csv').open()))
SPEC=json.loads((ROOT/'results/protocol/inputs.json').read_text())
assert len(PLAN)==len(set(r['expected_lfs'] for r in PLAN))==21
assert SPEC['ww']==c.WW==os.environ['WW_REF']


def folder(p):
    return BASE/p['model']/(p['unit']+'-'+p['tag'])


def verify(p):
    dest=folder(p)
    for line in (dest/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1)
        assert sha(dest/k)==h
    r=json.loads((dest/'record.json').read_text())
    assert r['weights_sha256']==p['expected_lfs'] and r['sha']==p['sha'] and r['tag']==p['tag']
    c.check_score(r['test'],256)
    return r


def run(p,gate=False):
    import measure,torch,extra
    from huggingface_hub import hf_hub_download
    import numpy as np
    import gpt2_five as pilot
    import pandas as pd
    torch.set_num_threads(1)
    dest=folder(p)
    root=dest.parent
    root.mkdir(parents=True,exist_ok=True)
    if (dest/'SHA256SUMS').exists():
        r=verify(p)
        print('VERIFIED SAVED',dest,flush=True)
        if gate and not (root/'preflight.json').exists():
            raise ValueError('Missing original preflight')
        return
    assert not dest.exists()
    r=dict(p,family='GPT2-pretraining',nominal_M='124',subdir='',step=int(p['step']),
           bos='',bosspec='',token_repo='',token_sha='',token_dir='',context='256',
           raw=p['filename'] if p['model']=='submarat' else '',ww_commit=c.WW,
           workflow=os.environ['GITHUB_RUN_ID'],code=os.environ['GITHUB_SHA'])
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        if r['raw']:
            assert r['repo']==extra.SUBMARAT
            path=Path(hf_hub_download(r['repo'],r['raw'],revision=r['sha'],local_dir=tmp/'weights',token=False))
            assert path.stat().st_size==int(p['size']) and pilot.digest(path)==p['expected_lfs']
            r['weights_sha256']=p['expected_lfs']
            model,tok=extra.load(r['repo'],path,tmp)
            r.update(architecture='gpt2',tok_source=extra.GPT2_META[0]+'@'+extra.GPT2_META[1],
                tokenizer_sha256=pilot.digest(tmp/'aux/tokenizer.json'),config_sha256=pilot.digest(tmp/'aux/config.json'))
            projections=measure.projections
        else:
            assert r['repo']=='psychometrics-ai/seedling-124m-gpt2'
            model,tok,projections=measure.load(r,tmp)
        cfg=model.config
        assert r['architecture']=='gpt2' and (cfg.n_layer,cfg.n_head,cfg.n_embd)==(12,12,768)
        assert r['weights_sha256']==p['expected_lfs'] and cfg.n_positions>=256
        r['params']=sum(t.numel() for t in model.parameters())
        r['test']=c.score_split(model.eval(),tok,r,SPEC['dataset'])
        sc=r['test']
        c.check_score(sc,256)
        print('TEST',p['model'],p['tag'],sc['loss'],sc['ppl'],sc['labels_sha'],flush=True)
        if gate:
            dump(root/'preflight.json',r)
            return
        ref=json.loads((root/'preflight.json').read_text())
        assert all(sc[k]==ref['test'][k] for k in ['labels_sha','target_sha','window_starts'])
        if ref['tag']==p['tag']:
            assert math.isclose(sc['loss'],ref['test']['loss'],rel_tol=1e-6)
        # Use the legacy report writer in an isolated folder with a single row.
        with tempfile.TemporaryDirectory(dir=root) as staging:
            outer=Path(staging)
            out=outer/'one'
            out.mkdir()
            dump(out/'score.json',r)
            issues=[]
            c.analyze_matrices(r,model,projections,out,issues)
            r['issues']=issues
            df=pd.read_parquet(out/'metrics.parquet')
            assert c.check_inventory(r,df)==50 and len(df)==172
            assert df.num_traps.notna().all() and df.groupby('ww_estimator').alpha.max().min()>1
            assert df.groupby(['ww_block','ww_role']).num_traps.nunique().eq(1).all()
            df.to_csv(out/'matrices.csv',index=False)
            dump(out/'record.json',r)
            pilot.OUT=outer
            pilot.REPOS=[r['repo']]
            pilot.report()
            shutil.move(outer/'summary.csv',out/'summary.csv')
            seal(out)
            out.rename(dest)
            verify(p)


def summary():
    rows=[]
    for p in PLAN:
        dst=folder(p)
        row=dict(p,status='pending',path=dst.relative_to(BASE).as_posix(),first_point=p['tag'] in ('2000','0'),
                 loss='',ppl='',labels_sha='',mle_fits='',slope_mp_fits='',native_traps='')
        if (dst/'SHA256SUMS').exists():
            r=verify(p)
            metrics=list(csv.DictReader((dst/'matrices.csv').open()))
            assert len(metrics)==172
            row.update(status='saved',loss=r['test']['loss'],ppl=r['test']['ppl'],labels_sha=r['test']['labels_sha'],
                       mle_fits=sum(a['status']=='success' and a['ww_estimator']=='MLE' for a in metrics),
                       slope_mp_fits=sum(a['status']=='success' and a['ww_estimator']=='Slope-MP' for a in metrics),
                       native_traps=sum(int(float(a['num_traps'])) for a in metrics if a['ww_scope']=='native' and a['ww_estimator']=='MLE'))
        elif (dst.parent/(dst.name+'.error.txt')).exists():
            row['status']='failed'
        elif (dst.parent/'preflight.error.txt').exists():
            row['status']='blocked'
        rows.append(row)
    table(BASE/'checkpoints.csv',list(rows[0]),rows)
    seal(BASE)
    print('SAVED',sum(r['status']=='saved' for r in rows),'OF',len(rows))
    return rows


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd in ['summary','audit']:
        done=summary()
        if cmd=='audit':
            assert all(r['status']=='saved' for r in done)
            for model in ('seedling','submarat'):
                assert len(set(r['labels_sha'] for r in done if r['model']==model))==1
    else:
        p=PLAN[int(sys.argv[2])]
        dest=folder(p)
        err=dest.parent/('preflight.error.txt' if cmd=='gate' else dest.name+'.error.txt')
        try:
            run(p,cmd=='gate')
            err.unlink(missing_ok=True)
        except Exception:
            err.parent.mkdir(exist_ok=True)
            err.write_text(traceback.format_exc())
            raise

"""Run from this directory after extracting the 5 measured artifacts to results/."""
from pathlib import Path
import sys, hashlib, json, itertools
import numpy as np
import pandas as pd

ROOT=Path('results')
OUT=Path('tables')
ARMS=['guard','neutral','random','language','matched_lm']
STEPS=[1,4,16,64,128,256,512,1024]
SEEDS=range(1340,1345)
ROLES=['Q','K','V','O','FC1','FC2']

def save(df,name):
    df.to_csv(OUT/f'{name}.csv',index=False,float_format='%.10g')

def read():
    blobs={}
    checks=[]
    for seed in SEEDS:
        d=ROOT/str(seed)
        prov=json.loads((d/'provenance.json').read_text())
        for file,digest in prov['hashes'].items():
            assert hashlib.sha256((d/file).read_bytes()).hexdigest()==digest, file
        meta=json.loads((d/'manifest.json').read_text())['checkpoints'][0]
        assert meta['seed']==seed
        assert abs(meta['validation_ppl']-meta['expected_validation_ppl'])<1e-4
        checks.append(dict(**meta,**{k:v for k,v in prov.items() if k!='hashes'}))
        m=pd.read_csv(d/'metrics.csv')
        s=pd.read_csv(d/'spectra.csv')
        assert (m.seed==seed).all() and (s.seed==seed).all() and (m.base_sha256==meta['state_sha256']).all()
        assert len(m)==45 and set(zip(m.arm,m.step))==set(itertools.product(ARMS,[0]+STEPS))
        assert len(s)==2106 and (s.ww_version=='0.9.4').all()
        keys=set(itertools.product(ARMS,STEPS,['W','dW']))|{('base',0,'W')}
        pairs=set(itertools.product(range(4),ROLES))|{(-1,'WTE'),(-1,'WPE')}
        assert set(zip(s.arm,s.step,s.kind,s.block,s.role))=={a+b for a,b in itertools.product(keys,pairs)}
        assert np.isfinite(m.select_dtypes('number')).all().all()
        assert len(set(m[m.step==0].test_lm_ppl))==1
        ds=json.loads((d/'dataset.json').read_text())
        for split,n in [('train',512),('val',256),('test',256)]:
            assert len(ds[split])==n
            for arm in ARMS[:3]: assert sum(r[arm]=='A' for r in ds[split])==n//2
        blobs[seed]=(m,s)
    return pd.concat([t[0] for t in blobs.values()],ignore_index=True),pd.concat([t[1] for t in blobs.values()],ignore_index=True),pd.DataFrame(checks)


def summary(m,s):
    s=s.copy()
    for suffix in ['slope','mle']:
        a=s['alpha_'+suffix]
        s['low_'+suffix]=(a<2).astype(float).where(a.notna())
    s['joint']=((s.alpha_slope<2)&(s.traps>=3)).astype(float).where(s.alpha_slope.notna()&s.traps.notna())
    s['interior20']=s.low_slope.where((s.k_slope>=20)&~s.slope_bound.fillna(True).astype(bool))
    x=s[s.block>=0].copy()
    g=x.groupby(['arm','kind','step','block'])
    b=g.agg(total=('role','size'),valid=('alpha_slope','count'),low_n=('low_slope','sum'),low=('low_slope','mean'),
            median_slope=('alpha_slope','median'),mean_slope=('alpha_slope','mean'),
            median_mle=('alpha_mle','median'),mle_valid=('alpha_mle','count'),low_mle=('low_mle','mean'),
            interior20_n=('interior20','count'),interior20_low=('interior20','mean'),
            mean_traps=('traps','mean'),max_traps=('traps','max'),joint_n=('joint','sum'),
            mean_sr=('stable_rank','mean'),median_sr=('stable_rank','median'),median_k=('k_slope','median'),
            at_bound=('slope_bound','sum'),converged=('slope_converged','sum')).reset_index()
    save(b,'block')
    save(x.groupby(['arm','kind','step','block','role'])[['alpha_slope','alpha_mle','low_slope','low_mle','traps','stable_rank','frobenius','k_slope']].mean().reset_index(),'by_role')
    per=x.groupby(['seed','arm','kind','step','block'])[['low_slope','low_mle','interior20','alpha_slope','alpha_mle','traps','stable_rank']].mean().reset_index()
    save(per,'per_seed')
    contrasts=[]
    for kind in ['W','dW']:
        for key in ['low_slope','low_mle','interior20','alpha_slope','alpha_mle','traps','stable_rank']:
            w=per[(per.kind==kind)&(per.step>0)].pivot(index=['seed','step'],columns=['arm','block'],values=key)
            diffs=pd.DataFrame({a:w[a,3]-w[a,0] for a in ARMS})
            diffs['guard_minus_neutral']=diffs.guard-diffs.neutral
            diffs['kind']=kind
            diffs['metric']=key
            contrasts.append(diffs.reset_index())
    c=pd.concat(contrasts,ignore_index=True)
    save(c,'contrast_last_minus_first')
    save(m.groupby(['arm','step']).mean(numeric_only=True).drop(columns='seed').reset_index(),'training_mean')
    cl=m[m.arm.isin(ARMS[:3])]
    best=cl.loc[cl.groupby(['seed','arm']).val_loss.idxmin()]
    clb=best.merge(cl[cl.step==1024],on=['seed','arm'],suffixes=('_best','_final'))
    save(clb,'validation_selected')
    print('Paired primary contrast, proportions')
    print(c.query('step==1024 and kind=="dW" and metric=="low_slope"').round(4).to_string(index=False))
    print('Full and update matrices at 1024')
    print(b.query('step in [0,1024]').round(3).to_string(index=False))
    print('Training trajectory')
    print(m.groupby(['arm','step'])[['train_acc','val_acc','test_acc','train_loss','val_loss','test_loss','test_lm_ppl']].mean().round(4))
    print('Selected by validation')
    print(clb.groupby('arm')[['step_best','val_loss_best','val_loss_final','test_acc_best','test_acc_final','test_loss_best','test_loss_final']].mean().to_string())
    print('All layers',s[['alpha_slope','alpha_mle','traps','stable_rank']].count().to_dict())

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    m,s,records=read()
    save(records,'checkpoints')
    save(m,'metrics')
    summary(m,s)

#!/usr/bin/env python3
"""Read-only decomposition of SGDM Shakespeare confidence-tail average drift.

No training, refitting, hyperparameter selection, or modification of source data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st

from scipy.stats import t

ROOT=Path(__file__).resolve().parent
DEFAULT_SOURCE=ROOT.parent/'downloaded_inputs/data/raw/sgdm/runs'
SEEDS=list(range(1340,1345))
EXPECTED={1340:'72275689247a54d4f3b40ccdfe0f46c4f0d8c506',1341:'9b93d0fd17c104602e62427518021c437f097066',1342:'d2293fc626f9143dd8cc307626dcc21cc87d11a9',1343:'890ad00ee04fcbcf294878603c82373b71b1f779',1344:'575d18989b98862d98e971805a664efcbeedd357'}
COMMIT='23ba932c01d63653985c28ef9df5ef3804ee4297'

def stats(v):
    v=list(v);m=st.mean(v);sd=st.stdev(v) if len(v)>1 else None
    h=float(t.ppf(.975,len(v)-1))*sd/math.sqrt(len(v)) if len(v)>1 else None
    return dict(n=len(v),mean=m,sample_sd=sd,ci95_half=h,ci95_low=m-h if h is not None else None,ci95_high=m+h if h is not None else None,min=min(v),max=max(v))

def family(name):
    if 'wte' in name:return 'Token embedding'
    if 'wpe' in name:return 'Position embedding'
    if 'attn.c_attn' in name:return 'QKV'
    if 'attn.c_proj' in name:return 'Attention output'
    if 'mlp.c_fc' in name:return 'MLP expansion'
    if 'mlp.c_proj' in name:return 'MLP projection'
    raise ValueError(name)

def block(name):
    m=re.search(r'\.h\.(\d+)\.',name)
    return 'Block '+str(int(m.group(1))+1) if m else 'Embeddings'

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def aggregate(rows,group_keys,value_keys):
    groups={}
    for r in rows:
        key=tuple(r[k] for k in group_keys);groups.setdefault(key,[]).append(r)
    out=[]
    for key,group in groups.items():
        row=dict(zip(group_keys,key))
        for k in value_keys:
            for suffix,v in stats(r[k] for r in group).items():row[k+'_'+suffix]=v
        out.append(row)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,default=DEFAULT_SOURCE);args=ap.parse_args()
    provenance=[];layers=[];models=[];by_seed_step={}
    for seed in SEEDS:
        path=args.source/f'seed_{seed}/sgdm/seed_{seed}/result.json';raw=path.read_bytes()
        blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest();assert blob==EXPECTED[seed]
        d=json.loads(raw);assert d['completed'] and len(d['history'])==41
        provenance.append(dict(seed=seed,git_blob_sha=blob,sha256=hashlib.sha256(raw).hexdigest(),archive_commit=COMMIT))
        for h in d['history']:
            step=h['step'];ms=h['alpha']['matrices'];assert len(ms)==18
            assert len({m['matrix'] for m in ms})==18 and all(m['matrix']!='lm_head.weight' for m in ms)
            fits=[]
            for m in ms:
                assert len(m['fits'])==1;f=m['fits'][0];assert f['status']=='success'
                a,D,n=f['alpha'],f['D'],f['num_pl_spikes'];w=math.sqrt(n)/(D+.02)
                fits.append(dict(seed=seed,step=step,matrix=m['matrix'],family=family(m['matrix']),block=block(m['matrix']),
                                 alpha=a,D=D,n_tail=n,xmin=f['xmin'],xmax=f['xmax'],num_evals=f['num_evals'],
                                 span_decades=math.log10(f['xmax']/f['xmin']),weight=w))
            sw=sum(f['weight'] for f in fits)
            for f in fits:
                f['p']=f['weight']/sw;f['contribution']=f['p']*f['alpha'];f['departure_from_2']=f['p']*(f['alpha']-2)
            avg=sum(f['contribution'] for f in fits);by_seed_step[seed,step]={f['matrix']:f for f in fits}
            for f in fits:
                f['loo_alpha']=(avg-f['contribution'])/(1-f['p']);f['loo_shift']=f['loo_alpha']-avg
            for f in fits: layers.append(f)
            model=dict(seed=seed,step=step,alpha=avg,effective_layer_count=1/sum(f['p']**2 for f in fits),
                       max_layer_weight=max(f['p'] for f in fits),weighted_layer_sd=math.sqrt(sum(f['p']*(f['alpha']-avg)**2 for f in fits)),
                       alpha_gt6_count=sum(f['alpha']>6 for f in fits),alpha_gt6_weight=sum(f['p'] for f in fits if f['alpha']>6),
                       alpha_gt6_contribution=sum(f['contribution'] for f in fits if f['alpha']>6),
                       alpha_gt6_departure=sum(f['departure_from_2'] for f in fits if f['alpha']>6),
                       tail_lt10_count=sum(f['n_tail']<10 for f in fits),tail_lt10_weight=sum(f['p'] for f in fits if f['n_tail']<10),
                       span_lt_half_decade_count=sum(f['span_decades']<.5 for f in fits),span_lt_half_decade_weight=sum(f['p'] for f in fits if f['span_decades']<.5),
                       above2_weight=sum(f['p'] for f in fits if f['alpha']>2),below2_weight=sum(f['p'] for f in fits if f['alpha']<2),
                       positive_departure=sum(f['departure_from_2'] for f in fits if f['alpha']>2),negative_departure=sum(f['departure_from_2'] for f in fits if f['alpha']<2))
            for label,keep in [('no_embeddings',lambda f:f['block']!='Embeddings'),('no_block1',lambda f:f['block']!='Block 1'),
                               ('no_alpha_gt6',lambda f:f['alpha']<=6),('tail_at_least10',lambda f:f['n_tail']>=10)]:
                chosen=[f for f in fits if keep(f)]
                model[label+'_alpha']=sum(f['weight']*f['alpha'] for f in chosen)/sum(f['weight'] for f in chosen)
            models.append(model)
    decomp=[];model_decomp=[]
    for seed in SEEDS:
        old=by_seed_step[seed,8000];new=by_seed_step[seed,20000]
        within=raw_rw=center_rw=0
        for name,x in old.items():
            y=new[name];v=.5*(x['p']+y['p'])*(y['alpha']-x['alpha'])
            wr=.5*(x['alpha']+y['alpha'])*(y['p']-x['p'])
            wc=.5*(x['alpha']+y['alpha']-4)*(y['p']-x['p'])
            r=dict(seed=seed,matrix=name,family=x['family'],block=x['block'],
                   alpha_8000=x['alpha'],alpha_20000=y['alpha'],alpha_change=y['alpha']-x['alpha'],
                   p_8000=x['p'],p_20000=y['p'],p_change=y['p']-x['p'],within_alpha_change=v,
                   reweighting_raw=wr,reweighting_centered_2=wc,
                   raw_contribution_change=y['contribution']-x['contribution'],
                   departure_2_change=y['departure_from_2']-x['departure_from_2'],
                   n_tail_8000=x['n_tail'],n_tail_20000=y['n_tail'],D_8000=x['D'],D_20000=y['D'],
                   xmin_8000=x['xmin'],xmin_20000=y['xmin'],xmin_ratio=y['xmin']/x['xmin'],
                   span_decades_8000=x['span_decades'],span_decades_20000=y['span_decades'])
            assert abs(v+wr-r['raw_contribution_change'])<1e-12
            assert abs(v+wc-r['departure_2_change'])<1e-12
            decomp.append(r);within+=v;raw_rw+=wr;center_rw+=wc
        A=sum(x['contribution'] for x in old.values());B=sum(x['contribution'] for x in new.values())
        model_decomp.append(dict(seed=seed,alpha_8000=A,alpha_20000=B,change=B-A,within_alpha_change=within,reweighting=raw_rw,
                                 held_8000_weights_at20000=sum(old[name]['p']*new[name]['alpha'] for name in old),
                                 held_20000_weights_at8000=sum(new[name]['p']*old[name]['alpha'] for name in old)))
        assert abs(raw_rw-center_rw)<1e-12 and abs(within+raw_rw-(B-A))<1e-12
    family_rows=[]
    for (seed,step),group in by_seed_step.items():
        if step not in (2000,8000,20000):continue
        for typ in ['family','block']:
            for name in sorted(set(f[typ] for f in group.values())):
                fs=[f for f in group.values() if f[typ]==name];p=sum(f['p'] for f in fs)
                family_rows.append(dict(seed=seed,step=step,group_type=typ,group=name,n_layers=len(fs),weight_share=p,
                                        conditional_weighted_alpha=sum(f['contribution'] for f in fs)/p,
                                        model_contribution=sum(f['contribution'] for f in fs),
                                        departure_from_2=sum(f['departure_from_2'] for f in fs)))
    family_decomp=[]
    for seed in SEEDS:
        for typ in ['family','block']:
            for name in sorted(set(r[typ] for r in decomp)):
                rs=[r for r in decomp if r['seed']==seed and r[typ]==name]
                family_decomp.append(dict(seed=seed,group_type=typ,group=name,
                                          **{key:sum(r[key] for r in rs) for key in ['within_alpha_change','reweighting_raw','reweighting_centered_2','raw_contribution_change','departure_2_change']}))
    selected_layers=[r for r in layers if r['step'] in (2000,8000,20000)]
    layer_summary=aggregate(selected_layers,['step','matrix','family','block'],['alpha','p','contribution','departure_from_2','n_tail','D','span_decades','loo_alpha','loo_shift'])
    decomp_keys=['alpha_change','p_change','within_alpha_change','reweighting_raw','reweighting_centered_2','raw_contribution_change','departure_2_change']
    decomp_summary=aggregate(decomp,['matrix','family','block'],decomp_keys)
    for r in decomp_summary:
        rs=[x for x in decomp if x['matrix']==r['matrix']]
        r['n_positive_departure_change']=sum(x['departure_2_change']>0 for x in rs)
        r['n_positive_alpha_change']=sum(x['alpha_change']>0 for x in rs)
    fs=aggregate(family_rows,['step','group_type','group'],['weight_share','conditional_weighted_alpha','model_contribution','departure_from_2'])
    fds=aggregate(family_decomp,['group_type','group'],['within_alpha_change','reweighting_raw','reweighting_centered_2','raw_contribution_change','departure_2_change'])
    model_summaries={str(step):{k:stats(r[k] for r in models if r['step']==step) for k in models[0] if k not in ('seed','step')} for step in (2000,8000,20000)}
    model_ds={k:stats(r[k] for r in model_decomp) for k in model_decomp[0] if k!='seed'}
    loo_drift=[]
    for name in by_seed_step[1340,8000]:
        ds=[by_seed_step[s,20000][name]['loo_alpha']-by_seed_step[s,8000][name]['loo_alpha'] for s in SEEDS]
        loo_drift.append(dict(matrix=name,family=family(name),block=block(name),**stats(ds)))
    outputs={'layer_measurements.csv':layers,'model_measurements.csv':models,'layer_endpoints_summary.csv':layer_summary,
             'decomposition_per_seed_layer.csv':decomp,'decomposition_per_layer_summary.csv':decomp_summary,
             'decomposition_per_seed_model.csv':model_decomp,'group_endpoints_per_seed.csv':family_rows,
             'group_endpoints_summary.csv':fs,'group_decomposition_per_seed.csv':family_decomp,
             'group_decomposition_summary.csv':fds,'leave_one_out_drift.csv':loo_drift}
    for name,rows in outputs.items():write_csv(ROOT/name,rows)
    audit=dict(provenance=provenance,source_commit=COMMIT,n_seeds=5,n_steps=41,n_matrix_fits=3690,
               estimator='Ordinary alpha weighted by sqrt(n_tail)/(D+.02), normalized within each model, 18unique matrices, tied embedding once',
               model_summaries=model_summaries,decomposition_summary=model_ds,
               symmetric_decomposition='Delta A=sum(mean(p0,p1)*Delta alpha)+sum(mean(alpha0,alpha1)*Delta p)',
               centered_decomposition='Delta(p*(alpha-2))=mean(p)*Delta alpha + mean(alpha-2)*Delta p. Centering does not change total reweighting because sum Delta p=0, but does change individual layer attributions.',
               uncertainty='95% Student-t confidence intervals across5seedstatistics,df4; layers are not independent replicates',
               diagnostics_only='LOO, embeddings/block exclusions, alpha>6 and n_tail<10 exclusions are sensitivity diagnostics, never selected or adopted to enforce2.',
               training_updates_performed=0,new_fits_performed=0)
    (ROOT/'summary.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(model_summaries=model_summaries,decomposition_summary=model_ds),indent=2))

if __name__=='__main__':main()

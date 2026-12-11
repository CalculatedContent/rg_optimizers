"""Refit the fixed Sharp MP protocol, without an alpha=2 objective, to each weight spectrum."""
import os,sys,json,hashlib,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import grid
config=('sharp','effective','free','survival_slope')
def fit(item):
    key, (N,spectrum)=item
    lam=np.array(spectrum,dtype=float);M=len(lam)
    assert np.isfinite(lam).all() and np.all(np.diff(lam)<=0) and lam[-1]>=0
    x=lam[1:]
    fit=grid.fit(x,(M-1,N),config)
    row=dict(M=M,N=N,fit_M=M-1,omitted_lambda=lam[0],spectrum_sha256=key)
    if not fit:return key,dict(row,status='insufficient_rank')
    for k in ['alpha','converged','score','q','bulk_mean','tail_onset','tail_weight','slope_rmse','cdf_rmse','bulk_weighted_ks','overlap','expected_tail_count']:
        row[k]=fit[k]
    a=row['alpha']
    boundary=(a<=1.02001 or a>=6.49999)
    ids=fit['posterior_indices']; k=len(ids)
    row.update(status='unresolved' if not fit['converged'] else 'bound' if boundary else 'ok',k=k,k_over_M=k/M,selected_ranks=json.dumps([i+2 for i in ids]),Q_eff=1/row['q'],tail_energy=x[ids].sum()/lam.sum())
    gauge=lam.mean()
    def rank_gap(g,tag):
        if not np.isfinite(g) or g<=0:return
        pos=x[x>lam[0]*1e-12]
        tr=np.cumsum(np.log(pos/g))
        ix=np.flatnonzero((tr[:-1]>=0)&(tr[1:]<0))
        row['gauge_'+tag]=g
        if len(ix):
            j=int(ix[0]);rank=j+1 if abs(tr[j])<=abs(tr[j+1]) else j+2
            row.update({f'erg_rank_{tag}':rank,f'erg_gap_{tag}':rank-k,f'erg_abs_gap_{tag}':abs(rank-k)})
    rank_gap(gauge,'fixed')
    rank_gap(np.e*fit['tail_onset'],'e_onset')
    return key,row

def role(matrix):
    if 'wte.' in matrix:return '', 'Token'
    if 'wpe.' in matrix:return '', 'Position'
    block=int(matrix.split('.')[2])
    if 'c_attn' in matrix:return block,matrix[-1]
    if 'attn.' in matrix:return block,'O'
    return block,'MLP_IN' if '.c_fc.' in matrix else 'MLP_OUT'
def run(root):
    cache=root/'fit_cache.jsonl'
    found={};req={};meta=[]
    if cache.exists():
        for s in cache.read_text().splitlines():
            k,v=json.loads(s);found[k]=v
    for line in (root/'spectra.jsonl').read_text().splitlines():
        row=json.loads(line)
        spectra=row.pop('spectra')
        for name,pair in spectra.items():
            key=hashlib.sha256(json.dumps(pair,separators=(',',':')).encode()).hexdigest()
            if key not in found:req[key]=pair
            b,r=role(name)
            meta.append((dict(row,matrix=name,block=b,role=r),key))
    print(f'{len(meta)} matrix rows, {len(req)} new fits',flush=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','6'))) as pool,cache.open('a') as f:
        for j,(k,v) in enumerate(pool.map(fit,req.items(),chunksize=5)):
            found[k]=v;print(json.dumps((k,v),allow_nan=False),file=f)
            if j%200==0:print(j,flush=True);f.flush()
    rows=[dict(row,**found[k]) for row,k in meta]
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (root/'sharp_mp.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    target=[r for r in rows if r['arm']=='m3_qk' and r['step']==19000 and r['block']==3 and r['role']=='O']
    if target:
        r,=target
        print('M3-QK control',r['alpha'],r['k'],r['erg_gap_fixed'])
        assert abs(r['alpha']-2.0231381347418016)<.0001 and r['k']==41 and r['erg_gap_fixed']==26
    print('Total',len(rows),{s:sum(r['status']==s for r in rows) for s in ('ok','bound','unresolved','insufficient_rank')})
if __name__=='__main__':run(Path(sys.argv[1]))

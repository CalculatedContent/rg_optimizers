"""Check the saved WeightWatcher outputs against the original ERGO run.

All fit, trap and distance measurements come from WeightWatcher.analyze.
Archived spectra allow an independent check of the native ERG ranks.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'ww_ergo'
if not OLD.is_dir(): OLD=ROOT.parent/'ergo'
RAW=ROOT/'raw'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def read(p):
    return pd.read_csv(p,float_precision='round_trip')
PREV=read(OLD/'results'/'fits.csv').set_index(['block','role'])
EXPECTED=json.loads((ROOT/'expected.json').read_text())
Q_REPEAT=[9,15,25,31,41,47,57,63]

def ranks(x,alpha,t,k):
    """Compute the two rank gaps using full spectra in decreasing eigenvalue order."""
    if not np.isfinite(alpha) or alpha<=1 or k<=0 or not t>0:
        return (np.nan,)*5
    x=np.sort(np.array(x,dtype=float))[::-1]
    y=x[x>x[0]*1e-12]
    scale=np.log(t)+1/(alpha-1)
    trace=np.cumsum(np.log(y)-scale)
    trace[abs(trace)<1e-9]=0
    crossed=np.where((trace[1:]<0)&(trace[:-1]>=0))[0]
    new=int(crossed[0])+2 if crossed.size else np.nan
    with np.errstate(divide='ignore'):
        tr=np.cumsum(np.log(x)-np.log(x.mean()))
    below=np.where(tr<0)[0]
    old=int(below[0])+1 if below.size else len(x)
    return old,old-k,new,new-k,scale

def archived(i,role):
    b=PREV.loc[i,role]
    p=OLD/'raw'/f'block_{i:02d}'
    with np.load(p/'spectra.npz',allow_pickle=False) as f:x=f[role]
    assert x.size==b.rows and np.isclose(x[-1],b.lambda_max,rtol=1e-11)
    assert np.isclose(x.sum(),b.trace,rtol=1e-11)
    assert b.slice_sha256==EXPECTED[str(i)][role.lower()+'_sha256']
    return b,x

def reference():
    records=[]
    for (i,r) in PREV.index:
        b,x=archived(i,r)
        old,ago,new,gap,ls=ranks(x,b.slope_alpha,b.slope_onset,b.slope_k)
        records.append(dict(block=i,role=r,attention=b.attention,slope_alpha=b.slope_alpha,slope_k=b.slope_k,
                            previous_old_gap=ago,previous_new_gap=gap,previous_old_rank=old,previous_new_rank=new))
    return pd.DataFrame(records)

def extract(i,role,rep):
    dst=RAW/f'block_{i:02d}'
    b,x=archived(i,role)
    meta=json.loads((dst/'provenance.json').read_text())
    assert meta==EXPECTED[str(i)]
    note=json.loads((dst/f'{role}_{rep}.json').read_text())
    seed=20261220+1000*rep+2*i+int(role=='Q')
    assert (note['block'],note['role'],note['rep'],note['seed'])==(i,role,rep,seed)
    d=read(dst/f'{role}_{rep}.csv')
    assert len(d)==1
    w=d.iloc[0]
    assert (w.layer_id,w['name'])==(meta['ids'][role],f'layers.{i}.attention.{role.lower()}_proj')
    assert (w.M,w.N,w.num_evals)==(b.rows,8192,b.rows)
    assert np.isclose(w.lambda_max,b.lambda_max,rtol=1e-10) and np.isclose(w.norm,b.trace,rtol=1e-11)
    assert 0<=w.rand_distance<=np.sqrt(np.log(2)) and w.num_traps==w.rand_num_spikes
    assert np.isclose(w.ww_softrank,w.max_rand_eval/w.lambda_max,rtol=1e-11)
    assert np.isclose(w.ww_maxdist,w.lambda_max-w.max_rand_eval,rtol=1e-11)
    ok=w.num_traps>=0
    threshold=np.nan
    if ok:
        assert int(w.num_traps)==w.num_traps and w.rand_W_scale>0
        s2=w.rand_W_scale**2
        edge=w.rand_bulk_max*s2
        margin=np.sqrt(edge**(2/3)*float(w.M)**(-2/3)/np.sqrt(w.N/w.M))
        threshold=(edge+margin)/s2
        assert (w.max_rand_eval>threshold)==(w.num_traps>0),(i,role,rep,threshold,w.max_rand_eval,w.num_traps)
        assert np.isclose(s2*w.norm,w.M,rtol=1e-9)
    valid=w.status=='success'
    alpha=w.alpha if valid else np.nan
    retained=int(w.num_pl_spikes+w.sharp_mp_omitted_top) if valid else np.nan
    onset=w.sharp_mp_tail_onset if valid else np.nan
    mpedge=w.sharp_mp_bulk_mean*(1+np.sqrt(w.sharp_mp_q))**2 if valid else np.nan
    old,ago,new,gap,log_scale=ranks(x,alpha,onset,retained)
    for k,v in [('num_ERG_spikes_new',new),('num_ERG_spikes_old',old),('ERG_gap_new',gap),('ERG_gap_old',ago),
                ('sharp_mp_erg_retained',retained),('sharp_mp_erg_log_scale',log_scale)]:
        assert np.isclose(w[k],v,atol=1e-10,rtol=0,equal_nan=True),(i,role,k,w[k],v)
    return dict(block=i,role=role,attention=b.attention,rows=int(w.M),columns=int(w.N),rep=rep,seed=seed,
              num_traps=int(w.num_traps) if ok else np.nan,random_mp_ok=ok,rand_distance=w.rand_distance,
              rand_num_spikes=w.rand_num_spikes,trap_threshold=threshold,rand_bulk_max=w.rand_bulk_max,
              max_rand_eval=w.max_rand_eval,rand_max_over_threshold=w.max_rand_eval/threshold,
              rand_max_over_edge=w.max_rand_eval/w.rand_bulk_max if ok else np.nan,rand_bulk_min=w.rand_bulk_min,
              rand_sigma_mp=w.rand_sigma_mp,rand_mp_softrank=w.rand_mp_softrank,rand_W_scale=w.rand_W_scale,
              ww_softrank=w.ww_softrank,ww_maxdist=w.ww_maxdist,lambda_max=w.lambda_max,stable_rank=w.stable_rank,
              ww_alpha=b.ww_alpha,slope_alpha=alpha,slope_status=w.status,ww_k=int(b.ww_k),slope_k=retained,
              slope_onset=onset,slope_mp_edge=mpedge,slope_overlap=onset<mpedge if valid else None,
              slope_h=int(sum(x>=max(onset,mpedge))) if valid else np.nan,
              ERG_gap_new=gap,ERG_gap_old=ago,ERG_rank_new=new,ERG_rank_old=old,
              abs_gap_new=abs(gap),abs_gap_old=abs(ago),abs_gap_new_over_k=abs(gap)/retained,
              abs_gap_old_over_k=abs(ago)/retained,erg_log_scale=log_scale,
              spectral_entropy=b.spectral_entropy,previous_slope_alpha=b.slope_alpha,previous_slope_k=b.slope_k,
              slope_alpha_change=alpha-b.slope_alpha,slice_sha256=b.slice_sha256)

def gather(strict=True):
    rows=[]
    for i in range(64):
        for role in 'KQ':
            for rep in range(5 if role=='K' else (2 if i in Q_REPEAT else 1)):
                if strict or (RAW/f'block_{i:02d}'/f'{role}_{rep}.json').exists():
                    rows.append(extract(i,role,rep))
    d=pd.DataFrame(rows)
    if strict:
        assert len(d)==392 and not d.duplicated(['block','role','rep']).any()
    return d

def summary(d):
    for role in ['K','Q']:
        for typ in ['all','local','global']:
            b=d[d.role==role]
            if typ!='all':b=b[b.attention==typ]
            t=b[b.random_mp_ok]
            g=b.dropna(subset=['ERG_gap_new','ERG_gap_old'])
            yield dict(role=role,attention=typ,n=len(b),valid_trap_runs=len(t),
                    layers_with_traps=int(t.num_traps.gt(0).sum()),total_traps=int(t.num_traps.sum()),
                    median_traps=t.num_traps.median(),max_traps=t.num_traps.max(),
                    median_rand_distance=b.rand_distance.median(),mean_rand_distance=b.rand_distance.mean(),
                    sd_rand_distance=b.rand_distance.std(),median_max_over_threshold=t.rand_max_over_threshold.median(),
                    max_max_over_threshold=t.rand_max_over_threshold.max(),median_ww_softrank=b.ww_softrank.median(),
                    n_gap=len(g),median_gap_old=g.ERG_gap_old.median(),median_gap_new=g.ERG_gap_new.median(),
                    median_abs_gap_old=g.abs_gap_old.median(),median_abs_gap_new=g.abs_gap_new.median(),
                    median_abs_gap_old_over_k=g.abs_gap_old_over_k.median(),median_abs_gap_new_over_k=g.abs_gap_new_over_k.median(),
                    improved_gap=(g.abs_gap_new<g.abs_gap_old).sum(),mean_slope_alpha=g.slope_alpha.mean(),
                    mean_wwfit_alpha_matched=g.ww_alpha.mean())

def save(d):
    cols=['num_traps','rand_num_spikes','slope_k','slope_h','ERG_gap_new','ERG_gap_old','ERG_rank_new','ERG_rank_old',
        'abs_gap_new','abs_gap_old','previous_slope_k']
    for col in cols:d[col]=d[col].astype('Int64')
    d.to_csv(OUT/'shuffles.csv',index=False)
    d0=d[d.rep==0].copy()
    checks=d.groupby(['block','role'],as_index=False).agg(n_shuffles=('num_traps','count'),
        positive_shuffles=('num_traps',lambda s:int(s.gt(0).sum())),min_traps=('num_traps','min'),max_traps=('num_traps','max'),
        median_traps=('num_traps','median'),min_distance=('rand_distance','min'),max_distance=('rand_distance','max'))
    d0=d0.merge(checks,on=['block','role'],validate='1:1')
    d0.to_csv(OUT/'diagnostics.csv',index=False)
    agg=pd.DataFrame(summary(d0))
    agg.to_csv(OUT/'summary.csv',index=False)
    print(agg[['role','attention','n','valid_trap_runs','layers_with_traps','total_traps','max_traps','median_rand_distance',
               'n_gap','median_abs_gap_old','median_abs_gap_new','improved_gap']].round(5).to_string(index=False))
    print(d0.nlargest(10,'num_traps')[['block','role','num_traps','rand_distance','min_traps','max_traps','slope_alpha','ERG_gap_new']].round(4))
    print('Changed status compared with original fit',d0.loc[d0.slope_alpha.isna()!=d0.previous_slope_alpha.isna(),['block','role']])
    print('Maximum Slope MP drift',d0.slope_alpha_change.abs().max())
    print('Invalid trap fits',len(d[~d.random_mp_ok]))

if __name__=='__main__':
    save(gather())

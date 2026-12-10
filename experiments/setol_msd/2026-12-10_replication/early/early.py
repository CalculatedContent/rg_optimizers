"""Time-transfer check. Minimum 20 modes was selected after examining final results."""
from pathlib import Path
import sys,os,hashlib,json,multiprocessing as mp,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'shakespeare'))
from model import *
from ranks import layers,ww,analyze_esd
from scan import scan
import test_shakespeare as test

def run(seed,individual=False):
    src=HERE.parent/'github'/'sgdm-five'/f'seed_{seed}'
    m=test.model=load_model(src/'early.npz')
    checks=json.loads((src/'checks.json').read_text())
    assert checks['seed']==seed
    ref=float(checks['early']['loss'])
    test.sources=layers(m); test.dec={}
    rows=[]
    for name,(key,sl) in test.sources.items():
        w=m[key][sl].astype(float)
        u,s,vh=test.dec[name]=np.linalg.svd(w,full_matrices=False)
        N,M=sorted(w.shape,reverse=True)
        x=s**2
        a=analyze_esd(x,N,M)[0]
        p=ww(x[None,:])
        k=int(p['k_clip'][0])
        k20=k; a20=p['clip'][0]
        if k<20:
            a0,d0,rank0=scan(x[None,:],min_k=20)
            k20=int(rank0[0]);a20=a0[0]
        erg=int(np.flatnonzero(np.cumsum(np.log(x/x.mean()))<0)[0]+1)
        a4=a['msd_alpha4']
        rows.append(dict(seed=seed,name=name,role=name[:-1],a4=a4,curve=a['msd_alpha_curve'],near=abs(a4-2)<=.10,
                         both=abs(a4-2)<=.1 and abs(a['msd_alpha_curve']-2)<=.10, qk=name[0] in 'QK',
                         ww_alpha=p['clip'][0],n_clipped=p['dropped'][0],k_ww=k,k20=k20,ww20_alpha=a20,
                         k_erg=erg,gap=erg-k,gap20=erg-k20))
    tab=pd.DataFrame(rows).set_index('name')
    if not individual:tab.to_csv(HERE/f'ranks_{seed}.csv')
    print(seed, 'near',tab[tab.near].index.tolist(),'short',tab[tab.k_ww<20].index.tolist(),'near and short',tab[tab.near&(tab.k_ww<20)].index.tolist(),flush=True)
    test.cache=[[] for i in range(4)]
    labels=[]
    for tok,y in batch_triples(validation_data(None),32):
        X=m['wte'][tok]+m['wpe'][:tok.shape[1]]
        labels.append(y.ravel())
        for j in range(4):
            test.cache[j].append(X)
            if j<3:X=run_block(X,m,j)
    test.y=np.concatenate(labels)
    test.ref_loss,test.ref_hat,test.ref_logits=test.evaluate(m,0)
    test.ref_right=test.ref_hat==test.y
    assert abs(test.ref_loss.mean()-ref)<1e-6 and len(test.y)==55769
    check=dict(seed=seed,sha256=hashlib.sha256((src/'early.npz').read_bytes()).hexdigest(),ce_archive=ref,ce_recomputed=test.ref_loss.mean(),error=test.ref_loss.mean()-ref)
    cases=[('baseline','full',())]
    for group,sub in [('near',tab[tab.near]),('nearQK',tab[tab.qk&tab.near]),('short',tab[tab.k_ww<20])]:
        for rule,col in [('WW','k_ww'),('min20','k20'),('ERG','k_erg')]:
            key=tuple(sorted((nm,int(r[col])) for nm,r in sub.iterrows()))
            cases.append((group,rule,key))
    if individual:
        cases=[]
        for name,r in tab[tab.near].iterrows():
            for rule,col in [('WW','k_ww'),('min20','k20'),('ERG','k_erg')]:
                cases.append((name,rule,((name,int(r[col])),)))
    res=[];pred={'truth':test.y};cache={}
    for group,rule,key in cases:
        if not key and group!='baseline':
            res.append(dict(seed=seed,group=group,rule=rule,status='empty'))
            continue
        if key not in cache:
            row,_,_,hat=test.intervention(key)
            cache[key]=row,hat
        row,hat=cache[key]
        pred[group+'_'+rule]=hat
        res.append(dict(seed=seed,group=group,rule=rule,status='ok',projections=len(key),
                        names=' '.join(k for k,v in key),retained=' '.join(str(v) for k,v in key),**row))
    if individual:return pd.DataFrame(res)
    pd.DataFrame(res).to_csv(HERE/f'metrics_{seed}.csv',index=False)
    np.savez_compressed(HERE/f'pred_{seed}.npz',**pred)
    print(seed,'verified',flush=True)
    return check

def summarize():
    d=pd.concat([pd.read_csv(f) for f in sorted(HERE.glob('ranks_*.csv'))],ignore_index=True)
    m=pd.concat([pd.read_csv(f) for f in sorted(HERE.glob('metrics_*.csv'))],ignore_index=True)
    d.to_csv(HERE/'ranks.csv',index=False)
    m.to_csv(HERE/'metrics.csv',index=False)
    out=[]
    for label,sub in [('all',d),('near',d[d.near]),('nearQK',d[d.near&d.qk]),('both',d[d.both]),('short',d[d.k_ww<20])]:
        for col in ['gap','gap20']:
            u=abs(sub[col])
            out.append(dict(group=label,rule=col,n=len(u),short=(sub.k_ww<20).sum(),median_abs=u.median(),mean_abs=u.mean(),max_abs=u.max(),gap0=(u==0).sum(),le5=(u<=5).sum(),le10=(u<=10).sum()))
    a=pd.DataFrame(out)
    a.to_csv(HERE/'gaps.csv',index=False)
    print(a.to_string(index=False))
    print(m.groupby(['group','rule'])[['delta_pp','different_top1','delta_ce']].mean())

if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as pool:checks=pool.map(run,list(range(1340,1345)))
    pd.DataFrame(checks).to_csv(HERE/'checks.csv',index=False)
    summarize()


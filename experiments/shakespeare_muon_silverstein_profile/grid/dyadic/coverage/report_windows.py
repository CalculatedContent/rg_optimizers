"""Read the common reduced search and verify every new selected solution in NumPy."""
from search_windows import *
from search import ad,ks,TRUTHS
import pandas as pd
from functools import lru_cache
BASE=['AD','dyadic','drop2']
@lru_cache(maxsize=540)
def knots(folder,i):
    return np.load(Path(folder)/f'{i}.npy')
def write(name,frame):
    kwargs={'compression':{'method':'gzip','mtime':0}} if name.endswith('.gz') else {}
    frame.to_csv(OUT/name,index=False,float_format='%.11g',**kwargs)
def strict(p,h):
    if h<2 or h>=len(p) or 1-p[-h-1]<=1.e-12:return np.inf
    return ad((p[-h:]-p[-h-1])/(1-p[-h-1]))
def check(p,k,rule):
    a=ad(p);h=sizes(len(p),k)
    if rule in ['AD','AD_matched']:return a,None
    if rule=='mean345':return a+np.mean([strict(p,r) for r in h[:3]]),None
    if rule in ['top30','top40','top50']:
        r=h[RULES.index(rule)-1]
    else:r=h[3]-int(rule=='above_k')
    return a+strict(p,r),int(r)
def held(p):
    h=round(.1*len(p))
    u=p[-h-1]
    return ks((p[-h:]-u)/(1-u)) if 1-u>1.e-12 else None
def audit(c,controls,targets):
    folder=panel.directory(c)
    raw=np.load(HERE/f'{c}.npz')
    xdata=matrices(c)
    names=raw['labels']; loss=raw['loss']; step=raw['step']
    assert len(xdata)==len(names) and set(xdata)==set(names)
    loss[loss>1e45]=np.inf
    assert not np.isnan(loss).any()
    a,f,r=np.asarray(MODELS)[panel.IDS].T
    output=[]
    for j,name in enumerate(names):
        x=xdata[name];n=len(x)
        for d,rule in enumerate(RULES):
            v=loss[:,j,d]
            ok=(a>1)&np.isfinite(v)
            if not ok.any():
                output.append(dict(label=name,rule=rule,n=n,status='unsupported'))
                continue
            i=int(np.where(ok,v,np.inf).argmin())
            count=n*f[i]/128
            k=round(count)
            def fit(b):
                z,F=knots(folder,panel.IDS[b])
                scale=np.median(x)/np.interp(.5,F,z)*np.exp(panel.OFF[step[b,j,d]])
                p=np.interp(x/scale,z,F,left=0,right=1)
                q,h=check(p,n*f[b]/128,rule)
                assert np.isclose(v[b],q,atol=2.e-8,rtol=1.e-5),(name,rule,b,v[b],q)
                return z,F,scale,p,h
            z,F,scale,p,h=fit(i)
            band=ok&(v<=1.05*v[i])
            rec=dict(label=name,rule=rule,n=n,status='ok',alpha=a[i],k=count,rank=k,scale=scale,
                ratio=r[i],onset=scale*r[i],xmin=x[-k] if k else np.nan,h=h,
                anchor=x[-h-1] if h else None,loss=v[i],full_AD=ad(p),full_KS=ks(p),
                near_lo=a[band].min(),near_hi=a[band].max(),shapes_eligible=ok.sum(),
                edge=int(a[i] in (1.1,6.5) or f[i] in (1,127) or r[i] in (1,20) or step[i,j,d] in (0,len(panel.OFF)-1)))
            if d<=4:
                b=int(np.where(a<=0,v,np.inf).argmin())
                if a[b]<=0 and np.isfinite(v[b]):
                    fit(b)
                    rec.update(alternative='MP' if a[b]<0 else 'two_atom',alt_loss=v[b],win=int(v[i]<v[b]))
            if rule=='AD':
                old=targets.loc[name]
                assert np.allclose([a[i],count,scale,v[i]],[old.alpha,old.k,old.scale,old.loss],rtol=1.e-7,atol=1.e-10),name
            if name in controls:
                suite,kind,rep=name.split(':')
                ta,tk,to=TRUTHS[kind]
                pred=np.interp(controls[name][1]/scale,z,F,left=0,right=1)
                rec.update(suite=suite,kind=kind,true_alpha=ta if ta>1 else None,true_onset=to if ta>1 else None,
                           true_k=tk,test_AD=ad(pred),test_KS=ks(pred),test_top10pct_KS=held(pred))
            output.append(rec)
    return output
def summarize(sim,real,tag):
    # Rank is a count, onset a model parameter. The three metrics need not agree.
    sim=sim.copy()
    sim['onset_pct']=100*abs(sim.onset/sim.true_onset-1)
    sim['alpha_ae']=abs(sim.alpha-sim.true_alpha)
    sim['k_ae']=abs(sim['rank']-sim.true_k)
    sim['cut_good']=(sim.onset_pct<=25).astype(float)
    sim['all_good']=((sim.onset_pct<=25)&(sim.alpha_ae<=.25)&(sim.k_ae<=4)).astype(float)
    null=sim[sim.true_alpha.isna()]
    if tag=='silver':
        tab=null.groupby('rule').agg(pairs=('label','size'),finite=('alpha','count'),comparable=('win','count'),
                   raw_wins=('win',lambda s:s.sum(min_count=1)),median_rank=('rank','median'),median_KS=('test_KS','median'))
        write('null.csv',tab.reset_index())
    p=sim[sim.true_alpha.notna()].copy()
    p.loc[p.alpha.isna(),['cut_good','all_good']]=np.nan
    cov=p[p.suite.isin(['mid','rnd'])]
    q=pd.concat([p,p.assign(kind='all'),cov.assign(kind='all',suite='both')])
    results=q.groupby(['suite','kind','rule']).agg(total=('label','size'),fitted=('alpha','count'),
            mean_pct=('onset_pct','mean'),median_pct=('onset_pct','median'),cut_hit=('cut_good','sum'),
            alpha_MAE=('alpha_ae','mean'),rank_MAE=('k_ae','mean'),joint_hit=('all_good','sum'),
            held_KS=('test_KS','mean'),held_AD=('test_AD','mean')).reset_index()
    write(tag+'_recovery.csv',results)
    print(results[results.suite.isin(['both','add'])&(results.kind=='all')].round(4).to_string(index=False),flush=True)
    rng=np.random.default_rng(48271)
    contrasts=[]
    for suite,part in [('both',cov),*p.groupby('suite')]:
        for key in ['onset_pct','alpha_ae','k_ae','test_KS','cut_good']:
            a=part.pivot(index=['suite','kind','label'],columns='rule',values=key)
            for ref in ['AD','AD_matched','drop2','native']:
                if ref not in a:continue
                for r in a.columns:
                    if r==ref:continue
                    diff=(a[r]-a[ref]).dropna()
                    if not len(diff):continue
                    totals=np.zeros(10000)
                    for _,g in diff.groupby(level=[0,1]):
                        totals+=rng.choice(g.values,(10000,len(g))).sum(axis=1)
                    lo,hi=np.quantile(totals/len(diff),[.025,.975])
                    contrasts.append(dict(suite=suite,metric=key,rule=r,reference=ref,n=len(diff),
                                          delta=diff.mean(),low=lo,high=hi))
    write(tag+'_paired.csv',pd.DataFrame(contrasts))
    main=real[real.n>=20]
    records=[]
    for group,v in [('all',main),('KQ',main[main.role.isin(['K','Q'])]),('other',main[~main.role.isin(['K','Q'])]),
                    ('tiny',real[real.n<20]),*main.groupby('family')]:
        base=v[v.rule=='AD'].set_index('label')
        for key,g in v.groupby('rule'):
            g=g.set_index('label')
            assert g.index.is_unique
            p=g[g.alpha.notna()]
            b=base.reindex(p.index)
            records.append(dict(group=group,rule=key,n=len(g),fitted=len(p),median_alpha=p.alpha.median(),
                 near2=(abs(p.alpha-2)<=.1000000001).sum(),median_fraction=(p['rank']/p.n).median(),
                 edge=p.edge.sum(min_count=1),rank_below10=(p['rank']<10).sum(),rank_ge_half=(2*p['rank']>=p.n).sum(),
                 paired=b.alpha.count(),factor2=(abs(np.log2(p.onset/b.onset))>=1.-1.e-10).sum(),
                 alpha_jump=(abs(p.alpha-b.alpha)>=1.-1.e-10).sum(),
                 median_KS=p.full_KS.median(),median_AD=p.full_AD.median()))
    write(tag+'_real.csv',pd.DataFrame(records))
def main():
    origin=HERE.parent/'out'
    ctl=pd.read_csv(origin/'screen_controls.csv')
    meta=pd.read_csv(origin/'matrices_AD.csv')
    targets=pd.concat([meta,ctl[ctl.rule=='AD']]).set_index('label')
    controls=run.simulation()
    rows=[]
    for c in panel.ratios():
        rows.extend(audit(c,controls,targets))
        print('verified',c,len(rows),flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==1896*len(RULES) and not df.duplicated(['label','rule']).any()
    real=df[~df.label.isin(controls)].copy()
    sim=df[df.label.isin(controls)].copy()
    for m in ['dyadic','drop2']:
        d=pd.read_csv(origin/f'matrices_{m}.csv')
        e=ctl[ctl.rule==m].copy()
        for q in [d,e]:
            q['rank']=q.k.round()
            q['status']=np.where(q.alpha.notna(),'ok','unsupported')
        d['edge']=d.all_edges*1
        e.loc[e.alt=='unsupported','win']=np.nan
        real=pd.concat([real,d[real.columns.intersection(d.columns)]],ignore_index=True)
        sim=pd.concat([sim,e[sim.columns.intersection(e.columns)]],ignore_index=True)
    for key,g in real.groupby('rule'):
        if key in RULES:write(key+'.csv.gz',g.dropna(axis=1,how='all'))
    real=real.merge(meta[['label','family','role']],on='label',validate='many_to_one')
    write('silver_controls.csv.gz',sim)
    summarize(sim,real,'silver')
if __name__=='__main__':main()

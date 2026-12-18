"""Evaluate WW 0.9.3's CDF fit with explicit initial conditions and independent test pairs."""
import sys, csv, os, argparse, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bank import ss
import run
from search import ks,ad
from report import calc
from weightwatcher.WW_powerlaw import WWFit

HERE=Path('dyadic/starts')
OUT=Path('dyadic/out')
RULES=['AD','dyadic','drop2']
CENTERS=['slope','mle']+RULES
METHODS=CENTERS+['default']
FIELDS='label method status alpha xmin rank onset fit_rank n excluded alpha0 fraction0 scale0 ratio0 raw_alpha clipped starts valid spread fraction scale ratio cost tail_KS KS AD joint6 joint4 test_KS test_AD test_joint6 test_joint4 true_alpha true_rank true_onset'.split()
orig=ss._forward
def faster(tau,w,c,xp,jax=None,**kwargs):
    from accelerate import cpu
    assert jax is None and xp is np
    return orig(tau,w,c,xp,cpu,**kwargs)

def setup(fast):
    # Every worker keeps the same fixed input and seed order.
    global GRID, DATA, SIM, WIDTH
    GRID={}
    for r in RULES:
        for path in [OUT/f'matrices_{r}.csv',OUT/'screen_controls.csv']:
            with path.open() as f:
                for row in csv.DictReader(f):
                    if row['rule']==r:GRID[(row['label'],r)]=row
    DATA={**run.inputs('test'),**run.inputs('extra')}
    SIM=run.simulation()
    WIDTH={}
    for name in ('atlas','extra'):
        with (Path('dyadic')/(name+'.csv')).open() as f:
            for row in csv.DictReader(f):WIDTH[row['label']]=int(row['n'])
    assert len(DATA)==len(WIDTH)==1768 and len(SIM)==128
    for key,(x,_) in SIM.items():
        DATA[key]=x
        WIDTH[key]=128
    assert len(GRID)==len(DATA)*len(RULES)
    if fast:
        for c in [1.,1/3.,.007633587786259542]:
            for a in [1.12,2.5,6.49]:
                for dense in (False,True):
                    p=np.array([a,.285,.08,np.log(1.5)])
                    t,w=ss._population(p,np)
                    kw=dict(refine_bulk=True)
                    if dense:
                        t=np.r_[1.,1.5*np.exp(ss._LOG_QUANTILES/(a-1))]
                        w=np.r_[.715,.285*ss._MASSES]
                        kw['bulk_points']=2048
                    ref=orig(t,w,c,np,**kw)
                    got=faster(t,w,c,np,**kw)
                    assert all(np.array_equal(u,v) for u,v in zip(ref,got))
        ss._forward=faster
    else:ss._forward=orig

def initial(name,method,y):
    if method=='default':return None
    if method=='slope':return dict(local_search=False)
    if method=='mle':
        fit=WWFit(y)
        n_tail=len(fit.data)
        body=y[:len(y)-n_tail]
        scale=np.mean(body) if len(body) else np.median(y)
        params=[float(fit.alpha),n_tail/len(y),scale,fit.xmin/scale]
    else:
        g=GRID[(name,method)]
        if not g['alpha']:return {}
        params=[float(g['alpha']),float(g['k'])/len(DATA[name]),float(g['scale']),float(g['ratio'])]
    clip=np.clip(params,[1.08,.001,0,1],[6.5,.999,np.inf,20])
    return dict(zip(ss._SEED_KEYS,clip),local_search=False)

def work(job):
    name,method=job
    x=DATA[name]
    n=WIDTH[name]
    y,diag=ss._rank_profile(x)
    row=dict(label=name,method=method,n=len(x),fit_rank=len(y),excluded=diag['excluded_modes'])
    if name in SIM:
        a,k,on=run.TRUTHS[name.split(':')[1]]
        if a>1:row.update(true_alpha=a,true_rank=k,true_onset=on)
    if len(y)<20:
        return dict(row,status='small')
    init=initial(name,method,y)
    if init=={}:
        return dict(row,status='missing_grid')
    try:
        r=ss.fit_silverstein(x,(len(x),n),init=init)
    except ss.NoValidStarts as e:
        r=e.diagnostics
        row['status']='alpha_bound' if r.get('alpha_at_bound') else 'no_valid'
    except ValueError as e:
        if 'Slope-MP' not in str(e):raise
        return dict(row,status='slope_failed')
    else:
        row.update(status='ok',alpha=r['alpha'],xmin=r['empirical_cutoff'],rank=r['k'],
                   onset=r['population_onset'],scale=r['population_scale'],ratio=r['population_onset_ratio'],
                   fraction=r['population_fraction'],spread=r['alpha_spread'])
        # WW selects on the upper tenth. Independently re-evaluate at 130 stratified nodes.
        t=np.r_[1.,row['ratio']*np.exp(ss._LOG_QUANTILES/(r['alpha']-1))]
        w=np.r_[1.-row['fraction'],row['fraction']*ss._MASSES]
        z,F,ok=ss._forward(t,w,r['q'],np,refine_bulk=True,bulk_points=2048)
        assert ok
        p=np.interp(y/row['scale'],z,F,left=0.,right=1.)
        assert np.isclose(ss._conditional_ks(p[-r['tail_count']-1:]),r['tail_ks'])
        scores,_=calc(p)
        row.update(KS=scores[0],AD=scores[1],joint6=scores[3],joint4=scores[4])
        if name in SIM:
            q=np.interp(SIM[name][1]/row['scale'],z,F,left=0.,right=1.)
            test,_=calc(q)
            row.update(test_KS=test[0],test_AD=test[1],test_joint6=test[3],test_joint4=test[4])
    row.update(alpha0=r['alpha_center'],fraction0=r['fraction_center'],scale0=r['scale_center'],
               ratio0=r['onset_ratio_center'],raw_alpha=r['init_raw'],clipped=int(r['init_clipped']),
               starts=r['n_starts'],valid=r['n_valid_starts'],tail_KS=r.get('tail_ks'),cost=r.get('cost'))
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--with-default',action='store_true')
    p.add_argument('--tag')
    p.add_argument('--default-only',action='store_true')
    p.add_argument('--subset',choices=['real','controls','all','atlas'],default='all')
    args=p.parse_args()
    assert 0<=args.shard<args.shards
    setup(args.fast)
    key8=['K1','K0','Q0','Q1','K2','Q2','K3','Q3']
    ctrl=sorted(SIM,key=lambda s:int(s.split(':')[-1]))
    atlas=list(run.inputs('test'))
    extra=list(run.inputs('extra'))
    rng=np.random.default_rng(901)
    rng.shuffle(atlas);rng.shuffle(extra)
    prefix=key8 if args.subset!='controls' else []
    if args.subset in ['controls','all']:prefix+=ctrl
    labels=prefix.copy()
    if args.subset in ['atlas','all','real']:
        labels.extend([name for name in atlas if name not in key8])
    if args.subset in ['all','real']:labels.extend(extra)
    assert len(set(labels))==len(labels)
    methods=['default'] if args.default_only else METHODS if args.with_default else CENTERS
    tag=args.tag or f'{args.shard:02d}-of-{args.shards:02d}'
    out=HERE/f'run-{tag}.csv'
    done=set()
    if out.exists():
        with out.open() as f:
            done={(r['label'],r['method']) for r in csv.DictReader(f)}
    jobs=[(name,m) for name in labels[args.shard::args.shards] for m in methods if (name,m) not in done]
    t=time.monotonic()
    print('pending',len(jobs),out,flush=True)
    import multiprocessing
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool,out.open('a') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        if not f.tell():w.writeheader()
        for i,row in enumerate(pool.map(work,jobs,chunksize=1),1):
            w.writerow(row);f.flush()
            if i<=6 or i%100==0 or i==len(jobs):
                print(i,row['label'],row['method'],row['status'],row.get('alpha'),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()

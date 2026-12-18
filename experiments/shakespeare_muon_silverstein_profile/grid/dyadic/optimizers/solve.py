"""Change only the optimizer behind WW 0.9.3's single-center CDF fit."""
import argparse,csv,itertools,multiprocessing,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import least_squares,minimize
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'starts'))
import start
from start import ss
HERE=Path('dyadic/optimizers')
METHODS=['trf','dogbox','lbfgsb']
MUON=['K1','K2','Q1','Q2','K0','Q0','K3','Q3']
FIELDS=['solver','family','stratum',*start.FIELDS,'p_alpha','p_mass','p_logscale','p_logonset',
        'raw_final_alpha','raw_final_mass','raw_final_logscale','raw_final_logonset',
        'optimizer_success','optimizer_status','n_obj','n_resid','raw_cost','reason']
def labels(rows):
    # Select from identifiers only. No fitted outcome or alpha is consulted.
    strata=[('AdamW','best','K'),('AdamW','final','Q'),('AdamW','paper','mlp_up'),
            ('SGDM','best','Q'),('SGDM','final','K'),('SGDM','paper','V'),
            ('Muon','best','K'),('Muon','final','mlp_down'),('Muon','paper','O'),
            ('Modern29M','best','Q'),('Modern29M','test_min','K'),('Modern29M','final','MLP_GATE'),
            ('JEPA-1k','pretrained','K'),('JEPA-1k','pretrained','Q'),('JEPA-1k','pretrained','mlp_up'),
            ('JEPA-22k','pretrained','K'),('JEPA-22k','pretrained','Q'),('JEPA-22k','pretrained','V'),
            ('Fashion','paper','FC1'),('Fashion','paper','FC2'),('SETOL','paper','FC1'),
            ('SETOL','paper','FC2'),('VGG','paper','FC1'),('VGG','paper','FC3')]
    selected=[]
    for f,g,h in strata:
        q=sorted(label for label,r in rows.items() if r['family']==f and r['stage']==g and r['role']==h)
        selected.append(q[0])
    assert len(set(MUON+selected))==32
    return selected
def wrapper(solver,record):
    def optimize(residual,x0,*,bounds,max_nfev,ftol,loss,diff_step):
        assert loss=='soft_l1' and max_nfev==120 and ftol==5e-4 and diff_step==3e-3
        assert len(x0)==4
        record.update(zip(['p_alpha','p_mass','p_logscale','p_logonset'],x0))
        count=0
        def r(x):
            nonlocal count
            count+=1
            return residual(x)
        if solver!='lbfgsb':
            opt=least_squares(r,x0,method=solver,bounds=bounds,max_nfev=max_nfev,
                              ftol=ftol,loss=loss,diff_step=diff_step)
        else:
            # Match least_squares' residual derivatives and objective exactly.
            def dual(x):
                v=r(x)
                J=approx_derivative(r,x,method='2-point',rel_step=diff_step,bounds=bounds,f0=v)
                t=np.sqrt(1.+v*v)
                return np.sum(t-1.),J.T@(v/t)
            # Scaling avoids L-BFGS-B's unit floor in its relative decrease rule.
            mult=1e6
            def scaled(x):
                val,grad=dual(x)
                return val*mult,grad*mult
            opt=minimize(scaled,x0,method='L-BFGS-B',jac=True,bounds=list(zip(*bounds)),
                         options=dict(maxiter=max_nfev,maxfun=max_nfev,ftol=ftol,
                                      gtol=mult*1e-8,maxls=20))
            opt.cost=opt.fun/mult
        # The same residual at the selected iterate must reproduce SciPy's cost.
        if opt.success:
            assert np.isclose(np.sum(np.sqrt(1.+residual(opt.x)**2)-1.),opt.cost,
                              rtol=1e-10,atol=1e-12)
        record.update(zip(['raw_final_alpha','raw_final_mass','raw_final_logscale','raw_final_logonset'],opt.x))
        record.update(optimizer_success=int(opt.success),optimizer_status=opt.status,
                      n_obj=opt.nfev,n_resid=count,raw_cost=opt.cost)
        return opt
    return optimize

def work(job):
    name,method,solver,family,stratum=job
    diagnostics=dict(solver=solver,family=family,stratum=stratum)
    ss.least_squares=wrapper(solver,diagnostics)
    try:
        row=start.work((name,method))
    finally:
        ss.least_squares=least_squares
    reason=row['status']
    if reason=='no_valid' and 'optimizer_success' in diagnostics:
        if not diagnostics['optimizer_success']:reason='optimizer_failed'
        elif round(row['fit_rank']*diagnostics['raw_final_mass'])<2:reason='k_below_two'
        else:reason='cdf_or_tail'
    return dict(row,**diagnostics,reason=reason)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--subset',choices=['muon','pilot','atlas','all'],default='pilot')
    a=p.parse_args()
    assert 0<=a.shard<a.shards
    start.setup(a.fast)
    with (start.OUT/'matrices_AD.csv').open() as f:
        rows={r['label']:r for r in csv.DictReader(f)}
    selected=labels(rows)
    overlap=[f'{k}:overlap:{i}' for i in range(16) for k in ['mid','rnd']]
    all_labels=MUON.copy()
    if a.subset=='pilot':
        all_labels+=selected+overlap
    elif a.subset=='atlas':
        all_labels+=sorted(set(start.run.inputs('test'))-set(all_labels))+list(start.SIM)
    elif a.subset=='all':
        all_labels+=sorted(set(start.DATA)-set(all_labels))
    assert len(set(all_labels))==len(all_labels)
    dest=HERE/f'run-{a.subset}-{a.shard:02d}-of-{a.shards:02d}.csv'
    existing=set()
    if dest.exists():
        with dest.open() as f:
            existing={(r['label'],r['method'],r['solver']) for r in csv.DictReader(f)}
    jobs=[]
    for x in all_labels[a.shard::a.shards]:
        if x in rows:
            family=rows[x]['family']
            stratum='muon8' if x in MUON else ('stratified' if x in selected else 'other')
        else:
            family,stratum=x.split(':')[:2]
        for m,s in itertools.product(start.CENTERS,METHODS):
            if (x,m,s) not in existing:jobs.append((x,m,s,family,stratum))
    t=time.monotonic()
    print('pending',len(jobs),dest,flush=True)
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('fork')) as pool,dest.open('a') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        if not f.tell():w.writeheader()
        for i,row in enumerate(pool.map(work,jobs,chunksize=1),1):
            w.writerow(row);f.flush()
            if i<=15 or i%60==0 or i==len(jobs):
                print(i,row['label'],row['method'],row['solver'],row['reason'],row.get('alpha'),
                      round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()

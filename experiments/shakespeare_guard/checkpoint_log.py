"""One row per seed, checkpoint and projection. Never fit an unmodified weight."""
import sys,math,logging,functools,csv
from pathlib import Path
task=sys.argv[2]
arm='fresh' if task=='fresh' else 'repeat'
sys.argv[2]=arm
import repeat_guard as source
import guard_scaling as g
import delta_guard as delta
import spectra as sp
import numpy as np
from guard_scaling import torch,m,seed,F,tr,nested,train_text,original,pack_guard,scores,trim,loss_fn,valid,independent,lm,lx,ly
from repeat_guard import opt,order
torch.set_num_threads(2)
N=8000 if arm=='fresh' else 500
def windows(t):
    width=(len(t)-1)//64*64
    return t[:width].view(-1,64),t[1:width+1].view(-1,64)
tx,ty=windows(train_text)
vx,vy=windows(g.enc(g.raw[int(.9*len(g.raw)):int(.95*len(g.raw))]))
dest=Path('log_rows')
dest.mkdir(exist_ok=True)
rows=[]
train=pack_guard([tr[i] for i in nested[N]])
baseline={k:v.clone() for k,v in g.expanded.items()}
def analyze(fine,reference,method,traps=False):
    ww=sp.ww.WeightWatcher(model=fine,base_model=reference,log_level=logging.ERROR)
    # Preserve the WWFit estimator, including its KS cutoff search. Only
    # remove the absolute eigenvalue filter that drops all step-1 eigenvalues.
    if method=='ww':ww.fit_powerlaw=functools.partial(ww.fit_powerlaw,thresh=0.)
    tab=ww.analyze(model=fine,base_model=reference,pl_package=method,
                   svd_method='accurate',traps=False,plot=False,savefig=False,min_evals=8)
    assert len(tab)==len(fine)
    return tab.set_index('name').to_dict(orient='index')
delta.analyze_update=analyze
def rows_for(state,reference,step):
    if reference is None or step==0:return {}
    return {(r['block'],r['role']):r for r in delta.delta_fits(state,reference,dict(seed=seed,step=step))}
def record(step,before,training,n,study,seen):
    m.eval()
    _,tl,ta,_=scores(training)
    _,vl,va,_=scores(valid)
    pb,bl,ba,_=scores(independent)
    shared_acc=scores(source.train)[2] if n!=500 else ta
    metrics=dict(seed=seed,study=study,n=n,step=step,seen=seen,train_acc=round(ta*n)/n,
             shared_acc=round(shared_acc*500)/500,val_acc=va,blind_acc=round(ba*80)/80,
             train_loss=tl,val_loss=vl,blind_loss=bl,
             blind_recall=sum((p>.5)*r['guard'] for p,r in zip(pb,g.blind))/40,
             blind_fpr=sum((p>.5)*(1-r['guard']) for p,r in zip(pb,g.blind))/40,
             train_ppl=lm(tx,ty),val_ppl=lm(vx,vy),ppl=lm(lx,ly),base_sha=g.pin['state_sha256'])
    current=m.state_dict()
    cum=rows_for(current,baseline,step)
    one=cum if step==1 else rows_for(current,before,step)
    for b,r in delta.matrices(current):
        rec=dict(**metrics,block=b,role=r)
        for name,group in [('alpha',cum),('step',one)]:
            v=group.get((b,r),{})
            for dst,k in [('slope','alpha_slope'),('mle','alpha_mle'),('k_slope','k_slope'),('k_mle','k_mle'),
                          ('norm','update_norm'),('bound','bound'),('converged','converged')]:
                rec[name+'_'+dst]=v.get(k,'')
        rows.append(rec)
    delta.save(dest/f'checkpoint_{seed}_{task}.csv',rows)
    print('LOGGED',seed,task,step,n,metrics['train_acc'],metrics['blind_acc'],metrics['train_ppl'],metrics['ppl'],flush=True)
def run():
    tail=task=='tail'
    stop=2000 if tail else 500
    checks={750,1000,1250,1500,1750,2000} if tail else {1,2,4,8,16,31,32,48,63,64,94,125,188,250,375,500}
    if tail:
        rand=torch.Generator().manual_seed(seed+2701)
        idx=torch.cat([torch.randperm(500,generator=rand) for _ in range(64)])
        assert [nested[500][i] for i in idx[:8000]]==order
        data=tuple(t[idx] for t in train)
    else:data=source.all_train
    starts=torch.randint(len(train_text)-64,(stop,8),generator=torch.Generator().manual_seed(seed+909))
    assert torch.equal(starts[:500],g.lm_starts)
    if not tail:record(0,None,train,N,arm,0)
    for j in range(stop):
        step=j+1
        if step in checks:before={k:v.clone() for k,v in m.state_dict().items()}
        m.train()
        x,y,l=trim(*(t[j*16:(j+1)*16] for t in data))
        ix=starts[j,:,None]+torch.arange(65)
        z=train_text[ix];a=z[:,:64].contiguous();b=z[:,1:].contiguous()
        if step<=500:lr=.00024*min(1,step/12)*(.3+.7*(1+math.cos(math.pi*step/500))/2)
        else:lr=.00024*(.1+.9*(1+math.cos(math.pi*(step-500)/1500))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(m(x,y)[0],y,l)
        with torch.no_grad():teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        total=loss+ce+2*kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in checks:record(step,before,train,N,arm,16*step)
        if step%250==0:print('Optimizer step',step,flush=True)
    assert len(rows)==(6 if tail else 17)*26
def sweep():
    folder=Path('download')
    files=sorted((folder/'trace_results').glob(f'accuracy_{seed}_*.csv'))
    assert len(files)==4,files
    for f in files:
        for r in csv.DictReader(f.open()):
            n=int(r['n'])
            if n==500 and r['protocol']=='fixed':continue
            state=delta.read_state((folder/'trace_states'/r['file']).read_bytes(),r['sha'])
            m.load_state_dict(state)
            record(int(r['step']),None,pack_guard([tr[i] for i in nested[n]]),n,r['protocol'],int(r['guard_exposures']))
            for field in ('train_acc','val_acc','blind_acc','ppl'):
                assert abs(float(rows[-1][field])-float(r[field]))<1e-4,(field,r['file'])
    assert len(rows)==8*26
if __name__=='__main__':
    if task=='sweep':sweep()
    else:run()

"""Test-only comparison of SVD interventions. Predetermined criteria in PLAN.md."""
from pathlib import Path
import sys,os,json,hashlib,time
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import multiprocessing as mp
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'shakespeare'))
sys.path.insert(0,str(BASE.parent))
from model import INPUT_SHA, VALID_SHA, load_model, run_block, layer_norm, batch_triples, np, pd
from ranks import layers
from scan import ww
import weightwatcher_msd as msd
from cutoffs import *
from scipy.special import log_softmax
METHODS=['ww','half','full','min20','exact','erg']
TAGS=['sgdm','adamw','long']
def corpus():
    raw=(BASE/'input.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==INPUT_SHA
    txt=raw.decode('utf-8');dic={k:i for i,k in enumerate(sorted(set(txt)))}
    ids=np.fromiter(map(dic.__getitem__,txt),np.uint8)
    a,b=int(.90*len(ids)),int(.95*len(ids))
    assert hashlib.sha256(ids[a:b].tobytes()).hexdigest()==VALID_SHA
    return ids[:a],ids[a:b],ids[b:]
def srcpath(tag,seed):
    p=BASE/'input'/tag/f'seed_{seed}'
    if tag=='sgdm' and not p.is_dir():p=BASE.parent/'github'/'sgdm-five'/f'seed_{seed}'
    return p
def forward(data,m):
    out=[]
    for tok,y in batch_triples(data,32):
        x=m['wte'][tok]+m['wpe'][:tok.shape[1]]
        for b in range(4):x=run_block(x,m,b)
        out.append((layer_norm(x,m['ln_f'])@m['wte'].T).reshape(-1,65))
    return np.concatenate(out)
def truth(data):
    y=np.concatenate([y.ravel() for _,y in batch_triples(data,32)])
    assert np.array_equal(data[1:],y)
    return y
def find_ranks(m):
    dec={};rows=[]
    for name,(key,sl) in layers(m).items():
        w=m[key][sl].astype(float)
        u,s,v=dec[name]=np.linalg.svd(w,full_matrices=False)
        x=s*s
        ref=ww(x[None,:]);j=int(ref['dropped'][0])
        r=decide(x,j)
        assert r['ww']==int(ref['k_clip'][0]) and abs(r['alpha_ww']-ref['clip'][0])<1e-7
        a=msd.analyze_esd(x,max(w.shape),min(w.shape))[0]
        alpha=a['msd_alpha4']
        rows.append(dict(name=name,role=name[:-1],drop=j,qk=name[0] in 'QK',near=abs(alpha-2)<=.1,a4=alpha,curve=a['msd_alpha_curve'],**r))
    return pd.DataFrame(rows).set_index('name'),dec
def cases(t,dec):
    allq=t[t.qk]
    for group,r in [('near',t[t.near]),('qk',allq)]:
        if r.empty:continue
        for method in METHODS:yield group,method,dict(r[method])
    budget=int(allq.ww.sum())
    names=allq.index
    for method in METHODS+['uniform']:
        v=allq[method].values if method!='uniform' else np.ones(len(names))
        yield 'matched',method,dict(zip(names,apportion(v,budget)))
    scores=np.array([dec[n][1]**2 for n in names])
    for method,a in [('energy',scores),('relative',scores/scores.mean(axis=1,keepdims=True))]:
        yield 'matched',method,dict(zip(names,by_score(a,budget)))
def altered(m,dec,ranks):
    sources=layers(m);out=m.copy()
    for name,r in ranks.items():
        key,sl=sources[name]
        if out[key] is m[key]:out[key]=out[key].copy()
        u,s,v=dec[name];out[key][sl]=(u[:,:r]*s[:r])@v[:r]
    return out
class Compare:
    def __init__(self,data,m):
        self.data=data;self.y=truth(data);self.raw=forward(data,m)
        self.ref=self.raw.argmax(1).astype(np.uint8)
        self.log=log_softmax(self.raw.astype(float),axis=1)
        self.p=np.exp(self.log);self.idx=np.arange(len(self.y))
        self.ce=-self.log[self.idx,self.y]
        self.right=self.ref==self.y
    def score(self,new):
        raw=forward(self.data,new)
        guess=raw.argmax(1).astype(np.uint8)
        delta=self.log-log_softmax(raw.astype(float),axis=1)
        kl=(self.p*delta).sum(1);assert kl.min()>-1.e-12
        dl=delta[self.idx,self.y]
        flips=guess!=self.ref
        dacc=(guess==self.y)*1.-self.right
        win=len(self.y)//64
        block=np.stack([v[:64*win].reshape(-1,64).mean(1) for v in (kl,dl,flips,dacc)])
        return dict(kl=kl.mean(),ce=self.ce.mean()+dl.mean(),delta_ce=dl.mean(),ppl=np.exp(self.ce.mean()+dl.mean()),changed=flips.sum(),accuracy=(guess==self.y).mean(),delta_pp=100*dacc.mean(),max_logit_delta=np.abs(self.raw-raw).max()),guess,block
def work(tag,seed):
    t0=time.monotonic()
    path=srcpath(tag,seed);m=load_model(path/'final.npz');checks=json.loads((path/'checks.json').read_text())
    ident=dict(tag=tag,seed=seed)
    out=BASE/'runs'/f'{tag}_{seed}';out.mkdir(parents=True,exist_ok=True)
    t,dec=find_ranks(m)
    t.assign(**ident).to_csv(out/'ranks.csv')
    np.savez_compressed(out/'esd.npz',**{k:v[1]**2 for k,v in dec.items()})
    if tag=='sgdm' and (BASE.parent/'multiseed/ranks.csv').exists():
        a=pd.read_csv(BASE.parent/'multiseed/ranks.csv').query('seed==@seed').set_index('name').loc[t.index]
        np.testing.assert_allclose(a.a4,t.a4,atol=1e-7)
        np.testing.assert_array_equal(a.k_ww,t.ww)
        np.testing.assert_array_equal(a.k_erg,t.erg)
    train,val,test=corpus()
    valce=-log_softmax(forward(val,m).astype(float),axis=1)[np.arange(len(val)-1),truth(val)].mean()
    assert abs(valce-checks['final']['loss'])<1e-6
    c=Compare(test,m)
    base=dict(**ident,targets=len(c.y),full_ce=c.ce.mean(),full_acc=c.right.mean(),full_correct=int(c.right.sum()),val_error=valce-checks['final']['loss'])
    print('Prepared',tag,seed,len(c.y),'near',int(t.near.sum()),round(valce,6),round(c.ce.mean(),6),flush=True)
    pred={'truth':c.y,'reference':c.ref};blocks={};cache={};rows=[]
    for group,method,rr in cases(t,dec):
        label=group+'_'+method;k=tuple(sorted(rr.items()))
        if k not in cache:cache[k]=c.score(altered(m,dec,rr))
        score,pred[label],blocks[label]=cache[k]
        rows.append(dict(**base,group=group,method=method,n_proj=len(rr),names=' '.join(rr.keys()),ranks=' '.join(str(r) for r in rr.values()),budget=sum(rr.values()),**score))
    assert len({r['budget'] for r in rows if r['group']=='matched'})==1
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    np.savez_compressed(out/'predictions.npz',**pred)
    np.savez_compressed(out/'windows.npz',**blocks)
    print('Done',tag,seed,len(cache),round(time.monotonic()-t0,2),flush=True)
def gather():
    for key in ['ranks','metrics']:
        d=pd.concat([pd.read_csv(p) for p in sorted((BASE/'runs').glob('*/'+key+'.csv'))],ignore_index=True)
        d.to_csv(BASE/(key+'.csv'),index=False)
    print(d.groupby(['tag','group','method'])[['budget','kl','changed','delta_ce','delta_pp']].mean().round(7).to_string())
if __name__=='__main__':
    msd.grid();jobs=[(t,s) for s in range(1340,1345) for t in TAGS]
    if len(sys.argv)>1:jobs=[(t,s) for t,s in jobs if t in sys.argv[1:]]
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS','5'))) as pool:pool.starmap(work,jobs)
    gather()

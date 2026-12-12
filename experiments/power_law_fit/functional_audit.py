"""Original-checkpoint inference, cached by exact singular-vector selection."""
import gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

class Eval:
    def __init__(self,fn,state):
        self.fn=fn;self.state=state;self.base=dict(fn(state))
        self.base_predictions=self.base.pop('_predictions',{})
    def intervention(self,name,w,U,s,V):
        cache={}
        def run(ids):
            ids=tuple(sorted(set(ids)))
            if ids in cache:return cache[ids]
            try:
                ids=np.array(ids,int)
                new=((U[:,ids]*s[ids])@V[ids,:]).astype(w.dtype) if len(ids) else np.zeros_like(w)
                state=dict(self.state)
                if name.endswith(('.Q','.K','.V')):
                    root,role=name.rsplit('.',1);part={'Q':0,'K':1,'V':2}[role];a=state[root].copy()
                    np.split(a,3,axis=0)[part][:]=new;state[root]=a
                else:state[name]=new
                if name=='transformer.wte.weight' and 'lm_head.weight' in state:state['lm_head.weight']=new
                score=dict(self.fn(state))
                predictions=score.pop('_predictions',{})
                row={'functional_status':'ok','functional_rank':len(ids),'functional_energy_fraction':float(np.sum(s[ids]**2)/np.sum(s*s))}
                for k,v in score.items():row[k]=v;row[k+'_delta']=v-self.base[k];row[k+'_base']=self.base[k]
                for split,pred in predictions.items():
                    ref=self.base_predictions[split]
                    if np.shape(pred)!=np.shape(ref):raise ValueError('prediction alignment mismatch')
                    row[split+'_prediction_agreement']=float(np.mean(pred==ref))
                cache[tuple(ids)]=row
                return row
            except Exception as e:return {'functional_status':'error','functional_error':str(e)}
        return run

def mnist(args,ck,state):
    names=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
    md5=['f68b3c2dcbeaaa9fbdd348bbdeb94873','d53e105ee54ea40749a09fcbcd1e9432','9fb629c4189551a2d022fa330f9573f3','ec29112dd5afa0611ce80d1b7f02629c']
    def load(name,digest):
        path=list(args.evaluation.rglob(name));assert len(path)==1,name
        raw=path[0].read_bytes();assert hashlib.md5(raw).hexdigest()==digest
        a=np.frombuffer(gzip.decompress(raw),dtype=np.uint8,offset=16 if 'images' in name else 8)
        return a.reshape(-1,784).astype(np.float32)/255 if 'images' in name else a
    X,Y,T,Z=[load(n,d) for n,d in zip(names,md5)]
    va=state['val'];tr=np.setdiff1d(np.arange(len(Y)),va)
    data={'train':(X[tr],Y[tr]),'validation':(X[va],Y[va]),'test':(T,Z)}
    def fn(s):
        o={};predictions={}
        for split,(x,y) in data.items():
            right=0;loss=0.;preds=[]
            for i in range(0,len(y),1024):
                a=x[i:i+1024]
                for j in (0,2,4):
                    a=a@s[f'{j}.weight'].T+s[f'{j}.bias']
                    if j!=4:a=np.maximum(a,0)
                b=y[i:i+1024];pred=a.argmax(1);preds.append(pred);right+=int((pred==b).sum());loss+=float((logsumexp(a,axis=1)-a[np.arange(len(b)),b]).sum(dtype=float))
            o[split+'_accuracy']=right/len(y);o[split+'_nll']=loss/len(y)
            predictions[split]=np.concatenate(preds)
        o['_predictions']=predictions
        return o
    ev=Eval(fn,state)
    if ck.name=='final.npz':
        h=json.loads((ck.parent/'history.jsonl').read_text().splitlines()[-1])
        assert round(ev.base['test_accuracy']*10000)==h['test_correct'],'MNIST baseline replay mismatch'
        assert round(ev.base['validation_accuracy']*6000)==h['val_correct'],'MNIST validation replay mismatch'
    return ev

def shakespeare(args,ck,state):
    import torch
    root=args.source/'short_test_adamw_graft'/'experiments'
    src=root/'2026-11-24_five_seeds'
    from corpus import ensure_corpus
    corpus=ensure_corpus(src)
    variant=args.cohort.removeprefix('joint-mp-tail-input-')
    if args.cohort.startswith('joint-mp-tail-input-'):
        sys.path.insert(0,str(root/'2026-12-09_correlation_architectures'))
        import experiment as ex
        ex.frozen.verify();ex.run.runtime.DEVICE='cpu';ex.run.runtime.initialize()
        base=ex.base;model,_,_,_=ex.setup(variant,1340)
    else:
        sys.path.insert(0,str(src/'frozen_source'/'short_test'))
        import common as base
        model=base.GPT(base.GPTConfig(**base.ARCHITECTURE))
    data=base.load_data(corpus)
    def fn(s):
        model.load_state_dict({k:torch.from_numpy(np.asarray(v).copy()) for k,v in s.items()},strict=True)
        out={};predictions={};preds=[]
        # Observe the exact logits from the frozen full_eval, without a second inference pass.
        def capture(_module,_args,result):
            logits=result[0] if isinstance(result,(tuple,list)) else result
            preds.append(logits.argmax(-1).detach().cpu().numpy().reshape(-1))
        hook=model.register_forward_hook(capture)
        try:
            with torch.no_grad():
                for split in ('validation','test','train'):
                    preds.clear()
                    v=base.full_eval(model,data[split])
                    predictions[split]=np.concatenate(preds)
                    if len(predictions[split])!=v['evaluated_targets']:raise ValueError('prediction count mismatch')
                    out.update({split+'_accuracy':v['next_character_accuracy'],split+'_nll':v['loss_nats_per_character'],split+'_ppl':v['perplexity']})
        finally:hook.remove()
        out['_predictions']=predictions
        return out
    ev=Eval(fn,state)
    manifest=ck.parent/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text());r=next(x for x in m['rows'] if x['role']==ck.stem)
        assert abs(ev.base['validation_nll']-r['recorded_validation_loss'])<1e-5,'Shakespeare baseline mismatch'
    else:
        check=ck.parent/'checks.json'
        if not check.exists():raise RuntimeError('no independently recorded baseline loss')
        r=json.loads(check.read_text())
        if ck.stem in r:ref=r[ck.stem].get('recorded',r[ck.stem].get('loss'))
        elif 'final' in r:ref=r['final'].get('loss',r['final'].get('validation',{}).get('loss_nats_per_character'))
        else:ref=None
        if ref is None or abs(ev.base['validation_nll']-ref)>1e-5:raise RuntimeError('Shakespeare baseline mismatch')
    return ev

def evaluator(args,ck):
    with np.load(ck,allow_pickle=False) as z:state={k:z[k] for k in z.files}
    if args.cohort.startswith('setol-LR-'):return mnist(args,ck,state)
    return shakespeare(args,ck,state)

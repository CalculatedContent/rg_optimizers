"""Map canonical spectrum IDs to training archives and verify one matrix at a time."""
from weights import HERE, read
from collections import defaultdict
import csv, json, hashlib, numpy as np, sys

MANIFESTS=('atlas','extra')
def groups():
    out=defaultdict(list)
    sources={}
    for part in MANIFESTS:
        for r in csv.DictReader((HERE.parent/(part+'.csv')).open()):
            g=r['group']
            if not g.startswith(('AdamW','SGDM','Muon-')): continue
            s,t=int(r['seed']),int(r['step'])
            if r['source'].isdigit(): source=int(r['source'])
            elif g=='SGDM': source='sg1344' if t==19000 else 16453657998
            elif g=='AdamW' and s in (1340,1341):source=(14921440447,14921465725)[s-1340]
            else:source=sources[g,s,t]
            if (g,s,t) in sources: assert sources[g,s,t]==source
            sources[g,s,t]=source
            out[g,s,t,source].append(r)
    assert sum(map(len,out.values()))==790
    return out

def lookup():
    return {k:np.asarray(x) for part in MANIFESTS for k,x in json.loads((HERE.parent/(part+'.json')).read_text()).items()}

def fetch_state(key):
    g,s,t,source=key
    return next((a,b) for step,a,b in read(source,s) if step==t)

def target(row):
    b,role=row['block'],row['role']
    if role in ('token_embedding','position_embedding'):
        return ('transformer.'+('wte' if role=='token_embedding' else 'wpe')+'.weight',slice(None))
    root=f'transformer.h.{b}.'
    if role in ('Q','K','V'):
        index='QKV'.index(role)
        return root+'attn.c_attn.weight',slice(index*128,(index+1)*128)
    return root+dict(O='attn.c_proj',mlp_up='mlp.c_fc',mlp_down='mlp.c_proj')[role]+'.weight',slice(None)

def factors(state,row,reference):
    key,sl=target(row);w=state[key][sl].astype(float)
    u,s,vt=np.linalg.svd(w,full_matrices=False)
    x=reference[row['label']]
    if hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()!=row['digest']: raise ValueError('manifest mismatch '+row['label'])
    err=np.linalg.norm(s[::-1]**2-x)/np.linalg.norm(x)
    if err>1e-9: raise ValueError((row['label'],err))
    return u,s,vt,err

def validate(i):
    key,items=list(groups().items())[i]
    st,loss=fetch_state(key)
    assert np.array_equal(st['transformer.wte.weight'],st['lm_head.weight'])
    err=max(factors(st,r,ref)[-1] for r in items)
    return dict(index=i,group=key[0],seed=key[1],step=key[2],source=key[3],matrices=len(items),max_spectrum_error=err,validation_nll=loss,status='verified')

if __name__=='__main__':
    ref=lookup()
    writer=None
    for i,k in enumerate(groups()):
        if str(k[-1]) in sys.argv[1:]:
            record=dict(index=i,group=k[0],seed=k[1],step=k[2],source=k[3],matrices=len(groups()[k]),max_spectrum_error='',validation_nll='',status='deferred')
        else:
            record=validate(i)
        if writer is None:
            writer=csv.DictWriter(sys.stdout,fieldnames=list(record))
            writer.writeheader()
        writer.writerow(record)

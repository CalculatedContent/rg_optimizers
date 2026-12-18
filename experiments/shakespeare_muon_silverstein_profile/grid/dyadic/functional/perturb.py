"""Single-weight SVD truncation. Each intervention starts from pristine weights."""
import numpy as np
import math
from plan import target,factors
from evaluate import evaluate,panel,sampled

def metrics(modes,s):
    # Squared normalized coefficients in each singular vector.
    mass=modes**2
    mass=mass/mass.sum(axis=0)
    h=-(mass*np.log(np.maximum(mass,1.e-300))).sum(axis=0)/np.log(len(modes))
    ipr=(mass**2).sum(axis=0)
    return dict(entropy=h,ipr=ipr,pr=1/ipr,pr_norm=1/(len(modes)*ipr),max_mass=mass.max(axis=0))

class Intervention:
    def __init__(self,st,row,ref):
        self.st=st
        self.name,self.sl=target(row)
        self.u,self.s,self.vt,self.err=factors(st,row,ref)
        self.vec=dict(u=metrics(self.u,self.s),v=metrics(self.vt.T,self.s))
    def change(self,rank):
        u,s,vt=self.u,self.s,self.vt
        if not 0<=rank<=len(s):raise ValueError(rank)
        st=dict(self.st)
        a=st[self.name].copy()
        w=(u[:,:rank]*s[:rank])@vt[:rank]
        w0=a[self.sl]
        rel=np.linalg.norm(w0-w)/np.linalg.norm(s)
        energy=(s[:rank]@s[:rank])/(s@s)
        assert abs(rel**2-(1-energy))<1.e-10
        if rank<len(s):
            a[self.sl]=w
            st[self.name]=a
            if self.name=='transformer.wte.weight':
                assert np.array_equal(self.st['lm_head.weight'],self.st[self.name])
                st['lm_head.weight']=a
        o=dict(rank=rank,spectrum_relative_l2=self.err,retained_energy=energy,residual_F=rel)
        for side,vals in self.vec.items():
            for stat,v in vals.items():
                for label,x in [('keep',v[:rank]),('omit',v[rank:])]:
                    o[f'{side}_{stat}_{label}']=float(x.mean()) if len(x) else None
        return st,o

def scores(st,data):
    out={}
    for split,tok in data.items():
        r=panel(st,tok) if isinstance(tok,tuple) else evaluate(st,tok)
        out.update({split+'_'+m:r[m] for m in ('nll','accuracy','targets')})
        out[split+'_ppl']=math.exp(r['nll'])
    return out

def compare(st,data,base):
    out=scores(st,data)
    for split in data:
        for k in ('nll','accuracy','ppl'):
            name=split+'_'+k
            out[name+'_base']=base[name]
            out[name+'_delta']=out[name]-base[name]
        name=split+'_ppl'
        out[name+'_pct']=100*(out[name]/base[name]-1.)
    return out

"""Construct rank-k approximations from dense moments, one matrix at a time."""
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh, qr, solve

ROLES = ('Q','K','V','O','FC1','FC2')
PATH = dict(zip(ROLES, ('attn.c_attn',)*3+('attn.c_proj','mlp.c_fc','mlp.c_proj')))
KEYS = [str(b)+'.'+r for b in range(4) for r in ROLES]
MLP = [key for key in KEYS if '.FC' in key]
ATT = [key for key in KEYS if key not in MLP]


def split(state):
    weights = {}
    for key in KEYS:
        b,r = key.split('.')
        w = state[f'transformer.h.{b}.{PATH[r]}.weight']
        if r in ('Q','K','V'):
            w = np.split(w,3)[ROLES.index(r)]
        weights[key] = w
    return weights


def pack(L,R):
    """Interpolative storage. The identity part of the left factor is implicit."""
    m,k = L.shape
    ids = qr(L.T,pivoting=True,mode='economic')[2]
    base = L[ids[:k]]
    rows = base @ R
    coef = solve(base.T,L[ids[k:]].T).T
    order = np.argsort(ids).astype(np.uint8 if m<=256 else np.uint16)
    rows,coef = rows.astype('f'),coef.astype('f')
    assert np.linalg.norm(np.vstack((rows,coef@rows))[order]-L@R) < 1e-5*np.linalg.norm(L@R)
    return rows,coef,order


class Book:
    def __init__(self,state,moments):
        self.W = split(state)
        self.bases,self.s,self.mass = {},{},{}
        for key,w in self.W.items():
            b,r = key.split('.')
            C = moments[f'{b}.{PATH[r]}']
            U,s,Vt = np.linalg.svd(w.astype(float),full_matrices=False)
            # Diagonalize W C W^T inside its range. No centering or task gradient.
            D = s[:,None]*Vt
            val,vec = eigh(D@C@D.T,driver='evd')
            self.bases[key] = dict(moment=U@vec[:,::-1], svd=U)
            self.s[key] = s
            self.mass[key] = np.maximum(val[::-1],0)

    @lru_cache(maxsize=None)
    def factors(self,key,k,method='moment'):
        L = self.bases[key][method][:,:k]
        return pack(L,L.T @ self.W[key])

    def saving(self,key,k):
        m,n = self.W[key].shape
        return int(4*(m-k)*(n-k)-m*(1 if m<=256 else 2))

    def export(self,state,plan,method):
        out = {key:v for key,v in state.items() if not key.startswith('transformer.h.')
               or '.ln_' in key}
        del out['lm_head.weight']  # Tied to the token table.
        for key,w in self.W.items():
            if key in plan:
                for suffix,v in zip(('rows','coef','order'),self.factors(key,plan[key],method)):
                    out[key+'.'+suffix] = v
            else:
                out[key+'.dense'] = w
        return out

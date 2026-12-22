"""Frozen MLP projector experiment. See README for how to interpret occupations."""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from wwpkg.WW_sharp_mp import fit_sharp_mp, sharp_mp_erg

RANKS = (1,2,4,8,12,16,24,32,48,64,96,128,192,256)
REPS, STEPS, BATCH, CAL = 3, 96, 384, 8192
TEMP = 2.
EYE = np.eye(256, dtype=np.float32)

def save(folder, name, rows):
    with (folder/(name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def metrics(logits, y):
    return int((logits.argmax(1)!=y).sum()),float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]))

def orth(z):
    # QR retraction with sign alignment, keeping the momentum in the same frame.
    q,r=np.linalg.qr(z,mode="reduced")
    return q*np.where(np.diag(r)<0,np.float32(-1),np.float32(1))

def update(q, mom, grad, step, partition=None):
    if partition is not None:
        k,n=partition
        grad[:k,n:]=0.
        grad[k:,:n]=0.
    # Tangent space of the Grassmannian. Rotate each occupied basis toward its complement.
    g=grad-q@(q.T@grad)
    mom=.87*mom+g
    mom-=q@(q.T@mom)
    rate=.12*(.06+.94*np.cos(np.pi*(step-1)/(2*STEPS))**2)
    z=q-(rate/max(float(np.linalg.norm(mom)),1.e-9))*mom
    if partition is None:
        return orth(z),mom
    out=np.zeros_like(q)
    if n:
        out[:k,:n]=orth(z[:k,:n])
    if n<q.shape[1]:
        out[k:,n:]=orth(z[k:,n:])
    return out,mom

def sector_basis(rank,k,exchange):
    n=min(rank,k)
    if exchange:
        n-=min(max(1,round(rank/8)),n,256-k-(rank-n))
    return EYE[:,np.r_[0:n,k:k+rank-n]].copy(), (k,n)

class Sweep:
    def __init__(self, folder, layer):
        info=json.loads((folder/"provenance.json").read_text())
        self.info=info
        self.common=dict(dataset=info["dataset"],seed=info["seed"],layer=layer)
        self.active={"FC1":[0],"FC2":[1],"joint":[0,1]}[layer]
        self.joint=len(self.active)==2
        self.first=self.active[0]
        data=np.load(folder/"inputs.npz")
        self.A=[np.ascontiguousarray(data[f"fc{j}_weight"].T) for j in (1,2,3)]
        self.b=[data[f"fc{j}_bias"] for j in (1,2,3)]
        self.V,self.B,self.spec,self.ent,self.cut,self.spectral={},{},{},{},{},[]
        for j in self.active:
            v,s,u=np.linalg.svd(self.A[j].astype(float),full_matrices=False)
            self.V[j]=np.ascontiguousarray(v,dtype=np.float32)
            self.B[j]=np.ascontiguousarray(s[:,None]*u,dtype=np.float32)
            self.spec[j]=e=s**2
            self.ent[j]=-np.sum(v**2*np.log(np.maximum(v**2,1e-300)),0)
            row=fit_sharp_mp(e,self.A[j].shape)
            assert row["converged"] and not row["alpha_at_bound"] and 0<row["k"]<256, row
            self.cut[j]=k=int(row["k"])
            erg=sharp_mp_erg(e,row["alpha"],row["tail_onset"],row["posterior_k"])
            self.spectral.append(dict(**self.common,component="FC"+str(j+1),
                slope_mp_k=k,alpha=row["alpha"],onset=row["tail_onset"],erg_k=erg["num_ERG_spikes"]))
        print(self.spectral,flush=True)
        x,y=data["xtrain"],data["ytrain"]
        tr,va=data["train"],data["validation"]
        self.train=self.inputs(x[tr],y[tr])
        self.val=self.inputs(x[va],y[va])
        self.test=self.inputs(data["xt10k"],data["yt10k"])
        self.full={}
        for name,(a,t) in [("validation",self.val),("test",self.test)]:
            self.full[name]=metrics(self.forward(a,{}),t)[0]*100/len(t)
            assert int(round(len(t)*(1-self.full[name]/100)))==info[name]["correct"]
        self.teacher=softmax(self.forward(self.train[0],{})/TEMP,axis=1)
        self.activ={}
        if not self.joint:
            # Best output reconstruction on train under rank restriction: left projection.
            a=self.train[0]@self.B[self.first]
            self.left=np.linalg.eigh(a.T@a)[1][:,::-1].copy()
        self.ranks,self.occ,self.natural,self.detail=[],[],[],[]

    def inputs(self,x,y):
        a=x.astype(np.float32)/255
        if self.first==1:
            a=np.maximum(a@self.A[0]+self.b[0],0.)
        return a@self.V[self.first],y

    def forward(self,x,frames,grad_target=None,left=None):
        cache={}
        for j in range(self.first,2):
            if j not in self.active:
                x=np.maximum(x@self.A[j]+self.b[j],0.)
                cache[j]=(x,)
                continue
            z=x if j==self.first else x@self.V[j]
            if j in frames:
                q=frames[j]
                t=z@q
                h=t@(q.T@self.B[j])
            else:
                t=None
                h=z@self.B[j]
                if left is not None:
                    h=(h@left)@left.T
            x=np.maximum(h+self.b[j],0.)
            cache[j]=(x,z,t)
        pred=x@self.A[2]+self.b[2]
        if grad_target is None:
            return pred
        # KL(teacher || compressed), at temperature two.
        g=((softmax(pred/TEMP,axis=1)-grad_target)/(TEMP*len(x)))@self.A[2].T
        gradients={}
        for j in range(1,self.first-1,-1):
            g*=cache[j][0]>0
            if j not in self.active:
                g=g@self.A[j].T
                continue
            _,z,t=cache[j]
            q=frames[j]
            h=g@self.B[j].T
            gradients[j]=z.T@(h@q)+h.T@t
            if j>self.first:
                g=((h@q)@q.T)@self.V[j].T
        return gradients

    def score(self,frames,left=None,part="val"):
        x,y=getattr(self,part)
        return metrics(self.forward(x,frames,left=left),y)

    def optimize(self,rank,rep,blocked=False,exchange=False):
        seed=np.random.SeedSequence([self.common["seed"],rep,4619])
        rng=np.random.default_rng(seed)
        ix=rng.choice(len(self.train[0]),size=CAL,replace=False)
        frames,parts={},{}
        for j in self.active:
            if blocked or exchange:
                frames[j],part=sector_basis(rank,self.cut[j],exchange)
                if blocked:
                    parts[j]=part
            else:
                frames[j]=EYE[:,:rank].copy()
        moments={j:np.zeros_like(q) for j,q in frames.items()}
        best=self.score(frames)
        choice=(best,0,frames)
        if rank==256 or (blocked and not exchange and rank==self.cut[self.first]):
            return choice
        for step in range(1,STEPS+1):
            ids=ix[rng.integers(CAL,size=BATCH)]
            grads=self.forward(self.train[0][ids],frames,self.teacher[ids])
            nxt={}
            for j,q in frames.items():
                nxt[j],moments[j]=update(q,moments[j],grads[j],step,parts.get(j))
            frames=nxt
            if step%16==0:
                score=self.score(frames)
                if score<choice[0]:
                    choice=(score,step,frames)
        return choice

    def record(self,r,method,solutions):
        # All solutions have already been chosen with validation scores only.
        rows=[]
        for rep,(score,step,fs,left) in enumerate(solutions):
            te=self.score(fs,left,"test")
            rows.append(dict(**self.common,rank=r,method=method,rep=rep,step=step,
                val_error_pct=score[0]/50,val_ce=score[1],test_error_pct=te[0]/100,test_ce=te[1],
                dense_error_pct=self.full["test"],dense_val_pct=self.full["validation"]))
        self.detail.extend(rows)
        avg={k:float(np.mean([b[k] for b in rows])) for k in list(rows[0])[7:]}
        self.ranks.append(dict(**self.common,rank=r,method=method,**avg))
        if method not in ("rotate","block","joint"):
            return
        for j in self.active:
            ident=dict(**self.common,rank=r,method=method,component="FC"+str(j+1))
            qs=np.stack([sol[2][j] for sol in solutions]).astype(float)
            p=np.sum(qs**2,axis=-1)
            d=np.mean(qs@qs.transpose(0,2,1),axis=0)
            n=np.linalg.eigvalsh(d)[::-1]
            k=self.cut[j]
            assert np.max(np.abs(qs.transpose(0,2,1)@qs-np.eye(r)))<2e-5
            assert abs(p.mean(0).sum()-r)<1e-4 and n.min()>-1e-5 and n.max()<1.00001
            if method=="block":
                assert np.max(np.abs(d[:k,k:]))<1e-9
            for i,lam in enumerate(self.spec[j]):
                self.occ.append(dict(**ident,mode=i+1,lambda_raw=lam,p_mean=p[:,i].mean(),
                    p_sd=p[:,i].std(),offblock_sq=float(np.sum(d[:k,k:]**2)),entropy_v=self.ent[j][i],slope_mp_k=k))
            for i,nu in enumerate(n):
                self.natural.append(dict(**ident,index=i+1,occupation=nu))

    def run(self,folder,ranks=RANKS):
        t0=time.time()
        folder.mkdir(parents=True,exist_ok=True)
        grid=set(ranks)
        if not self.joint and ranks==RANKS:
            grid.add(self.cut[self.first])
            erg=self.spectral[0]["erg_k"]
            if np.isfinite(erg) and 0<erg<=256:
                grid.add(int(erg))
        for r in sorted(grid):
            fs={j:EYE[:,:r] for j in self.active}
            self.record(r,"joint_svd" if self.joint else "svd",[(self.score(fs),0,fs,None)])
            if not self.joint:
                j=self.first
                ent={j:EYE[:,np.argsort(self.ent[j])[:r]]}
                self.record(r,"entropy",[(self.score(ent),0,ent,None)])
                left=self.left[:,:r]
                self.record(r,"activation",[(self.score({},left),0,{},left)])
            for block in ([False] if self.joint else [False,True]):
                solutions=[]
                for rep in range(REPS):
                    result=self.optimize(r,rep,block)
                    if not self.joint and r<256:
                        exchange=self.optimize(r,rep,block,True)
                        result=min(result,exchange,key=lambda a:a[0])
                    solutions.append((*result,None))
                self.record(r,"joint" if self.joint else "block" if block else "rotate",solutions)
            print("rank",r,"elapsed",round(time.time()-t0,2),flush=True)
        for name,rows in [("ranks",self.ranks),("occupations",self.occ),("natural",self.natural),
                          ("replicates",self.detail),("spectral",self.spectral)]:
            save(folder,name,rows)
        (folder/"provenance.json").write_text(json.dumps(self.info,indent=2))

if __name__=="__main__":
    Sweep(Path("verified"),sys.argv[1]).run(Path("results"))

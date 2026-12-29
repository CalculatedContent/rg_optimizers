"""Independently fit the square MP null on the same shared-window AD objective."""
import argparse,json,numpy as np,zipfile
from scipy.optimize import minimize_scalar
def ad(p):
    n=len(p);q=np.clip(p,1e-12,1-1e-12)
    return max(0.,float(-1-np.dot(2*np.arange(n)+1,np.log(q)+np.log1p(-q[::-1]))/n**2))
def score(x,s,ks):
    t=np.arcsin(np.sqrt(np.clip(x/(4*s),0,1)))
    p=(2*t+np.sin(2*t))/np.pi
    if any(1-p[-k]<=1e-12 for k in ks):return 1e6
    return ad(p)+np.mean([ad((p[-k+1:]-p[-k])/(1-p[-k])) for k in ks])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--weights',required=True);ap.add_argument('--archives',required=True);a=ap.parse_args()
    z=np.load(a.weights)
    for m in sorted(z.files):
        x=np.sort(np.linalg.svd(z[m].astype(float),compute_uv=False)**2)
        with zipfile.ZipFile(f'{a.archives}/muon-tail-profile-{m}.zip') as f:
            rows=[json.loads(l) for l in f.read('profile.jsonl').decode().splitlines()]
        ks=next([v['k'] for v in r['tail_windows']] for r in rows if r.get('joint_ad') is not None)
        obj=lambda ls:score(x,np.exp(ls),ks)
        grid=np.linspace(np.log(x.max()/4*.25),np.log(x.max()*100),4096)
        val=np.array([obj(ls) for ls in grid])
        minima=[i for i in range(1,len(grid)-1) if val[i]<=val[i-1] and val[i]<=val[i+1] and val[i]<1e5]
        results=[minimize_scalar(obj,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-13}) for i in minima]
        r=min(results,key=lambda r:r.fun)
        print(json.dumps(dict(matrix=m,scale=float(np.exp(r.x)),joint_ad=float(r.fun),grid_points=len(grid),local_minima=len(minima),windows=ks)))
if __name__=='__main__':main()

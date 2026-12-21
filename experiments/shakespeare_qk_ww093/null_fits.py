"""Test whether a low exponent persists under a change of relative basis."""
import sys
import pandas as pd
from pathlib import Path
import numpy as np
from analyze import SEED, rotations, fit, DRAWS
from read_pt import checkpoints
import zipfile
def run(src,out,n=64):
    with zipfile.ZipFile(src) as z:
        st,=[c['progress']['best_state'] for _,c in checkpoints(z) if c['progress']['best_step']==24000]
    draws=[]
    spectra={}
    expected=pd.read_csv(out/'rotations.csv.gz').query('step==24000 and scope=="block_sum"')
    for b in range(4):
        c=st[f'transformer.h.{b}.attn.c_attn.weight'].astype(float)
        Q,K,_=np.split(c,3)
        rng=np.random.default_rng([SEED,b])
        energies=expected[expected.block==b].energy.to_numpy()
        q,k=Q.reshape(4,32,128),K.reshape(4,32,128)
        aq=np.linalg.qr(q.transpose(0,2,1),mode='r')
        ak=np.linalg.qr(k.transpose(0,2,1),mode='r')
        modes=np.empty((DRAWS,4,32))
        for t in range(DRAWS):
            R=rotations(rng)
            modes[t]=np.linalg.svd(aq@R@ak.transpose(0,2,1),compute_uv=False)**2
            if t>=n:continue
            for h in range(4):
                part=q[h].T@R[h]@k[h]
                xh=np.linalg.svd(part,compute_uv=False)**2
                np.testing.assert_allclose(xh[:32],modes[t,h],rtol=1.e-9,atol=1.e-13)
                draws.append(dict(block=b,scope="head",head=h,draw=t+1,**fit(xh,part.shape)))
            w=Q.T@(R@K.reshape(4,32,128)).reshape(128,128)
            x=np.linalg.svd(w,compute_uv=False)**2
            assert np.isclose(x.sum(),energies[t],rtol=1.e-11)
            draws.append(dict(block=b,scope="block_sum",head=None,draw=t+1,**fit(x,w.shape)))
        spectra[f'b{b}']=modes
        print('Refitted block',b,flush=True)
    assert len(draws)==20*n
    np.savez_compressed(out/'head_null_spectra.npz',**spectra)
    df=pd.DataFrame(draws)
    df.to_csv(out/'rotated_fits.csv',index=False)
    print(df.groupby(['block','scope'])[['mle_alpha','slope_alpha']].agg(['count','median','min','max']))
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))

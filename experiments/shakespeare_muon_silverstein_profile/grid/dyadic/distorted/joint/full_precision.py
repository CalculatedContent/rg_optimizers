"""Restore full float64 grid seeds and run exactly the same 10/20/30% refinement."""
from run_joint import HERE, BASE, exp
from accelerate import solve, cpu
import argparse
import numpy as np
import pandas as pd

def recover(width):
    grid=pd.read_csv(BASE/f'grid_{width}.csv.gz',float_precision='round_trip')
    joint=grid[grid.method=='joint'].copy()
    assert len(joint)==80 and joint.label.is_unique and joint.status.eq('ok').all()
    train,_=exp.inputs(width,16)
    bank=exp.where(width)
    rows=[];cache={}
    shapes=np.asarray(exp.MODELS)[exp.panel.IDS]
    for row in joint.to_dict('records'):
        target=np.array([row['alpha'],row['k'],row['ratio']])
        idx,=np.flatnonzero(np.all(np.isclose(shapes,target,rtol=1e-12,atol=0),axis=1))
        i=exp.panel.IDS[idx]
        if i not in cache:
            cache[i]=exp.report.read(bank,i) if (bank/f'{i}.npy').exists() else solve(128/width,i,cpu)
        z,F=cache[i]
        x=train[row['label']][0]
        scale0=np.median(x)/np.interp(.5,F,z)
        scales=scale0*np.exp(exp.panel.OFF)
        j,=np.flatnonzero(np.isclose(scales,row['scale'],rtol=1e-12,atol=0))
        scale=scale0*np.exp(exp.panel.OFF[j])
        assert float('%.14g'%scale)==row['scale']
        pp=np.interp(x/scale,z,F,left=0.,right=1.)
        assert np.isclose(exp.report.calc(pp)[0][2],row['loss'],rtol=1e-10,atol=1e-13)
        row.update(scale=scale,alpha=shapes[idx,0],k=int(shapes[idx,1]),ratio=shapes[idx,2])
        rows.append(row)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    args=p.parse_args()
    for width in args.widths:
        rows=recover(width)
        exp.HERE=HERE/f'full_{width}'
        exp.HERE.mkdir(exist_ok=True)
        pd.DataFrame(rows)[['label','alpha','k','scale','ratio']].to_csv(exp.HERE/'seeds.csv',index=False,float_format='%.17g')
        print('Recovered',width,len(rows),flush=True)
        exp.refine(rows,[width],16,args.workers,['joint'])
        print('Finished',width,flush=True)

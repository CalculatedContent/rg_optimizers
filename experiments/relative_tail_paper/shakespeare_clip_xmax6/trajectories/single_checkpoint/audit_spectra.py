"""Compare two raw-spectrum WeightWatcher cutoffs for each matrix, keeping every upper eigenvalue."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.constants import EVALS_THRESH


def read(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def candidates(spectrum, raw, clipped):
    full=np.sort(np.asarray(spectrum,dtype='float64'))
    eligible=full[full>EVALS_THRESH]
    assert len(eligible)>=20
    fit=WWFit(eligible)
    assert np.isclose(fit.alpha,float(raw['alpha']),rtol=1e-10) and np.isclose(fit.D,float(raw['D']),rtol=1e-10)
    def at_cutoff(row):
        target=float(row['xmin'])
        i=np.abs(fit.xmins-target).argmin()
        assert np.isclose(fit.xmins[i],target,rtol=8e-11,atol=2e-12)
        return len(eligible)-i,fit.xmins[i],fit.alphas[i],fit.Ds[i]
    k0,x0,a0,d0=at_cutoff(raw)
    k1,x1,a1,d1=at_cutoff(clipped)
    r=int(clipped['actual_removed'])
    assert k0==int(raw['k_retained']) and k1==int(clipped['k_retained'])+r
    assert np.isclose(a0,fit.alpha,rtol=1e-12) and np.isclose(d0,fit.D,rtol=1e-12)
    assert d1>=d0-1e-12
    return dict(N=len(full),raw_k=k0,raw_xmin=x0,raw_alpha=a0,raw_D=d0,actual_removed=r,
                clipped_k=int(clipped['k_retained']),clipped_xmin=x1,clipped_alpha=float(clipped['alpha']),
                clipped_D=float(clipped['D']),alternative_full_k=k1,alternative_full_alpha=a1,
                alternative_full_D=d1,delta_D=d1-d0,ratio_D=d1/d0,ratio_k=k1/k0,ratio_xmin=x1/x0,
                delta_alpha=a1-a0,gap_D_times_sqrt_raw_k=(d1-d0)*np.sqrt(k0))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',required=True,type=Path)
    cli.add_argument('--all-checkpoints',action='store_true',
                     help='Include the full archived grid, including the prior 33k SGDM supplement')
    cli.add_argument('--output',type=Path,help='Optional CSV output path')
    args=cli.parse_args()
    output=args.output or Path(__file__).with_name('candidate_audit_all.csv' if args.all_checkpoints else 'candidate_audit.csv')
    summary=read(args.source/'summary.csv')
    arms={r['arm'] for r in summary}
    group_min={arm:min((float(r['test_ppl']),int(r['step'])) for r in summary if r['arm']==arm and r['mode']=='off')[1] for arm in arms}
    data={}
    for r in read(args.source/'layer_fits.csv'):
        arm,seed,step=r['arm'],int(r['seed']),int(r['step'])
        if args.all_checkpoints or step in (20000,group_min[arm]):
            key=arm,seed,step
            unit=data.setdefault(key,{}).setdefault(r['layer'],{})
            assert r['mode'] not in unit
            unit[r['mode']]=r
    rows=[]
    with ZipFile(args.source/'spectra.zip') as archive:
        for (arm,seed,step), matrices in sorted(data.items()):
            with np.load(io.BytesIO(archive.read(f'spectra/{arm}_{seed}_{step}.npz')),allow_pickle=False) as pack:
                assert len(matrices)==18 and set(matrices)==set(pack.files)
                for label, p in sorted(matrices.items()):
                    x=candidates(pack[label],p['off'],p['strict_six'])
                    rows.append(dict(arm=arm,seed=seed,step=step,group_min=step==group_min[arm],layer=label,**x))
    with output.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows([{k:format(v,'.12g') if isinstance(v,float) else v for k,v in row.items()} for row in rows])


if __name__=='__main__':
    main()

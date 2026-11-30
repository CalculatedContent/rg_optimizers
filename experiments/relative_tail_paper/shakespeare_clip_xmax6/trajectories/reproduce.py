"""Refit the full Shakespeare spectra and rebuild seed-level and group curves."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from adapter import fit_spectrum

HERE = Path(__file__).resolve().parent
ARMS = ('sgdm','native','modified')
CONDITIONS = ('off','strict_six','only_raw_alpha_over_6')
KEY = ['arm','seed','step']


def weighted(group):
    weight=(group.k_retained/group.N)/(group.D+.02)
    return np.average(group.alpha,weights=weight)


def reconstruct(source, arms):
    sources=json.loads((source/'sources_adam_and_supplement.json').read_text())
    hashes={r['spectra_file']:r['spectra_sha256'] for r in sources}
    sgdm_sources=json.loads((source/'sgdm_sources.json').read_text())
    hashes.update({r['spectra']:r['spectra_sha256'] for r in sgdm_sources})
    if len(hashes)!=100:
        raise ValueError('Expected 95 archived states and five verified 33k supplements')
    refs=pd.read_csv(source/'original_layer_reference.csv.gz')
    metrics=pd.read_csv(source/'original_seed_reference.csv').set_index(KEY)
    records=[]
    seeds=[]
    for (arm,seed,step), ref in refs[refs.arm.isin(arms)].groupby(KEY,sort=True):
        key=arm,int(seed),int(step)
        original=metrics.loc[key]
        path=source/'spectra'/f'{arm}_{seed}_{step}.npz'
        if sha256(path.read_bytes()).hexdigest()!=hashes[path.relative_to(source).as_posix()]:
            raise ValueError(f'Incorrect spectrum checksum for {key}')
        supplement=arm=='sgdm' and step==33000
        unit=[]
        with np.load(path,allow_pickle=False) as pack:
            assert len(ref)==18 and set(ref.layer)==set(pack.files)
            for row in ref.itertuples(index=False):
                raw,_,strict=fit_spectrum(pack[row.layer])
                assert int(row.N)==raw['N'] and int(row.k)==raw['k_retained']
                assert 0<=strict['actual_removed']<=6 and strict['k_retained']+strict['actual_removed']==strict['k_public']
                # The pre-existing 33k replay has a documented small floating-point difference.
                np.testing.assert_allclose([raw['alpha'],raw['D']],[row.alpha,row.D],
                                           rtol=3e-5 if supplement else 2e-7,
                                           atol=4e-7 if supplement else 2e-8,
                                           err_msg=f'{key}, {row.layer}')
                for fit in (raw,strict):
                    unit.append(dict(arm=arm,seed=seed,step=step,layer=row.layer,**fit))
        records.extend(unit)
        layer=pd.DataFrame(unit)
        off=layer.loc[layer['mode']=='off']
        strict=layer.loc[layer['mode']=='strict_six']
        gated=pd.concat([off.loc[off.raw_alpha<=6],strict.loc[strict.raw_alpha>6]])
        assert len(gated)==gated.layer.nunique()==18
        raw_alpha=weighted(off)
        np.testing.assert_allclose(raw_alpha,original.alpha,rtol=3e-5 if supplement else 2e-7,atol=1e-8)
        for name,frame in zip(CONDITIONS,(off,strict,gated)):
            seeds.append(dict(arm=arm,seed=seed,step=step,mode=name,alpha=weighted(frame),
                              test_loss=original.test_loss,test_ppl=original.test_ppl,
                              archived_alpha=original.alpha,changed=int(frame.actual_removed.gt(0).sum()),
                              total_removed=int(frame.actual_removed.sum()),n_matrices=len(frame),
                              observation='validated 33k replay' if supplement else 'direct archived weights'))
    seeds=pd.DataFrame(seeds)
    group=seeds.groupby(['arm','mode','step','observation'],as_index=False)
    summary=group.agg(n_seeds=('seed','nunique'),alpha=('alpha','mean'),alpha_sem=('alpha','sem'),
                      test_ppl=('test_ppl','mean'),test_ppl_sem=('test_ppl','sem'),
                      test_loss=('test_loss','mean'),test_loss_sem=('test_loss','sem'),
                      changed_mean=('changed','mean'),changed_total=('changed','sum'),
                      total_eigenvalues_removed=('total_removed','sum'))
    assert summary.n_seeds.eq(5).all()
    return pd.DataFrame(records),seeds,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE)
    parser.add_argument('--output',type=Path,default=HERE)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for name,frame in zip(('layer_fits','seed_curves','summary'),reconstruct(args.input,args.arms)):
        frame.to_csv(args.output/(name+'.csv'),index=False,float_format='%.12g')
        print(f'{name}: {len(frame):,} rows',flush=True)


if __name__=='__main__':main()

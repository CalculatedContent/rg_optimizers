"""Reconcile loaded Actions intervention artifacts with the separate K/Q replay by matrix and rank."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from weights import HERE
def compare(folder):
    files=sorted(folder.rglob('rank_[0-9][0-9].csv'))
    if not files: raise ValueError('No Actions intervention shards found')
    a=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    b=pd.read_csv(HERE/'refined_replay.csv.gz')
    cols=['validation_panel_nll','validation_panel_nll_base','test_panel_nll','test_panel_nll_base','retained_energy']
    joined=b.merge(a,on=['label','rank'],suffixes=['','_gh'],validate='one_to_one')
    if not len(joined):raise ValueError('No matching interventions')
    deltas=np.abs(joined[cols].to_numpy()-joined[[k+'_gh' for k in cols]].to_numpy())
    print(len(files),'shards',len(joined),'matched edits',joined.label.nunique(),'distinct labels')
    print('maximum absolute error',dict(zip(cols,deltas.max(axis=0))))
    if len(files)==15:
        assert joined.label.nunique()==240
    # Machine-level tests use NLL, as low-precision ties can perturb argmax accuracy.
    assert np.max(deltas[:,:4])<1.e-5 and np.max(deltas[:,-1])<1.e-10
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    compare(p.parse_args().folder)

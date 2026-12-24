"""Extract native K,Q fit rows from the earlier WW ladder checkpoint archives.

Run: python old.py orig.zip ai2.zip
orig.zip = ladder-summary, run 51387379404, artifact 17712412200.
ai2.zip  = ladder-summary, run 51458107814, artifact 17740762428.
These archives are the only inputs. Output files are saved next to this script.
"""
import gzip,json,sys,zipfile
from pathlib import Path
import pandas as pd
import numpy as np

dest=Path(__file__).resolve().parent
files=sys.argv[1:] or ['orig.zip','ai2.zip']
inputs=[]
for fn in files:
    with zipfile.ZipFile(fn) as z:
        assert json.loads(z.read('summary.json'))['complete']
        meta=pd.read_csv(z.open('checkpoints.csv'))
        assert meta.uid.is_unique and meta.checked_complete.all() and (meta.probes_ok==4).all()
        assert meta.weightwatcher_commit.eq('8fcfe6d1b358b790921ea4e2d8050686bf1963d6').all()
        assert meta.wikitext_test_ppl.gt(0).all()
        columns='uid block role estimator alpha num_pl_spikes M N D entropy matrix_rank fit_ok analysis_complete'.split()
        pieces=[]
        with z.open('all-metrics.csv.gz') as src:
            for t in pd.read_csv(src,compression='gzip',usecols=columns,chunksize=15000):
                pieces.append(t[t.role.isin(['K','Q'])].copy())
        t=pd.concat(pieces,ignore_index=True)
        assert t.analysis_complete.all() and t['fit_ok'].notna().all()
        assert not t.duplicated(['uid','block','role','estimator']).any()
        assert set(t.estimator)=={'mle','slope_mp'}
        assert t.uid.nunique()==len(meta)
        t=t.merge(meta[['uid','repo','seed','step','family','depth','wikitext_test_ppl']],on='uid',validate='many_to_one')
        assert t.groupby('uid').size().eq(4*meta.set_index('uid').depth).all()
        assert t.block.ge(0).all() and (t.block<t.depth).all()
        t.block=t.block.astype(int)
        t['model']=t.repo.str.split('/').str[-1]
        t['family']=t.family.map({'pythia':'Pythia','datadecide':'DataDecide'})
        t=t.rename(columns={'wikitext_test_ppl':'ppl','num_pl_spikes':'k'})
        t['valid']=t.fit_ok.astype(int)
        t.loc[t.valid.eq(0),['alpha','k','D']]=np.nan
        # WW 0.9.4 entropy = -sum((p+epsilon)*ln(p+epsilon))/ln(rank+epsilon).
        # Thus exp(entropy * ln(rank+epsilon)) is the archived Gram effective rank,
        # with WW's usual numerical regularization retained.
        t['er']=np.exp(t.entropy*np.log(t.matrix_rank+1e-10))
        assert t.er.ge(1).all() and t.er.le(t.matrix_rank+1e-3).all()
        assert t.groupby(['uid','block','role']).er.nunique().eq(1).all()
        assert t[t.valid==1][['alpha','D','k','N']].gt(0).all().all()
        assert t.family.notna().all()
        print(fn,len(t),t.groupby(['family','estimator']).valid.agg(['sum','size']),flush=True)
        inputs.append((t['family model seed step uid ppl role block estimator alpha k M N D er valid'.split()],meta))
a=pd.concat([p[0] for p in inputs],ignore_index=True)
b=pd.concat([p[1] for p in inputs],ignore_index=True)
assert b.uid.is_unique and not b.duplicated(['repo','seed','step']).any()
assert b.query("step>0").weights_sha256.is_unique
assert not a.duplicated(['uid','block','role','estimator']).any()
b['shared_bytes']=b.duplicated('weights_sha256',keep=False)
b['beyond_default_150m']=b.repo.str.contains('DataDecide-.*150M') & (b.step>38157)
b['beyond_default_150m']=b['beyond_default_150m'].astype(int)
b[['uid','repo','revision','sha','weights_sha256','seed','step','nominal_tokens','depth','width','wikitext_test_ppl','wikitext_test_tokens','shared_bytes','beyond_default_150m']].to_csv(dest/'old_inventory.csv.gz',index=False)
print("non-square",int((a.M!=a.N).sum()),flush=True)
a.sort_values(['family','model','seed','step','role','block','estimator']).to_csv(dest/'old.tmp.csv.gz',index=False)
print('checkpoints',len(b),'weights shared (all but one at step 0)',b.shared_bytes.sum(),'beyond 38,157 on 150M',b.beyond_default_150m.sum(),flush=True)
(dest/'old.tmp.csv.gz').replace(dest/'old.csv.gz')

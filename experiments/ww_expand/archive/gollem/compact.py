"""Export the fit-size-weight columns for every matrix, including alternative QKV views."""
import pandas as pd
import numpy as np
from pathlib import Path
m=pd.read_csv('gollem_checkpoints.csv')
x=pd.read_csv('gollem_metrics.csv.gz',float_precision='round_trip')
fields='index run step view block estimator source_matrix M N D alpha fit_ok effective_rank num_pl_spikes matrix_rank entropy xmin xmax num_traps ERG_gap analysis_complete'.split()
x[fields].to_csv('gollem_projection_fits.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':6})
q=pd.read_csv('gollem_kq.csv.gz',float_precision='round_trip')
assert len(q)==4*m.depth.sum()
assert q.ppl.isna().all()
assert not q.duplicated(['uid','role','estimator','block']).any()
assert x.analysis_complete.all()
assert (x.groupby(['index','source_matrix']).size()==2).all()
print('step trajectories',m.groupby('run').size().value_counts().sort_index())
print('unique spectra',m.stored_spectra_sha256.nunique())
print('checkpoint count',len(m),'stored matrices',m.stored_matrices.sum(),'all views',m.stored_plus_split.sum(),'rows',len(x))
print(x.groupby(['view','estimator']).fit_ok.agg(['sum','size']))
print(q.groupby('estimator').valid.agg(['sum','size']))
print('native complete',x[x['view']=='stored'].groupby('estimator').fit_ok.agg(['sum','size']))

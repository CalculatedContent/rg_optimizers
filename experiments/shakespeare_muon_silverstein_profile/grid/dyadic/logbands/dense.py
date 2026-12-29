"""Optional dense sensitivity on Muon examples + controls. Requires all 4,600 square bank files."""
from concurrent.futures import ProcessPoolExecutor
import time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import run,panel,study,summary
from search import OFFSETS
from bank import MODELS
IDS=np.arange(len(MODELS))

def init(data):
    panel.IDS=IDS
    panel.OFF=OFFSETS
    study.prepare(data,'bank')

def dense(workers):
    controls=run.simulation()
    data={label:x for label,x in run.inputs('square').items() if label in controls or label in ('K0','Q0','K1','Q1','K2','Q2','K3','Q3')}
    assert len(data)==136
    init(data)
    assert all((Path('bank')/f'{i}.npy').is_file() for i in IDS)
    start=time.time()
    with ProcessPoolExecutor(workers,initializer=init,initargs=(data,)) as pool:
        result=[]
        for i,res in enumerate(pool.map(study.score,IDS,chunksize=4)):
            result.append(res)
            if i%500==0: print(i,time.time()-start,flush=True)
    loss,step=map(np.stack,zip(*result))
    table,bins=study.report(1.,data,controls,loss,step)
    study.write('dense_muon.csv.gz',[r for r in table if r['label'] not in controls])
    study.write('dense_controls.csv.gz',[r for r in table if r['label'] in controls])
    study.write('dense_muon_bins.csv.gz',[r for r in bins if r['label'] not in controls])
    df=pd.read_csv(study.HERE/'dense_controls.csv.gz')
    def save(items,name):
        pd.DataFrame(items).to_csv(study.HERE/('dense_'+name+'.csv'),index=False,float_format='%.8g')
    summary.save=save
    summary.controls(df)
    ref=study.HERE.parent/'out'/'controls.csv'
    if ref.exists():
        orig=pd.read_csv(ref).query("rule=='AD'").set_index('label').sort_index()
        new=df[df.method=='AD'].set_index('label').sort_index()
        assert new.index.equals(orig.index)
        for key in ['alpha','onset','k','scale','full_AD','full_KS']:
            np.testing.assert_allclose(new[key],orig[key],rtol=1e-7,atol=1e-10)
        print('Dense reference verified',len(new))
if __name__=='__main__':dense(int(sys.argv[1]))

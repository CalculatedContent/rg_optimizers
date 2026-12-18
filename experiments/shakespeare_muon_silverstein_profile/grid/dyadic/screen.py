"""Replay all three core cohorts on the same reduced grid as the wider paper panel."""
import run,panel,report
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys,time
from pathlib import Path
from panel import IDS,OFF
if __name__=='__main__':
    run.OFFSETS=OFF
    workers=int(sys.argv[1])
    for key in sys.argv[2:] or ['square','large','rect']:
        part='screen_'+key
        folder='bank_rect' if key=='rect' else 'bank'
        while not all((Path(folder)/f'{i}.npy').exists() for i in IDS):time.sleep(1)
        data=run.inputs(part)
        run.setup(data,folder)
        start=time.time()
        with ProcessPoolExecutor(workers,initializer=run.setup,initargs=(data,folder)) as pool:
            res=list(pool.map(run.score,IDS,chunksize=3))
        vals,ix=map(np.array,zip(*res))
        np.savez(run.D/(part+'.npz'),loss=vals,idx=ix,names=run.order,folder=folder,model_ids=IDS,offsets=OFF)
        print(part,vals.shape,time.time()-start,flush=True)
        report.report(part)

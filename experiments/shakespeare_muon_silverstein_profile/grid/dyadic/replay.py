"""Run a self-contained job from grid/, after preparing the two manifests."""
import sys
from concurrent.futures import ProcessPoolExecutor
import panel,run,report
from panel import directory,ratios,IDS
from pathlib import Path
import numpy as np
def main(mode,nw):
    if mode=='panel':
        # Use the unmodified WW/NumPy implementation for every aspect ratio.
        for c in ratios():
            Path(directory(c)).mkdir(parents=True,exist_ok=True)
            with ProcessPoolExecutor(nw) as pool:
                list(pool.map(panel.generate,[(c,i) for i in IDS],chunksize=3))
        panel.evaluate(nw)
        for c in ratios():report.report(str(c))
    else:
        c=1/3 if mode=='rect' else 1.
        folder=directory(c)
        Path(folder).mkdir(exist_ok=True)
        with ProcessPoolExecutor(nw) as pool:
            for i,_ in enumerate(pool.map(panel.generate,[(c,i) for i in range(len(run.MODELS))],chunksize=4)):
                if i%500==0:print('forward',i,flush=True)
        for part in (['square','large'] if mode=='both' else [mode]):
            run.run(part,nw,folder,len(run.MODELS))
            report.report(part)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))

from pathlib import Path
import sys,time
from panel import ratios
from report import report,R,D
def run():
    for c in [str(t) for t in ratios()]:
        path=D/(c+'.npz')
        while not path.exists():time.sleep(3)
        time.sleep(.5)
        if not (R/(c+'.csv')).exists(): report(c)
if __name__=='__main__':run()

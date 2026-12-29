"""Repeat the 10/20/30% grid center on exactly the archived paired stress draws."""
from pathlib import Path
import sys,argparse
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE))
import experiment as exp
import pandas as pd

def fit(width, workers):
    source = BASE / f'grid_{width}.csv.gz'
    grid = pd.read_csv(source)
    joint = grid[grid.method == 'joint']
    assert len(joint) == 80 and joint.label.is_unique and joint.status.eq('ok').all()
    # Redirect the solver trace and outputs so the five archived starts stay intact.
    exp.HERE = HERE / str(width)
    exp.HERE.mkdir(exist_ok=True)
    exp.refine(joint.to_dict('records'), [width], 16, workers, ['joint'])
    data=pd.read_csv(exp.HERE/'refined.csv.gz')
    assert len(data)==len(joint) and set(data.label)==set(joint.label)
    assert data.method.eq('joint').all()
    print('finished',width, data.status.value_counts().to_dict(), flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    args=p.parse_args()
    for w in args.widths:
        fit(w,args.workers)

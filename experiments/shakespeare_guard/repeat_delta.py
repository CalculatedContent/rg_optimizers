from pathlib import Path
import csv,sys
from delta_guard import read_state,delta_fits,save
dest=Path('repetition')
seed,arm=sys.argv[1:3]
history=list(csv.DictReader((dest/f'points_{seed}_{arm}.csv').open()))
assert len(history)==11
def get(step,digest):return read_state((Path('matched_states')/f'{step}.pt').read_bytes(),digest)
base=get(0,history[0]['initial_sha'])
all_rows=[]
for record in history:
    step=int(record['step'])
    current=get(step,record['weight_sha'])
    previous=get(step-1,record['previous_sha'])
    for kind,ref in [('cumulative',base),('one_step',previous)]:
        rows=list(delta_fits(current,ref,dict(**record,comparison=kind)))
        assert len(rows)==26
        all_rows+=rows
        print('UPDATE',kind,step,sum(r['slope_ok'] for r in rows),flush=True)
    save(dest/f'fits_{seed}_{arm}.csv',all_rows)

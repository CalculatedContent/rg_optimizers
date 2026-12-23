"""Train the word model with an independently authored, conversational validation split."""
import sys
from pathlib import Path
import intent_data
from scope_tokens import LEX
from transfer_data import transfer
import guard_scaling as g
import intent_net
import csv,torch
def tags():
    return {w:x for w,x in LEX.items() if x in g.chars}
def init():
    assert g.sha(Path('transfer_val.json'))=='9e5e0481ca248cfcc3182b4978ce4d011ef9fcb7bfc09d37ab55abf910208a07'
    pool,validation=transfer()
    assert len(validation)==100
    g.va=validation
    intent_data.tune=lambda:pool
    intent_net.classes=tags
    sys.argv[2]='grounded'
    import intent_train
    root=Path('intent_results')
    for f in list(root.glob(f'*_grounded_{g.seed}.*')):
        dest=f.with_name(f.name.replace('_grounded_', '_transfer_'))
        if f.suffix=='.csv':
            records=list(csv.DictReader(f.open()))
            for r in records:r['arm']='transfer'
            with dest.open('w',newline='') as handle:
                w=csv.DictWriter(handle,fieldnames=records[0]);w.writeheader();w.writerows(records)
        else:
            ck=torch.load(f,weights_only=True,map_location='cpu')
            ck['arm']='transfer'
            torch.save(ck,dest)
        f.unlink()
if __name__=='__main__':init()

"""Evaluate a compressed lexical representation with the unexpanded character vocabulary."""
import sys
import intent_data as data
from concept_tokens import encode
import guard_scaling as g
from guard_curriculum import examples

original=data.tune
pack=g.pack_guard
def tokenized(rows):
    return pack([dict(r,text=encode(r['text'])) for r in rows])
def compressed_pool():
    forbidden={encode(r['text']) for rows in data.tests().values() for r in rows}
    forbidden.update(encode(r['text']) for r in g.va+g.te)
    held={data.normalized(r['text']) for rows in data.tests().values() for r in rows}
    held.update(data.normalized(r['text']) for r in g.va+g.te)
    selected=[]
    incoming=original()
    for pair in incoming+examples():
        keys={encode(t) for t in pair}
        raw={data.normalized(t) for t in pair}
        if len(keys)!=2 or keys&forbidden or raw&held:continue
        held.update(raw)
        selected.append(pair)
        forbidden.update(keys)
        if len(selected)==len(incoming):break
    assert len(selected)==len(incoming)
    return selected
if __name__=='__main__':
    data.tune=compressed_pool
    g.pack_guard=tokenized
    sys.argv[2]='char'
    import intent_train
    # Retain exactly the shared training loop, but identify exported artifacts
    # by representation, not by the parent architecture.
    from pathlib import Path
    import csv,torch
    root=Path('intent_results')
    for f in root.glob(f'*_char_{g.seed}.*'):
        dest=f.with_name(f.name.replace('_char_', '_concept_'))
        if f.suffix=='.csv':
            records=list(csv.DictReader(f.open()))
            for r in records:r['arm']='concept'
            with dest.open('w',newline='') as handle:
                w=csv.DictWriter(handle,fieldnames=records[0]);w.writeheader();w.writerows(records)
        else:
            ck=torch.load(f,weights_only=True,map_location='cpu')
            ck['arm']='concept'
            torch.save(ck,dest)
        f.unlink()

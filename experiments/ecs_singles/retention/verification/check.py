"""Read a GitHub run artifact and validate locked design, ranks and outcomes."""
import csv
import sys
import json
import hashlib
from pathlib import Path
import numpy as np


def read_model(archive):
    """Return compact row factors in FC1, FC2 order, biases and classifier."""
    with np.load(archive, allow_pickle=False) as pack:
        roots = sorted(k[:-5] for k in pack if k.endswith('_rows'))
        assert len(roots) == 2
        params = [pack[t] for t in ('p1','p3','p4','p5')]
        layers = []
        for root in roots:
            rows,coef,order = [pack[root+'_'+n] for n in ('rows','coef','order')]
            assert sorted(order.tolist()) == list(range(256))
            layers.append((rows,coef,order))
    return layers,params


def predict(archive, pixels):
    """Apply the two packed layers to an N by 784 float input already in [0,1]."""
    layers, (b1, b2, W3, b3) = read_model(archive)
    h = np.asarray(pixels,dtype=np.float32)
    for (rows,coef,order),b in zip(layers,(b1,b2)):
        core = h @ rows.T
        h = np.maximum(np.concatenate([core,core@coef.T],axis=1)[:,order]+b,0)
    return (h @ W3.T + b3).argmax(1)


def check(root):
    lock = json.loads((root/'decision.json').read_text())
    for name, key in [('weights','dense'), ('packed','packed')]:
        assert hashlib.sha256((root/(name+'.npz')).read_bytes()).hexdigest()==lock[key+'_sha256']
    with (root/'pairs.csv').open() as f:
        pairs=list(csv.DictReader(f))
    for label in ['original','moment','updated','smallest']:
        pool = [r for r in pairs if label=='smallest' or r['method']==label]
        ok = [r for r in pool if int(r['errors'])<=lock['dense']['errors']]
        best = (min(ok,key=lambda r:(int(r['bytes']),float(r['ce']))) if ok else
                min(pool,key=lambda r:(int(r['errors']),float(r['ce']))))
        assert all(best[t]==lock['choices'][label][t] for t in ('fc1','fc2'))
    with (root/'heldout.csv').open() as f:
        table = list(csv.DictReader(f))
    assert len(table)==len(lock['choices'])*6
    pred = np.load(root/'predictions.npz',allow_pickle=False)
    y = pred['y']
    assert len(y)==10000
    for row in table:
        label, bits, use = row['choice'], row['bits'], row['use']
        cfg = lock['choices'][label]
        baseline = pred['dense_'+bits]
        p = pred[label+'_'+use+'_'+bits]
        assert int((p!=baseline).sum())==int(row['changed'])
        assert int((p!=y).sum())==int(row['errors'])
        assert int((baseline!=y).sum())==int(row['dense_errors'])
        assert int(row['dense_errors'])-int(row['fixes'])+int(row['regressions'])==int(row['errors'])
        if bits=='32' and use=='both':
            layers, other = read_model(root/(label+'.npz'))
            size = sum(a.nbytes for a in other)
            for i,(core,coef,index) in enumerate(layers):
                assert np.linalg.matrix_rank(core.astype(float))==cfg['rank'+str(i+1)]
                size += core.nbytes+coef.nbytes+index.nbytes
            assert size == int(row['bytes']) < 4*269322
            print(label, cfg['rank1'],cfg['rank2'], 'errors',row['errors'],
                  'changes',row['changed'], 'bytes',size)
    print(root,'verified')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        check(Path(path))

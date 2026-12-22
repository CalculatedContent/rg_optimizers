"""Open the test split only for the preselected checkpoints."""
import json
import sys
from pathlib import Path

import numpy as np
from design import digest, write_rows
from train import data, forward


def apply(x, m, p, pack, use):
    count = 0
    for j in range(2):
        name = 'fc' + str(j+1)
        if use in (name, 'both'):
            rows,coef,order = (pack[m[name]+'_'+s] for s in ('rows','coef','order'))
            base = x @ rows.T
            h = np.concatenate((base,base @ coef.T),axis=1)[:,order]
            count += rows.size + coef.size
        else:
            h = x @ p[2*j].T
            count += p[2*j].size
        x = np.maximum(h + pack['p'+str(2*j+1)], 0)
    return x @ pack['p4'].T + pack['p5'], count + 3082


def examine(root):
    lock = json.loads((root/'decision.json').read_text())
    assert digest(root/'packed.npz') == lock['packed_sha256']
    assert digest(root/'weights.npz') == lock['dense_sha256']
    with np.load(root/'weights.npz') as w:
        original = [w[f'arr_{i}'] for i in range(6)]
    with np.load(root/'packed.npz') as w:
        package = {k:w[k] for k in w}
    x,y = data(lock['dataset'],test=True)
    assert len(y)==10000
    results = []
    predictions = dict(y=y)
    for dtype in (np.float64, np.float32):
        bits = np.dtype(dtype).itemsize * 8
        p = [a.astype(dtype) for a in original]
        packed = {k:v if v.dtype==np.uint8 else v.astype(dtype) for k,v in package.items()}
        X = x.astype(dtype)
        before = forward(p,X)[2].argmax(1)
        predictions[f'dense_{bits}'] = before
        total = sum(a.nbytes for a in p)
        dense_err = int(np.sum(before!=y))
        print('dense', bits, dense_err)
        for label,m in lock['choices'].items():
            for use in ('fc1','fc2','both'):
                logits,n = apply(X,m,p,packed,use)
                pred = logits.argmax(1)
                assert np.isfinite(logits).all()
                predictions[label+'_'+use+'_'+str(bits)] = pred
                err = int(np.sum(pred!=y))
                changes = int(np.sum(pred!=before))
                size = n*(bits//8)+(512 if use=='both' else 256)
                if use=='both':
                    assert n == m['params'] and size<total
                    keys = [k for k in packed if k.startswith(('p',m['fc1']+'_',m['fc2']+'_'))]
                    assert len(keys)==10 and sum(packed[k].nbytes for k in keys)==size
                    if bits==32:
                        np.savez(root/(label+'.npz'), **{k:packed[k] for k in keys})
                    print(label, bits, m['rank1'],m['rank2'],err,'changes',changes,'saved',round(100*(1-size/total),2))
                results.append(dict(dataset=lock['dataset'], choice=label, method=m['method'], use=use,
                     bits=bits, rank1=m['rank1'] if use!='fc2' else 256,
                     rank2=m['rank2'] if use!='fc1' else 256,
                     params=n, bytes=size, savings_pct=100*(1-size/total), dense_errors=dense_err,
                     errors=err, accuracy_pct=(10000-err)/100, changed=changes,
                     regressions=int(np.sum((before==y)&(pred!=y))),
                     fixes=int(np.sum((before!=y)&(pred==y))),
                     passed=int(err<=dense_err), matched=int(changes==0)))
    write_rows(root/'heldout.csv',results)
    np.savez_compressed(root/'predictions.npz',**predictions)


if __name__ == '__main__':
    examine(Path(sys.argv[1]))

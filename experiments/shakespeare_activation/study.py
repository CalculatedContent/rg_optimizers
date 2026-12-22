"""Freeze independent Shakespeare compression operators and test locked plans."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

from engine import Runner,restore
from matrix import Book,KEYS,MLP,ATT
from prepare import corpus,model,digest
from wwpkg.WW_sharp_mp import fit_sharp_mp

IN = Path('prepared')
OUT = Path('output')
GRID = (32,48,64,80,96,104,112,120,124,126,127)


def dump(name,rows):
    with (OUT/name).open('w',newline='') as file:
        w = csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def meets(m,ref):
    return m['correct'] >= ref['correct'] and m['nll'] <= ref['nll']


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def inputs():
    meta = json.loads((IN/'metadata.json').read_text())
    assert digest(IN/'state.npz') == meta['state_sha']
    assert digest(IN/'moments.npz') == meta['moment_sha']
    return meta,load(IN/'state.npz')


def earliest(plan):
    return min([int(key.split('.')[0]) for key in plan],default=4)


def freeze():
    OUT.mkdir(exist_ok=True)
    meta,state = inputs()
    book = Book(state,load(IN/'moments.npz'))
    runner = Runner(model(state),corpus()['validation'])
    base = runner.base
    assert abs(meta['source_validation_nll']-base['nll'])<1e-5
    nbytes = 4*meta['params']
    print('Dense validation',base)
    cache = {}
    def score(plan,method='moment'):
        signature = (method,tuple(sorted(plan.items())))
        if signature not in cache:
            data = book.export(state,plan,method)
            size = sum(arr.nbytes for arr in data.values())
            assert size == nbytes - sum(book.saving(k,v) for k,v in plan.items())
            net = restore(data)
            s = runner.run(net,earliest(plan) if plan else 0)[0]
            cache[signature] = dict(**s,bytes=size,saved_pct=100*(1-size/nbytes),
                                    passes=int(meets(s,base) and size<nbytes))
        return cache[signature]

    check = score({})
    assert check['correct']==base['correct'] and abs(check['nll']-base['nll'])<1e-7
    per_layer,tail,fits,individual = [],{},{},{}
    for key in KEYS:
        fit = fit_sharp_mp(book.s[key]**2,book.W[key].shape,backend='cpu')
        k = fit['posterior_k']
        assert fit['converged'] and 0<k<128
        # Only the count is transferred to the activation basis.
        tail[key] = k
        fits[key] = {n:fit[n] for n in ('alpha','alpha_at_bound','converged','posterior_k',
                                           'tail_onset','tail_ks','count_above_onset')}
        mass = book.mass[key]
        for rank in sorted(set(GRID)|{k}):
            if book.saving(key,rank)<=0:
                continue
            stats = score({key:rank})
            per_layer.append(dict(key=key,rank=rank,tail=k,
                    residual_energy=float(mass[rank:].sum()/mass.sum()),**stats))
            if stats['passes'] and key not in individual:
                individual[key]=rank
        print(key,'tail',k,'independent selection',individual.get(key,128),flush=True)
    save('fits.json',fits)
    dump('validation_layers.csv',per_layer)

    # No layer gets refitted. Select rank combinations only on validation.
    def subset(plan,keys):
        return {k:v for k,v in plan.items() if k in keys}
    plans = {'independent':individual,'independent_mlp':subset(individual,MLP),
             'independent_attn':subset(individual,ATT),'all_tail':tail,
             'mlp_tail':subset(tail,MLP)}
    joint = []
    def nominate(name,plan):
        s=score(plan)
        joint.append(dict(name=name,matrices=len(plan),plan=json.dumps(plan,sort_keys=True),**s))
    for name,plan in plans.items():
        nominate(name,plan)
    for group,keys in [('mlp',MLP),('attn',ATT),('all',KEYS)]:
        for rank in GRID:
            if any(book.saving(k,rank)<=0 for k in keys):
                continue
            p = dict.fromkeys(keys,rank)
            nominate(group+'_'+str(rank),p)
            if rank==96:
                plans[group+'_96']=p
    # Add independent choices in order of bytes saved. Reject any addition
    # that would fail either baseline criterion on the entire validation split.
    greedy = {}
    for key,k in sorted(individual.items(),key=lambda a:-book.saving(*a)):
        p = dict(greedy,**{key:k})
        if score(p)['passes']:
            greedy = p
    nominate('greedy',greedy)
    plans['greedy'] = greedy
    dump('validation_joint.csv',joint)
    viable = [r for r in joint if r['passes']]
    best = min(viable,key=lambda r:(r['bytes'],r['nll'],-r['correct'])) if viable else None
    plans['primary'] = json.loads(best['plan']) if best else {}
    print('Primary validation selection',best,flush=True)
    # Lock every single-layer intervention as well as the combined models.
    for key in KEYS:
        plans['only_'+key] = {key:individual.get(key,96)}
        if key in individual and individual[key]!=96:
            plans['fixed96_'+key] = {key:96}
    deployments = {}
    for name,plan in plans.items():
        for method in (('moment','svd') if name in ('primary','independent','all_96','mlp_96')
                       and plan else ('moment',)):
            tag = name if method=='moment' else name+'_svd'
            row = dict(plan=plan,method=method,validation=score(plan,method))
            if name in ('primary','independent','all_96','mlp_96','greedy') and method=='moment':
                path = OUT/(tag+'.npz')
                np.savez(path,**book.export(state,plan,method))
                row['digest']=digest(path)
            deployments[tag] = row
    lock = dict(metadata=meta,base=base,deployments=deployments,
                primary_source=best['name'] if best else 'dense',independent=individual)
    save('frozen.json',lock)
    print('Frozen',len(deployments),'plans',digest(OUT/'frozen.json'),flush=True)


def test():
    lock = json.loads((OUT/'frozen.json').read_text())
    meta,state = inputs()
    assert meta == lock['metadata']
    book = Book(state,load(IN/'moments.npz'))
    runner = Runner(model(state),corpus()['test'])
    base,nbytes = runner.base,4*meta['params']
    assert base['targets']==55769
    if meta['optimizer']=='adamw':
        assert abs(base['nll']-1.62038297125)<1e-5
    rows = []
    signals = {'target':runner.y}
    def register(tag,method,plan,size,s,p,l):
        row = dict(name=tag,method=method,matrices=len(plan),bytes=size,
                   saved_pct=100*(1-size/nbytes),**s,
                   passes=int(size<nbytes and meets(s,base)))
        rows.append(row)
        signals['pred_'+tag],signals['loss_'+tag] = p,l
        print(tag,s['correct'],s['ppl'],row['saved_pct'],flush=True)

    register('dense','dense',{},nbytes,base,runner.dense_pred,runner.base_losses)
    seen={}
    for tag,entry in lock['deployments'].items():
        plan,method = entry['plan'],entry['method']
        signature=(method,tuple(sorted(plan.items())))
        if 'digest' in entry:
            path = OUT/(tag+'.npz')
            assert digest(path)==entry['digest']
            data=load(path)
        else:
            data=book.export(state,plan,method)
        size = sum(a.nbytes for a in data.values())
        assert entry['validation']['bytes']==size
        if signature not in seen:
            # Always run exported deployments end to end. Only the isolated
            # diagnostics can skip an unchanged dense prefix.
            start=earliest(plan) if tag.startswith(('only_','fixed96_')) else 0
            seen[signature]=runner.run(restore(data),start)
        register(tag,method,plan,size,*seen[signature])
    dump('test.csv',rows)
    np.savez_compressed(OUT/'arrays.npz',**signals)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    {'freeze':freeze,'test':test}[sys.argv[1]]()

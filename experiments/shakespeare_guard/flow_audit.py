"""Independent check on final-to-base differences and sensitivity to clipping."""
from pathlib import Path
import sys, logging, os, json
import numpy as np
import torch
import pandas as pd
import weightwatcher as ww
from train import sha
from spectra import matrices, _cached_kde, WW_COMMIT

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
seed = int(sys.argv[1])
assert ww.__version__ == "0.9.4"
dest = Path('results') / str(seed)
dest.mkdir(parents=True,exist_ok=True)
root = Path('out/guard')
metrics = pd.read_csv(root/'metrics.csv').set_index('step')
assert (metrics.seed==seed).all() and (metrics.arm=='guard').all()
assert json.loads((root/'config.json').read_text())['commit']==os.environ['TRAIN_SHA']

def load(step):
    p = root/f'{step}.pt' if step else Path(f'inputs/{seed}.pt')
    assert sha(p) == metrics.loc[step,'sha256']
    if not step:
        assert (metrics.base_sha256 == sha(p)).all()
    state = torch.load(p,map_location='cpu',weights_only=True)
    return {f'L{b}_{r}.weight':v for (b,r),v in matrices(state).items() if b>=0}

end = load(1024)
assert len(end)==24
for start in (0,16):
    base = load(start)
    assert list(end)==list(base)
    diff = {k:v-base[k] for k,v in end.items()}
    for via in (['explicit','api'] if not start else ['explicit']):
        for method in (['clip','slope','mle'] if not start else ['slope']):
            np.random.seed(100000+seed)
            params = dict(min_evals=10,plot=False,peft=False)
            if method=='clip':
                params.update(pl_package='ww',fix_fingers='clip_xmax',randomize=True,detX=True)
            else:
                params.update(pl_package=('sharp_mp' if method=='slope' else 'ww'),svd_method='accurate')
            pair = via=='api'
            watcher = ww.WeightWatcher(model={k:v.copy() for k,v in (end if pair else diff).items()},
                base_model={k:v.copy() for k,v in base.items()} if pair else None,log_level=logging.ERROR)
            with _cached_kde(True):
                table = watcher.analyze(**params)
            stem=f'{start}_{via}_{method}'
            table.to_csv(dest/f'{stem}.csv',index=False)
            print(stem,table[['layer_id','name','alpha','status']].head().to_string(),flush=True)
            assert len(table)==24 and set(table.name)=={k[:-7] for k in end}
            assert table.status.eq('success').all() and np.isfinite(table.alpha).all() and table.alpha.gt(1).all()
            print(stem,'n < 2',int((table.alpha<2).sum()),'block means',table.groupby(table.name.str[:2]).alpha.mean().to_dict(),flush=True)
for method in ('clip','slope','mle'):
    x,y = (pd.read_csv(dest/f'0_{way}_{method}.csv').set_index('name').sort_index() for way in ('api','explicit'))
    print('max abs alpha difference',method,float((x.alpha-y.alpha).abs().max()))
    np.testing.assert_allclose(x.alpha,y.alpha,rtol=1e-5,atol=1e-6)
(dest/'run.json').write_text(json.dumps(dict(seed=seed,weightwatcher=WW_COMMIT,training=os.environ['TRAIN_ID'],audit=os.environ['GITHUB_RUN_ID'],base=metrics.loc[0,'sha256'],end=metrics.loc[1024,'sha256']),indent=2))

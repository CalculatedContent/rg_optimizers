"""Confirm both experts against public WeightWatcher.analyze with a direct SVD."""
import tempfile
import torch
import weightwatcher
from safetensors.torch import save_file
from spectra import *

def main():
    torch.set_num_threads(2)
    saved={r['name']:r for r in (json.loads(v) for v in Path('controls/pilot.jsonl').read_text().splitlines())}
    checks=[]
    for m in planned():
        if m['block']!=1 or m['expert']!=96: continue
        row=saved[m['name']]
        raw=ck.fetch(m)
        assert hashlib.sha256(raw).hexdigest()==row['sha256']
        w=torch.frombuffer(raw,dtype=torch.bfloat16).reshape([1]+m['shape'])
        with tempfile.TemporaryDirectory() as folder:
            save_file({m['key']:w},str(Path(folder)/'model.safetensors'))
            watcher=weightwatcher.WeightWatcher(model=folder)
            desc=watcher.describe(include_moe_experts=True)
            assert len(desc)==1
            df=watcher.analyze(layers=[int(desc.layer_id.iloc[0])],include_moe_experts=True,
                               pl_package='sharp_mp',ERG=True,plot=False)
            assert len(df)==1
            native=df.iloc[0]
            df.to_csv('controls/'+m['role']+'_native.csv',index=False)
            assert native['status']==row['slope_status']=='success'
            a,b=float(native['alpha']),row['slope_alpha']
            item=dict(name=m['name'],direct=a,gram=b,delta=b-a,
                      direct_k=int(native['num_pl_spikes']),gram_k=row['slope_k'],
                      boundary=bool(native['sharp_mp_alpha_at_bound']))
            print('Direct SVD check',item,flush=True)
            checks.append(item)
            assert math.isclose(a,b,rel_tol=0.001) and abs(item['direct_k']-item['gram_k'])<=1
    assert len(checks)==2
    Path('controls/native_check.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__': main()

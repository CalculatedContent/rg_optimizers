"""Verify recorded validation losses using original 64-position evaluation windows.
Requires the shakespeare/model.py and shakespeare/validation_ids.npy from the first replication.
Set MODEL_PATH to redirect to the extracted shakespeare directory.
"""
import sys,os,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,os.getenv('MODEL_PATH',str(root.parent.parent/'shakespeare')))
from model import *
def check(path):
    src=json.loads((path.parent/'checks.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==src['sha256_npz']
    model=load_model(path)
    assert np.array_equal(model['lm_head'],model['wte'])
    losses=[];n_right=0
    for tok,y in batch_triples(validation_data(None),32):
        x=model['wte'][tok]+model['wpe'][:tok.shape[1]]
        for i in range(4):x=run_block(x,model,i)
        z=(layer_norm(x,model['ln_f'])@model['wte'].T).reshape(-1,65).astype(float)
        losses.append(logsumexp(z,axis=1)-z[np.arange(len(z)),y.ravel()])
        n_right+=int(np.sum(z.argmax(axis=1)==y.ravel()))
    ll=np.concatenate(losses)
    assert len(ll)==55769
    ref=src['final']['validation']
    error=ll.mean()-ref['loss_nats_per_character']
    assert abs(error)<1e-6
    return dict(cohort=path.parent.parent.name,seed=src['seed'],step=src['step'],recorded=src['final']['loss'],reconstructed=ll.mean(),error=error,targets=len(ll),correct=n_right,recorded_correct=round(ref['next_character_accuracy']*len(ll)))
if __name__=='__main__':
    df=pd.DataFrame([check(f) for f in sorted(root.glob('*/seed_*/final.npz'))])
    print(df.to_string(index=False))
    df.to_csv(root/'validation_check.csv',index=False)

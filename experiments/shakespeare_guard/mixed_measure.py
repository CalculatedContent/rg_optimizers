import csv,sys,torch,hashlib,json
from pathlib import Path
from spectra import measure
seed=int(sys.argv[1]);out=Path('mixed_results')
torch.set_num_threads(1)
base=torch.load(f'inputs/{seed}.pt',weights_only=True)
spectra=[]
for rec in csv.DictReader((out/'history.csv').open()):
    arm=rec['arm'];step=int(rec['step'])
    ck=Path('mixed_states')/arm/f'{step}.pt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==rec['sha']
    if step==0 and arm!='low':continue
    state=torch.load(ck,weights_only=True)
    pos='transformer.wpe.weight';state[pos]=state[pos][:64]
    spectra.extend(r for r in measure(state,base,seed,arm,step) if r['block']>=0)
    with (out/'spectra.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(spectra[0]));w.writeheader();w.writerows(spectra)
    print('WW',arm,step,len(spectra),flush=True)

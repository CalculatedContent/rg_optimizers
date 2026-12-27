"""Direct WeightWatcher pool=False on both original ConvNeXt V2 checkpoints."""
import json
from pathlib import Path
import torch
import weightwatcher as ww
from safetensors.torch import load_file
from transformers import ConvNextV2Config, ConvNextV2ForImageClassification
from analyze import get, OUT, NAMES

torch.set_num_threads(1)
plan=json.loads(Path("results/52147963520-1/pins.json").read_text())
def run(m):
    cfg=ConvNextV2Config.from_json_file(str(get(plan[m],"config.json")))
    net=ConvNextV2ForImageClassification(cfg)
    net.load_state_dict(load_file(str(get(plan[m],"model.safetensors"))),strict=True)
    net.eval().double()
    df=ww.WeightWatcher(model=net).analyze(
        pool=False,pl_package=['ww','sharp_mp'],all_prefixes=True,
        min_evals=12,max_evals=100000,max_N=100000,svd_method='accurate',
        plot=False,savefig=False,fix_fingers=False,randomize=False,traps=False)
    df.to_csv(OUT/(m+'.csv'),index=False)
    print(m,len(df),df.columns.tolist())
    print(df[[k for k in df.columns if k in ('layer_id','longname','slice_id','M','N') or k.endswith(('alpha','status','error'))]].to_string(index=False))
for name in NAMES:
    run(name)

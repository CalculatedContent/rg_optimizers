"""Fail-closed SGD parity check: tensor LR, accumulation, clipping, momentum and replay."""
import argparse
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"stock_gpt2_sgdm_december_20261204"))
from optim import TensorLrSGD

def check(device, mark):
    for momentum in (0.,.9,.95,.98,.99):
        a=torch.nn.Parameter(torch.arange(24,dtype=torch.float32).reshape(4,6)/24)
        b=torch.nn.Parameter(a.detach().clone().to(device))
        ref=torch.optim.SGD([a],lr=.01,momentum=momentum,foreach=False)
        opt=TensorLrSGD([b],lr=.01,momentum=momentum)
        for step in range(12):
            for o in (ref,opt): o.zero_grad(set_to_none=True)
            for micro in range(3):
                g=torch.sin(torch.arange(24,dtype=torch.float32)+step+micro).reshape(4,6)/3
                (a*g).sum().backward()
                (b*g.to(device)).sum().backward()
                mark()
            torch.nn.utils.clip_grad_norm_([a],.7)
            torch.nn.utils.clip_grad_norm_([b],.7)
            lr=.01*(1+step/12)
            ref.param_groups[0]["lr"]=lr
            opt.param_groups[0]["lr"]=torch.tensor(lr,device=device)
            ref.step();opt.step();mark()
            torch.testing.assert_close(a,b.detach().cpu(),rtol=2e-5,atol=2e-6)
            if momentum:
                torch.testing.assert_close(ref.state[a]["momentum_buffer"],
                    opt.state[b]["momentum_buffer"].cpu(),rtol=2e-5,atol=2e-6)
            if step==5:
                import copy
                state=copy.deepcopy(opt.state_dict())
                opt=TensorLrSGD([b],lr=lr,momentum=momentum)
                opt.load_state_dict(state)
        print("PASS",device,"momentum",momentum,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tpu",action="store_true");a=p.parse_args()
    check(torch.device("cpu"),lambda:None)
    if a.tpu:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        xr.use_spmd()
        assert xr.global_runtime_device_count()==8
        check(xm.xla_device(),xm.mark_step)

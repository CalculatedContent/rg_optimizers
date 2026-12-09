"""Fixed held-out CPU activation and routing probes; independent of training RNG/XLA."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPTNeoXConfig

from model import DepthMix
from residual_model import build_decoder
from routing_diagnostics import RouteCollector

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "wikitext103_pythia70m"))
from diagnostics import KEYS, sampled_quantiles, stats, write


def summary(x):
    x = x.detach().float()
    out = dict(zip(KEYS, stats(x).tolist()))
    quantiles = sampled_quantiles(x, 16384)
    quantiles = quantiles[torch.isfinite(quantiles)]
    out["sample_quantiles"] = {}
    if quantiles.numel():
        probs = torch.tensor([.01, .5, .95, .99, .999])
        out["sample_quantiles"] = dict(zip(("p01", "p50", "p95", "p99", "p999"),
                                           torch.quantile(quantiles, probs).tolist()))
    out["fraction_abs_gt_10_rms"] = float((x.abs() > 10 * out["rms"]).float().mean())
    return out


@torch.inference_mode()
def analyze(root, threads):
    torch.set_num_threads(threads)
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = GPTNeoXConfig.from_dict(protocol["model"])
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    ctx = protocol["recipe"]["context"]
    data = np.memmap(root.parent.parent / "data" / "validation.bin", dtype="<u2", mode="r")
    # Use the same four sequences for every arm and checkpoint.
    ids = torch.from_numpy(np.array(data[:4 * ctx], dtype=np.int64)).reshape(4, ctx)
    model = build_decoder(cfg).eval()
    activations = {}
    handles = []

    def hook(name):
        def record(module, inputs, output):
            x = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(x, torch.Tensor):
                activations[name] = summary(x)
        return record

    for name, module in model.named_modules():
        if (isinstance(module, DepthMix) or name == "final_norm"
                or name.endswith((".attention", ".mlp", ".attn_norm", ".mlp_norm"))):
            handles.append(module.register_forward_hook(hook(name)))

    try:
        for path in sorted(root.glob("step-*.pt")):
            target = root / "activation_records" / (path.stem + ".json")
            routing_target = root / "routing_records" / (path.stem + ".csv")
            if target.is_file() and routing_target.is_file():
                continue
            t = time.monotonic()
            ck = torch.load(path, map_location="cpu", weights_only=True)
            step = ck["metrics"]["step"]
            if path.stem != f"step-{step:08d}":
                raise ValueError(f"Checkpoint step {step} disagrees with {path.name}")
            model.load_state_dict(ck["model"])
            del ck
            activations.clear()
            routes = RouteCollector()
            model.hidden_states(ids, route_collector=routes)
            # Preserve the ordered depth means in the original activation JSON schema.
            for destination, means in routes.depth_means.items():
                if destination == "final":
                    name = "final_mix"
                else:
                    block, kind = destination.split(".")
                    name = f"layers.{int(block.removeprefix('block_'))}.{kind}_mix"
                activations[name]["depth_attention_mean"] = means
            routes.write(root, step)
            write(target, dict(step=step, split="validation", token_offset=0, sequences=4,
                               context=ctx, activations=activations,
                               attention_probe="Routing coefficients in routing_records; "
                                               "token attention entropy not recorded",
                               elapsed_seconds=time.monotonic() - t))
            print("ACTIVATIONS", step, flush=True)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    analyze(args.run_dir, args.threads)

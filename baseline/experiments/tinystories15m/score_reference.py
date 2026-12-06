"""Score the published weights on exactly the same fixed panels as the finalists."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch

from prepare import download
from stories_model import REFERENCE_SHA256, Stories15M
from train import Runtime, evaluate, load_data, write_json


REFERENCE_URL = ("https://huggingface.co/karpathy/tinyllamas/resolve/"
                 "32cc2486abd3c2100a6fcf0ef68a7ee3842407b7/stories15M.pt")


def score(args):
    started = time.monotonic()
    manifest, arrays = load_data(args.data_dir)
    protocol = dict(panel_version=1, checkpoint_sha256=REFERENCE_SHA256, data=manifest,
                    batch_size=args.batch_size, microbatch=args.microbatch, eval_batches=args.eval_batches)
    output = args.output_dir / "reference.json"
    if output.is_file() and json.loads(output.read_text()).get("protocol") == protocol:
        print(f"Using existing matched-panel reference at {output}", flush=True)
        return
    path = args.data_dir / "stories15M.pt"
    with (args.data_dir / ".reference-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        download(path, REFERENCE_URL, REFERENCE_SHA256)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Stories15M()
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()})
    runtime = Runtime("tpu", args.output_dir / "xla-reference-cache")
    model.to(runtime.device).eval()
    model.output.weight = model.tok_embeddings.weight
    for tensor in (*model.parameters(), *model.buffers()):
        runtime.replicate(tensor)
    result = {"protocol": protocol, "published_step": checkpoint["iter_num"],
              "published_best_val_loss": float(checkpoint["best_val_loss"])}
    for split, values in arrays.items():
        nll, ppl, tokens = evaluate(model, values, runtime, args)
        result.update({f"{split}_nll": nll, f"{split}_ppl": ppl, f"{split}_eval_tokens": tokens})
    result["reference_seconds"] = time.monotonic() - started
    write_json(output, result)
    print(f"Released checkpoint: matched-panel validation PPL {result['val_ppl']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--eval-batches", type=int, required=True)
    args = parser.parse_args()
    if (min(args.batch_size, args.microbatch, args.eval_batches) < 1 or
            args.batch_size % args.microbatch or args.microbatch % 8):
        parser.error("Use a microbatch divisible by eight that divides the global batch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    score(args)

"""Test direct attention-output → later attention-input edges in Modern-29M Full AttnRes.

Run beside the original model.py:
    python flow_probe.py RUN_DIR --output OUTPUT_DIR

The default removes one writer's weighted contribution from one reader at a time.
The other contributions at that mixer keep their baseline values. All downstream
mixers and sublayers respond naturally to the changed reader. No training occurs.
"""
import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from model import Decoder, rms


DEFAULT_STEPS = (4776, 21612)
SEQUENCES = 4


def routing(mixer, sources):
    """Original DepthMix logits and softmax; first dimension indexes sources."""
    keys = rms(torch.stack(sources)).float() * mixer.key_scale.float()
    return (keys * mixer.query.float()).sum(-1).softmax(dim=0)


def projected_qk(attention, x):
    """Use the model's Q/K matrices, head grouping, normalization and RoPE."""
    batch, length, _ = x.shape
    q = attention.q(x).reshape(batch, length, attention.h, attention.hd).transpose(1, 2)
    k = attention.k(x).reshape(batch, length, attention.g, attention.hd).transpose(1, 2)
    q = attention.rope(rms(q))
    k = attention.rope(rms(k)).repeat_interleave(attention.h // attention.g, dim=1)
    return q, k


def attention_probabilities(qk, start, stop):
    """Causal post-softmax attention on a slice of query rows."""
    q, k = qk
    scores = (q[:, :, start:stop] @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    positions = torch.arange(k.shape[-2], device=k.device)
    future = positions[None, :] > positions[start:stop, None]
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1)


def attention_tv(reference, changed):
    """Total variation per query row, averaged over batch and rows, for each head."""
    length = reference[0].shape[-2]
    total = torch.zeros(reference[0].shape[1], dtype=torch.float64)
    for start in range(0, length, 128):
        stop = min(start + 128, length)
        p = attention_probabilities(reference, start, stop)
        q = attention_probabilities(changed, start, stop)
        total += (p - q).abs().sum(dim=-1).sum(dim=(0, 2), dtype=torch.float64)
    return (total / (2 * reference[0].shape[0] * length)).tolist()


def sequence_nll(model, sources, targets):
    """Teacher-forced token-mean NLL using the original tied output embedding."""
    hidden = model.final_norm(model.final_mix(sources))
    terms = []
    for start in range(0, hidden.shape[1], 128):
        stop = min(start + 128, hidden.shape[1])
        scores = F.linear(hidden[:, start:stop], model.embed.weight)
        terms.append(F.cross_entropy(scores.flatten(0, 1), targets[:, start:stop].reshape(-1),
                                     reduction="none").double().sum().item())
    return math.fsum(terms) / targets.numel()


@torch.inference_mode()
def measure_sequence(model, ids, targets, attenuation):
    """Reuse unperturbed upstream states and replay only the affected suffix."""
    sources = [model.embed(ids)]
    for layer in model.layers:
        layer(sources)
    baseline = sequence_nll(model, sources, targets)
    rows = []
    for reader in range(1, len(model.layers)):
        layer = model.layers[reader]
        inputs = sources[:1 + 2 * reader]
        weights = routing(layer.attn_mix, inputs)
        original = layer.attn_mix(inputs)
        reference_qk = projected_qk(layer.attention, layer.attn_norm(original))
        for writer in range(reader):
            index = 1 + 2 * writer
            contribution = weights[index].unsqueeze(-1).to(original.dtype) * inputs[index]
            changed = layer.attn_norm(original - attenuation * contribution)
            head_tv = attention_tv(reference_qk, projected_qk(layer.attention, changed))
            replay = inputs.copy()
            replay.append(layer.attention(changed))
            replay.append(layer.mlp(layer.mlp_norm(layer.mlp_mix(replay))))
            for later in model.layers[reader + 1:]:
                later(replay)
            intervened = sequence_nll(model, replay, targets)
            rows.append(dict(writer=writer, reader=reader,
                             baseline_routing_mean=weights[index].double().mean().item(),
                             baseline_nll=baseline, intervened_nll=intervened,
                             delta_nll=intervened - baseline, attention_tv=fmean(head_tv),
                             **{f"head_{i}_tv": value for i, value in enumerate(head_tv)}))
    return rows


def resolve_inputs(run, steps):
    paths = {step: run / f"step-{step:08d}.pt" for step in steps}
    protocol = run / "protocol.json"
    dataset = run.parent.parent / "data" / "validation.bin"
    missing = [str(p) for p in [protocol, dataset, *paths.values()] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required input(s):\n" + "\n".join(missing))
    return paths, protocol, dataset


def heldout_inputs(path, length):
    data = np.memmap(path, dtype="<u2", mode="r")
    required = SEQUENCES * length + 1
    if data.size < required:
        raise ValueError(f"validation.bin contains {data.size} tokens; {required} required")
    tokens = torch.from_numpy(np.array(data[:required], dtype=np.int64))
    return tokens[:-1].reshape(SEQUENCES, length), tokens[1:].reshape(SEQUENCES, length)


def write_atomic(path, content):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     newline="", encoding="utf-8") as output:
        try:
            if path.suffix == ".csv":
                writer = csv.DictWriter(output, fieldnames=content[0].keys())
                writer.writeheader()
                writer.writerows(content)
            else:
                json.dump(content, output, indent=2, allow_nan=False)
                output.write("\n")
        except BaseException:
            Path(output.name).unlink(missing_ok=True)
            raise
    os.replace(output.name, path)


def run_probe(run, output, steps, attenuation, threads):
    if not steps or any(step < 0 for step in steps) or len(set(steps)) != len(steps):
        raise ValueError("Pass at least one distinct, nonnegative checkpoint step")
    if not 0.0 <= attenuation <= 1.0 or threads < 1:
        raise ValueError("Attenuation must be in [0,1]; threads must be positive")
    paths, protocol_path, dataset = resolve_inputs(run, steps)
    protocol = json.loads(protocol_path.read_text())
    config = SimpleNamespace(**protocol["model"])
    if getattr(config, "architecture_tag", None) != "modern_full_attnres_v1":
        raise ValueError("Run protocol must identify the modern_full_attnres_v1 architecture")
    length = protocol["recipe"]["context"]
    ids, targets = heldout_inputs(dataset, length)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = Decoder(config).eval()
    rows = []
    edges = []
    for step, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["metrics"]["step"] != step:
            raise ValueError(f"Step in checkpoint disagrees with filename: {path}")
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        grouped = {}
        for sequence in range(SEQUENCES):
            result = measure_sequence(model, ids[sequence:sequence + 1],
                                      targets[sequence:sequence + 1], attenuation)
            for row in result:
                rows.append(dict(step=step, sequence=sequence, **row))
                grouped.setdefault((row["writer"], row["reader"]), []).append(row)
        for (writer, reader), group in grouped.items():
            means = {k: fmean(r[k] for r in group) for k in group[0] if k not in ("writer", "reader")}
            edges.append(dict(step=step, writer=writer, reader=reader, **means))
        print(f"Finished step {step}: {len(grouped)} edges, {SEQUENCES * length} tokens", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_atomic(output / "edges.csv", edges)
    write_atomic(output / "sequences.csv", rows)
    manifest = dict(run_dir=str(run.resolve()), dataset=str(dataset.resolve()), steps=list(steps),
                    model=config.architecture_tag, split="validation", token_offset=0,
                    sequences=SEQUENCES, context=length, target_tokens=SEQUENCES * length,
                    attenuation=attenuation, torch_version=str(torch.__version__), threads=threads,
                    baseline="Original four contiguous validation inputs, with next-token targets from the stream.",
                    intervention="At reader j remove attenuation times the original weighted output of attention i. "
                                 "Keep other terms at this mixer fixed; recompute all subsequent routing.",
                    delta_nll="Intervened minus baseline token-mean NLL, in nats, on the four-sequence probe.",
                    attention_tv="Half the L1 distance between baseline and intervened causal attention probabilities, "
                                 "averaged over query positions. attention_tv also averages over query heads.",
                    depth_weight="Mean original routing coefficient at the selected direct edge.")
    write_atomic(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, default=DEFAULT_STEPS,
                        help="Saved checkpoint steps (default: 4776 21612)")
    parser.add_argument("--attenuation", type=float, default=1.0,
                        help="Fraction of one contribution removed; 0 is a no-op control")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    run_probe(args.run_dir, args.output, args.steps, args.attenuation, args.threads)


if __name__ == "__main__":
    main()

"""Train the stories15M architecture from scratch on one eight-chip TPU host."""
import argparse
import fcntl
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from stories_model import CONTEXT, VOCAB, Stories15M

HERE = Path(__file__).resolve().parent
# Import the same single-host SPMD runtime, atomic JSON writer and device-LR SGD
# as the stock GPT-2 campaign. Its checkpoint module differs from the local pilot.
sys.path.insert(0, str(HERE.parent / 'stock_gpt2_sgdm_december_20261204'))
sys.path.insert(1, str(HERE.parents[1] / 'gpt2_small' / 'muon_speedrun'))
from checkpoint import to_cpu, write_json
from optim import TensorLrSGD
from runtime import Runtime


class Divergence(ValueError):
    """A numerical failure in this arm, as distinct from a TPU or data error."""


def load_data(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['dtype'] != '<u2' or manifest['vocab_size'] != VOCAB:
        raise ValueError('Expected 32K-vocabulary little-endian uint16 data')
    arrays = {}
    for split in ('train', 'val', 'test'):
        path = root / f'{split}.bin'
        count = manifest['splits'][split]['tokens']
        if count < 2 or path.stat().st_size != count * 2:
            raise ValueError(f'{path}: token count does not match manifest')
        arrays[split] = np.memmap(path, mode='r', dtype='<u2')
    return manifest, arrays


def rate(peak, step, total, warmup):
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup - 1) / max(1, total - warmup - 1)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def train_batch(model, stream, starts, opt, rt, args, lr):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'] = rt.scalar(lr)
    total = torch.zeros((), device=rt.device)
    offsets = np.arange(CONTEXT + 1)
    for i in range(0, args.batch_size, args.microbatch):
        ids = stream[starts[i:i + args.microbatch, None] + offsets].astype(np.int64)
        inputs = rt.put(torch.from_numpy(ids[:, :-1].copy()))
        targets = rt.put(torch.from_numpy(ids[:, 1:].copy()))
        with rt.autocast():
            logits = model(inputs)
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                   reduction='sum') / (args.batch_size * CONTEXT)
        loss.backward()
        total += loss.detach()
        rt.step()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    for grad in gradients:
        rt.replicate(grad)
    norm = sum(grad.detach().float().square().sum() for grad in gradients).sqrt()
    scale = torch.clamp(1.0 / (norm + 1e-6), max=1.)
    for grad in gradients:
        grad.mul_(scale)
    rt.step(wait=True)
    mean, grad_norm = total.item(), norm.item()
    if not (math.isfinite(mean) and math.isfinite(grad_norm)):
        raise Divergence(f'Nonfinite training NLL or gradient: {mean}, {grad_norm}')
    opt.step()
    rt.step(wait=True)
    return mean, grad_norm


@torch.no_grad()
def evaluate(model, stream, rt, args):
    # Uniform, disjoint blocks in a fixed panel. Padding only affects ignored targets,
    # preserves sharding for short splits, and includes the last incomplete block.
    nblocks = (len(stream) - 2) // CONTEXT + 1
    chosen = np.linspace(0, nblocks - 1, min(nblocks, args.eval_batches * args.batch_size), dtype=np.int64)
    loss_sum = torch.zeros((), device=rt.device)
    tokens = 0
    for index in range(0, len(chosen), args.microbatch):
        inputs = np.zeros((args.microbatch, CONTEXT), dtype=np.int64)
        targets = np.full_like(inputs, -100)
        for row, block in enumerate(chosen[index:index + args.microbatch]):
            pos = int(block) * CONTEXT
            data = stream[pos:pos + CONTEXT + 1]
            count = len(data) - 1
            inputs[row, :count] = data[:-1]
            targets[row, :count] = data[1:]
            tokens += count
        with rt.autocast():
            logits = model(rt.put(torch.from_numpy(inputs)))
            loss = F.cross_entropy(logits.float().flatten(0, 1), rt.put(torch.from_numpy(targets)).flatten(),
                                   reduction='sum', ignore_index=-100)
        loss_sum += loss.detach()
        rt.step()
    nll = loss_sum.item() / tokens
    if not math.isfinite(nll) or nll > 700:
        raise Divergence(f'Invalid evaluation NLL: {nll}')
    return nll, math.exp(nll), tokens


def make_optimizer(model, args, rt):
    if args.optimizer == 'sgdm':
        return TensorLrSGD(model.parameters(), lr=args.lr, momentum=0.9)
    groups = [{'params': [p for p in model.parameters() if p.ndim >= 2], 'weight_decay': 0.1},
              {'params': [p for p in model.parameters() if p.ndim < 2], 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                             foreach=False, fused=False, capturable=rt.tpu)


def save_pt(path, payload):
    temporary = path.with_suffix('.tmp')
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def publish_snapshot(root, state, metrics, metrics_only):
    basename = f"step-{metrics['step']:08d}"
    snapshot = root / (basename + '.pt')
    if not metrics_only and not snapshot.exists():
        save_pt(snapshot, {'model': state, 'metrics': metrics})
    write_json(root / (basename + '.json'), metrics)


def record_checkpoint(model, opt, rt, arrays, args, step, seconds, last_loss, norm):
    model.eval()
    started = time.monotonic()
    tokens = step * args.batch_size * CONTEXT
    metrics = {'step': step, 'tokens_seen': tokens, 'optimizer': args.optimizer,
               'seed': args.seed, 'train_seconds': seconds,
               'tokens_per_second': tokens / seconds if seconds else None,
               'train_minibatch_nll': last_loss, 'gradient_norm': norm}
    for split, data in arrays.items():
        nll, ppl, count = evaluate(model, data, rt, args)
        metrics.update({f'{split}_nll': nll, f'{split}_ppl': ppl, f'{split}_eval_tokens': count})
    metrics['eval_seconds'] = time.monotonic() - started
    model.train()
    root = args.output_dir
    # Keep a single crash-resumable optimizer state. Preserve each full-run
    # model snapshot independently for offline spectra, with one tied embedding.
    state = model.state_dict()
    del state['output.weight']
    state = to_cpu(state)
    state['output.weight'] = state['tok_embeddings.weight']
    save_pt(root / 'latest.pt', {'model': state, 'optimizer': to_cpu(opt.state_dict()),
                                  'metrics': metrics})
    publish_snapshot(root, state, metrics, args.metrics_only)
    print(json.dumps(metrics, allow_nan=False), flush=True)
    return metrics


def run(args):
    root = args.output_dir
    identity, arrays = load_data(args.data_dir)
    if len(arrays['train']) < CONTEXT + 1:
        raise ValueError('Training split must include one complete context and target')
    recipe = {k: v for k, v in vars(args).items() if k not in ('output_dir', 'data_dir')}
    recipe.update(data=identity, context=CONTEXT, schema=1, model='karpathy/stories15M')
    protocol = root / 'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text()) != recipe:
        raise ValueError(f'Cannot resume with a changed protocol: {root}')
    write_json(protocol, recipe)
    if (root / 'COMPLETE.json').exists():
        print(f'Already complete: {root}', flush=True)
        return
    rt = Runtime(args.device, root.parent / 'xla-cache')
    torch.manual_seed(args.seed)
    model = Stories15M().to(rt.device)
    model.output.weight = model.tok_embeddings.weight  # retain sharing across XLA device transfer
    for tensor in (*model.parameters(), *model.buffers()):
        rt.replicate(tensor)
    opt = make_optimizer(model, args, rt)
    print(json.dumps({'device': str(rt.device), 'chips': 8 if rt.tpu else 0,
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'optimizer': args.optimizer, 'steps': args.steps, 'seed': args.seed}), flush=True)
    latest = root / 'latest.pt'
    step, seconds = 0, 0.
    if latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        metrics = ck['metrics']
        step, seconds = metrics['step'], metrics['train_seconds']
        publish_snapshot(root, ck['model'], metrics, args.metrics_only)
        del ck
    else:
        metrics = record_checkpoint(model, opt, rt, arrays, args, 0, seconds, None, None)
    while step < args.steps:
        started = time.monotonic()
        # Reconstruct the exact global batch from (seed, update) after any restart.
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, step]))
        starts = rng.integers(0, len(arrays['train']) - CONTEXT, size=args.batch_size)
        lr = rate(args.lr, step + 1, args.steps, args.warmup_steps)
        loss, norm = train_batch(model, arrays['train'], starts, opt, rt, args, lr)
        step += 1
        seconds += time.monotonic() - started
        if step == 1 or step % 25 == 0:
            print(json.dumps({'step': step, 'lr': lr, 'train_minibatch_nll': loss,
                              'train_seconds': seconds, 'tokens_per_second': step * args.batch_size * CONTEXT / seconds}), flush=True)
        if step == args.steps or step % args.checkpoint_every == 0:
            metrics = record_checkpoint(model, opt, rt, arrays, args, step, seconds, loss, norm)
    write_json(root / 'COMPLETE.json', metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('tpu', 'cpu'), default='tpu')
    parser.add_argument('--optimizer', choices=('adamw', 'sgdm'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--eval-batches', type=int, default=16)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup-steps', type=int)
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 5e-4 if args.optimizer == 'adamw' else 0.03
    if args.warmup_steps is None:
        args.warmup_steps = min(1000, max(1, args.steps // 20))
    if (args.seed < 0 or min(args.batch_size, args.microbatch, args.steps, args.eval_batches,
                             args.checkpoint_every) < 1 or args.batch_size % args.microbatch or
            not 0 <= args.warmup_steps <= args.steps or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error('Invalid batch, update count, seed, evaluation interval, LR or warmup')
    if args.device == 'tpu' and args.microbatch % 8:
        parser.error('TPU microbatch must divide evenly over all eight chips')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Divergence as exc:
            write_json(args.output_dir / 'diverged.json', {'reason': str(exc)})
            print(exc, file=sys.stderr)
            return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

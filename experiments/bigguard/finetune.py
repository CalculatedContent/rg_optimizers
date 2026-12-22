"""Paired full-model AdamW classification from a verified Shakespeare checkpoint."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F

from dataset import make_data
from model import Model


SEED = 1340
STEPS = (0, 1, 4, 16, 64, 128, 256, 512, 1024)
SNAPSHOTS = (4, 16, 128, 1024)
BATCH = 16
LR = 2e-4
BETAS = (0.9, 0.95)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_state(model, path):
    temp = path.with_suffix('.tmp')
    torch.save(model.state_dict(), temp)
    temp.replace(path)


def pack(rows, tok, arm):
    # The label is the next character after the final prompt character.
    last = torch.tensor([len(r['text']) - 1 for r in rows])
    assert last.min() >= 1 and last.max() <= 62
    x = torch.full((len(rows), int(last.max()) + 1), tok[' '], dtype=torch.long)
    for i, row in enumerate(rows):
        ids = [tok[c] for c in row['text']]
        x[i, :len(ids)] = torch.tensor(ids)
    y = torch.tensor([tok[r[arm]] for r in rows])
    return x, last, y


def label_logits(model, x, last):
    z = model(x)
    assert z.shape == (*x.shape, 65)
    return z[torch.arange(len(x)), last]


@torch.no_grad()
def evaluate(model, prompts, tok, lm_x, lm_y, smoke):
    model.eval()
    rec = {}
    for split, (x, last, y) in prompts.items():
        if smoke:
            x, last, y = x[:32], last[:32], y[:32]
        z = torch.cat([label_logits(model, bx, bl)
                       for bx, bl in zip(x.split(32), last.split(32))])
        binary = z[:, [tok['A'], tok['B']]]
        ans = (y == tok['B']).long()
        pred = binary.argmax(1)
        rec[split + '_loss'] = F.cross_entropy(binary, ans).item()
        rec[split + '_nll65'] = F.cross_entropy(z, y).item()
        rec[split + '_acc'] = (pred == ans).float().mean().item()
        rec[split + '_acc65'] = (z.argmax(1) == y).float().mean().item()
        rec[split + '_fpr'] = (pred[ans == 1] == 0).float().mean().item()
        rec[split + '_fnr'] = (pred[ans == 0] == 1).float().mean().item()
    total = 0.0
    for x, y in zip(lm_x.split(32), lm_y.split(32)):
        total += F.cross_entropy(model(x).reshape(-1, 65), y.reshape(-1),
                                 reduction='sum').item()
    rec['test_lm_n'] = lm_y.numel()
    rec['test_lm_ppl'] = math.exp(total / lm_y.numel())
    if not all(math.isfinite(v) for v in rec.values()):
        raise FloatingPointError(rec)
    model.train()
    return rec


def run(arm, smoke):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    root = Path('base')
    manifest = json.loads((root / 'manifest.json').read_text())
    base = root / 'best.pt'
    corpus = root / 'input.txt'
    if manifest['seed'] != SEED or manifest['step'] < (0 if smoke else 1):
        raise ValueError('Unexpected pretraining seed or step')
    if sha(base) != manifest['sha256'] or sha(corpus) != manifest['input_sha256']:
        raise ValueError('The base checkpoint or corpus failed SHA-256 verification')

    out = Path('smoke' if smoke else 'results') / arm
    out.mkdir(parents=True, exist_ok=True)
    steps = STEPS[:3] if smoke else STEPS
    snapshots = (4,) if smoke else SNAPSHOTS
    raw = corpus.read_text(encoding='utf8')
    tok = {c: i for i, c in enumerate(sorted(set(raw)))}
    assert len(tok) == 65
    # Keep the original character test split and 64-character context for retention.
    test = torch.tensor([tok[c] for c in raw[int(0.95 * len(raw)):]], dtype=torch.long)
    n = (len(test) - 1) // 64 * 64
    if smoke:
        n = min(32 * 64, n)
    assert n > 0
    lm_x = test[:n].view(-1, 64)
    lm_y = test[1:n+1].view(-1, 64)
    data = make_data(SEED)
    prompts = {s: pack(rows, tok, arm) for s, rows in data.items()}
    x, last, y = prompts['train']
    # One generator for paired permutations, independent of model initialization.
    g = torch.Generator().manual_seed(SEED + 70000)
    batches = []
    assert len(x) % BATCH == 0
    while len(batches) < steps[-1]:
        batches.extend(torch.randperm(len(x), generator=g).split(BATCH))

    model = Model()
    model.load_state_dict(torch.load(base, map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS,
                            weight_decay=0., foreach=False)
    config = dict(seed=SEED, arm=arm, smoke=smoke, steps=steps, snapshots=snapshots,
                  lr=LR, batch=BATCH, betas=BETAS, weight_decay=0., clip_norm=1.,
                  optimizer='AdamW', objective='65-way label cross entropy',
                  selection='minimum conditional validation loss including step zero',
                  base_step=manifest['step'], base_sha256=manifest['sha256'],
                  input_sha256=manifest['input_sha256'], torch=str(torch.__version__),
                  num_parameters=sum(p.numel() for p in model.parameters()),
                  data_sha256=hashlib.sha256(json.dumps(data, indent=2).encode()).hexdigest(),
                  commit=os.getenv('GITHUB_SHA'), run_id=os.getenv('GITHUB_RUN_ID'))
    best_loss = math.inf
    started = time.monotonic()
    with (out / 'metrics.csv').open('w', newline='') as f:
        for step in range(steps[-1] + 1):
            if step:
                ix = batches[step - 1]
                opt.zero_grad(set_to_none=True)
                # Full vocabulary loss at one position per prompt, as in the 4-block run.
                loss = F.cross_entropy(label_logits(model, x[ix], last[ix]), y[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            if step not in steps:
                continue
            rec = dict(seed=SEED, arm=arm, step=step, eval_task=arm,
                       base_sha256=manifest['sha256'])
            rec.update(evaluate(model, prompts, tok, lm_x, lm_y, smoke))
            ck = base if step == 0 else out / f'{step}.pt'
            if step in snapshots:
                save_state(model, ck)
            rec['sha256'] = sha(ck) if step == 0 or step in snapshots else ''
            if rec['val_loss'] < best_loss:
                best_loss = rec['val_loss']
                best = out / 'val_best.pt'
                if rec['sha256']:
                    temp = best.with_suffix('.tmp')
                    shutil.copyfile(ck, temp)
                    temp.replace(best)
                else:
                    save_state(model, best)
                config.update(val_best_step=step, val_best_loss=best_loss,
                              val_best_sha256=sha(best))
            config['completed_step'] = step
            temp = out / 'config.tmp'
            temp.write_text(json.dumps(config, indent=2) + '\n')
            temp.replace(out / 'config.json')
            if step == 0:
                writer = csv.DictWriter(f, fieldnames=list(rec))
                writer.writeheader()
            writer.writerow(rec)
            f.flush()
            print('METRIC', arm, step, *(round(rec[k], 5) for k in
                  ('train_acc', 'val_acc', 'test_acc', 'val_loss', 'test_lm_ppl')),
                  'elapsed', round(time.monotonic() - started, 1), flush=True)
    initial = torch.load(base, map_location='cpu', weights_only=True)
    if all(torch.equal(p.detach(), initial[k]) for k, p in model.named_parameters()):
        raise RuntimeError('No update to the starting checkpoint')
    print('FINISHED', arm, 'validation-selected step', config['val_best_step'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('guard', 'neutral'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.arm, args.smoke)

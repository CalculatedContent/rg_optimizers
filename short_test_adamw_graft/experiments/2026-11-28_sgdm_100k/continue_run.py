"""Resume the five frozen Shakespeare SGDM endpoints from 20,000 to 100,000 updates."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['SHORT_GPT_DEVICE'] = 'cpu'

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '2026-11-24_five_seeds'
sys.path.insert(0, str(SOURCE))
import run_additional_seed as launcher
run = launcher.run
torch = run.torch
import numpy as np
from report import extract_spectrum

TARGET = 100000
START = 20000
SEEDS = tuple(range(1340, 1345))
SCHEDULE = dict(run.SCHEDULE, max_steps=TARGET, checkpoint_every=500)
STOP = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def stop_signal(*_):
    global STOP
    STOP = True


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assert_equal(a, b, path='state'):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_equal(a[key], b[key], f'{path}.{key}')
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for index, (left, right) in enumerate(zip(a, b)):
            assert_equal(left, right, f'{path}[{index}]')
    else:
        assert a == b, path


def parent_checkpoint(seed, cache, manifest):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f'seed_{seed}_checkpoints.zip'
    entry = manifest['seeds'][str(seed)]
    if not archive.exists():
        url = (f"https://raw.githubusercontent.com/{manifest['repository']}/"
               f"{manifest['parent_checkpoint_commit']}/{manifest['parent_experiment']}/"
               f'runs/seed_{seed}/checkpoints.zip')
        temp = archive.with_suffix('.download')
        with urllib.request.urlopen(url, timeout=120) as response, temp.open('wb') as output:
            import shutil
            shutil.copyfileobj(response, output)
        temp.replace(archive)
    assert run.base.sha(archive) == entry['archive_sha256'], 'Parent archive checksum mismatch'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {'checkpoint_2000.pt', 'checkpoint_20000.pt'}
        checkpoint = torch.load(io.BytesIO(z.read('checkpoint_20000.pt')),
                                map_location='cpu', weights_only=False)
    assert checkpoint['identity'] == entry['identity']
    assert checkpoint['progress']['step'] == START
    assert digest(checkpoint['progress']['history']) == entry['history_sha256']
    assert [x['step'] for x in checkpoint['progress']['history']] == list(range(0, START + 1, 500))
    assert all(group['lr'] == run.previous.lr_at(START, run.SGDM, SCHEDULE)
               for group in checkpoint['optimizer']['param_groups'])
    return checkpoint


def setup_from(checkpoint, seed):
    model, optimizer, rng, recipe = run.setup('sgdm', seed)
    model.load_state_dict(checkpoint['model'])
    # CPU load_state_dict may reuse momentum-tensor storage. The replay audit must
    # not advance the checkpoint's buffers before the production continuation.
    optimizer.load_state_dict(run.runtime.cpu_tree(checkpoint['optimizer']))
    run.base.restore_rng(checkpoint['rng'], rng)
    model.train()
    return model, optimizer, rng, recipe


def snapshot(model, optimizer, rng):
    return run.runtime.cpu_tree(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     rng=run.base.rng_state(rng)))


def verify_resume(checkpoint, seed, data):
    """A real frozen update must match exactly after checkpoint serialization/restoration."""
    untouched_checkpoint = run.runtime.cpu_tree(checkpoint)
    step = checkpoint['progress']['step']
    model, opt, rng, recipe = setup_from(checkpoint, seed)
    before = snapshot(model, opt, rng)
    expected_metrics = run.previous.update(model, opt, rng, data['train'], step, recipe, SCHEDULE)
    expected = snapshot(model, opt, rng)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'resume.pt'
        torch.save(before, path)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        model, opt, rng, recipe = setup_from(restored, seed)
        observed_metrics = run.previous.update(model, opt, rng, data['train'], step, recipe, SCHEDULE)
        assert_equal(expected_metrics, observed_metrics, 'loss_and_gradient_norm')
        assert_equal(expected, snapshot(model, opt, rng))
    assert_equal(untouched_checkpoint, checkpoint, 'input_checkpoint_unchanged')
    return dict(passed=True, checked_at=utc(), checkpoint_step=step,
                replayed_update=step + 1, bitwise_model_optimizer_rng_equal=True,
                input_checkpoint_unchanged=True,
                loss=observed_metrics[0], gradient_norm_before_clip=observed_metrics[1],
                learning_rate=run.previous.lr_at(step, recipe, SCHEDULE),
                model_parameter_tensors=len(list(model.parameters())),
                momentum_buffers=len(opt.state))


@torch.no_grad()
def sampled_training_metrics(model, data):
    """Same fixed 20 minibatches and loss averaging as the original sampled training CE."""
    mode = model.training
    model.eval()
    rng = torch.Generator().manual_seed(10001)
    losses, correct, count = [], 0, 0
    try:
        for _ in range(20):
            x, y = run.base.batch(data, rng)
            logits, loss = model(x, y)
            losses.append(loss.item())
            correct += int((logits.argmax(-1) == y).sum())
            count += y.numel()
    finally:
        model.train(mode)
    loss = sum(losses) / 20
    return dict(loss_nats_per_character=loss, perplexity=math.exp(loss),
                next_character_accuracy=correct / count, evaluated_targets=count,
                sampling='20 fixed minibatches of 12 x 64 targets; generator seed 10001')


def examine(model, rng, data, step, existing=None):
    saved_rng = run.base.rng_state(rng)
    saved_weights = run.weights_digest(model)
    row = copy.deepcopy(existing) if existing is not None else run.examine(model, data, step)
    row['training_sampled'] = sampled_training_metrics(model, data['train'])
    assert abs(row['training_sampled']['loss_nats_per_character'] - row['train_sample_loss']) < 1e-7
    row['test'] = run.base.full_eval(model, data['test'])
    summary, _ = extract_spectrum(row['alpha'])
    assert summary['valid_matrix_fits'] == 18
    row['confidence_tail_weighted_alpha'] = summary['confidence_tail_weighted_alpha']
    assert math.isfinite(row['confidence_tail_weighted_alpha'])
    for split in ('validation', 'test', 'training_sampled'):
        metrics = row[split]
        assert math.isfinite(metrics['loss_nats_per_character'])
        assert 0 <= metrics['next_character_accuracy'] <= 1
    assert row['test']['evaluated_targets'] == len(data['test']) - 1
    assert_equal(saved_rng, run.base.rng_state(rng), 'measurement_rng')
    assert saved_weights == run.weights_digest(model), 'Measurement changed weights'
    return row


def publish(seed):
    subprocess.run([sys.executable, str(ROOT / 'archive_progress.py'), '--seed', str(seed)], check=True)


def train(args):
    packages = launcher.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run.runtime.DEVICE = 'cpu'
    run.runtime.initialize()
    data = run.base.load_data(SOURCE / 'data/input.txt')
    manifest = read(ROOT / 'parent_manifest.json')
    parent_entry = manifest['seeds'][str(args.seed)]
    folder = args.output or ROOT / 'runs' / f'seed_{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if args.publish and folder.resolve() != (ROOT / 'runs' / f'seed_{args.seed}').resolve():
        raise ValueError('Publication requires the canonical seed output directory')
    design = dict(schema=1, study='Frozen Shakespeare SGDM continuation to 100000',
                  seed=args.seed, schedule=SCHEDULE, recipe=run.SGDM,
                  parent_checkpoint_commit=manifest['parent_checkpoint_commit'],
                  parent_archive_sha256=parent_entry['archive_sha256'],
                  parent_identity=parent_entry['identity'], parent_step=START,
                  parent_manifest_sha256=run.base.sha(ROOT / 'parent_manifest.json'),
                  frozen_sources=read(SOURCE / 'existing_seed1340/design.json')['sources'],
                  continuation_driver_sha256=run.base.sha(Path(__file__)),
                  input_sha256=run.base.INPUT_SHA, architecture=run.base.ARCHITECTURE,
                  batch_size=12, precision='float32', numerical_threads=1, packages=packages,
                  split='fixed contiguous 90/5/5',
                  test_policy='Fixed 100000-update endpoint; test metrics never alter updates, learning rate, stopping, or validation-best selection.',
                  alpha_policy='All18 unique matrices; weight sqrt(num_pl_spikes)/(D+0.02); fitted alpha, not alpha_weighted; tied embedding once.',
                  training_accuracy_policy='20 fixed minibatches per checkpoint, 15360 targets, generator seed10001; explicitly sampled training accuracy')
    identity = dict(arm='sgdm', seed=args.seed, design_sha256=digest(design), parent_identity=parent_entry['identity'])
    with run.previous.lock(folder / 'run.lock'):
        if (folder / 'design.json').exists():
            assert read(folder / 'design.json') == design, 'Continuation design changed'
        else:
            run.base.write_json(folder / 'design.json', design)
        last = folder / 'last.pt'
        if not last.exists() and (folder / 'checkpoint_latest.zip').exists():
            archive = folder / 'checkpoint_latest.zip'
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None and z.namelist() == ['last.pt']
                last.write_bytes(z.read('last.pt'))
        if last.exists():
            checkpoint = torch.load(last, map_location='cpu', weights_only=False)
            assert checkpoint['identity'] == identity, 'Checkpoint identity mismatch'
        else:
            checkpoint = parent_checkpoint(args.seed, args.parent_cache, manifest)
        assert START <= checkpoint['progress']['step'] <= TARGET
        audit = verify_resume(checkpoint, args.seed, data)
        run.base.write_json(folder / 'resume_audit.json', audit)
        model, opt, rng, recipe = setup_from(checkpoint, args.seed)
        p = copy.deepcopy(checkpoint['progress'])
        if p['step'] == START:
            validation = run.base.full_eval(model, data['validation'])
            expected = parent_entry['endpoint']['metrics']['validation']
            assert validation['next_character_accuracy'] == expected['next_character_accuracy']
            assert abs(validation['loss_nats_per_character'] - expected['loss_nats_per_character']) < 1e-7
            p['history'][-1] = examine(model, rng, data, START, p['history'][-1])
            test = p['history'][-1]['test']
            expected_test = parent_entry['endpoint']['metrics']['test']
            assert test['next_character_accuracy'] == expected_test['next_character_accuracy']
            assert abs(test['loss_nats_per_character'] - expected_test['loss_nats_per_character']) < 1e-7
        assert [row['step'] for row in p['history']] == list(range(0, (p['step'] // 500) * 500 + 1, 500))
        session_start = time.monotonic()
        execution = dict(seed=args.seed, started_at=utc(), initial_step=p['step'],
                         target=TARGET, packages=packages, runtime=run.runtime.environment(),
                         github={k: os.getenv(k) for k in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_SHA', 'RUNNER_OS', 'RUNNER_ARCH', 'ImageVersion')})
        run.base.write_json(folder / 'execution.json', execution)

        def save(reason):
            run.save_checkpoint(last, model, opt, rng, p, identity)
            result = dict(completed=p['step'] == TARGET, step=p['step'], target=TARGET,
                          identity=identity, parent_archive_sha256=parent_entry['archive_sha256'],
                          history=p['history'], best_validation_loss=p['best_loss'],
                          best_validation_step=p['best_step'], training_seconds=p['training_seconds'],
                          checkpoint_sha256=run.base.sha(last), stop_reason=reason, updated_at=utc())
            run.base.write_json(folder / 'result.json', result)
            execution.update(step=p['step'], status='completed' if p['step'] == TARGET else reason,
                             session_seconds=time.monotonic() - session_start, updated_at=utc())
            run.base.write_json(folder / 'execution.json', execution)

        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        save('running')
        print(json.dumps(dict(event='resumed', seed=args.seed, step=p['step'], target=TARGET,
                              lr=run.previous.lr_at(p['step'], recipe, SCHEDULE), audit=audit)), flush=True)
        try:
            while p['step'] < args.until_step:
                start = time.monotonic()
                loss, norm = run.previous.update(model, opt, rng, data['train'], p['step'], recipe, SCHEDULE)
                run.runtime.synchronize()
                p['training_seconds'] += time.monotonic() - start
                p['step'] += 1
                if p['step'] % 500 == 0:
                    row = examine(model, rng, data, p['step'])
                    row.update(lr=opt.param_groups[0]['lr'], last_minibatch_loss=loss,
                               gradient_norm_before_clip=norm)
                    p['history'].append(row)
                    val = row['validation_loss']
                    if p['best_loss'] is None or val < p['best_loss']:
                        p.update(best_loss=val, best_step=p['step'], best_state=run.runtime.cpu_tree(model.state_dict()))
                    save('running')
                    print(json.dumps(dict(seed=args.seed, step=p['step'], alpha=row['confidence_tail_weighted_alpha'],
                                          test_accuracy=row['test']['next_character_accuracy'],
                                          validation_loss=val, session_seconds=time.monotonic() - session_start)), flush=True)
                    if args.publish and p['step'] % 10000 == 0 and p['step'] < args.until_step:
                        publish(args.seed)
                if STOP or time.monotonic() - session_start >= args.max_session_minutes * 60:
                    save('interrupted' if STOP else 'session_time_limit')
                    if args.publish:
                        publish(args.seed)
                    return 75
            reason = 'fixed100000_update_budget' if p['step'] == TARGET else 'staged_checkpoint'
            save(reason)
            if args.publish:
                publish(args.seed)
            return 0
        except Exception as exc:
            # Preserve the most recent consistent checkpoint. An interrupted numerical update
            # must never be recorded as a successfully completed update.
            run.base.write_json(folder / 'failure.json', dict(seed=args.seed, step=p['step'], error=repr(exc), utc=utc()))
            if args.publish and last.exists():
                try:
                    publish(args.seed)
                except Exception as archive_error:
                    print(f'Failure checkpoint publication also failed: {archive_error}', file=sys.stderr)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--target', type=int, choices=[TARGET], default=TARGET)
    parser.add_argument('--until-step', type=int, default=TARGET)
    parser.add_argument('--parent-cache', type=Path, default=ROOT / 'cache')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--max-session-minutes', type=float, default=300)
    args = parser.parse_args()
    if not START <= args.until_step <= TARGET or args.until_step % 500:
        parser.error('--until-step must be a multiple of500 from20000 through100000')
    if not 0 < args.max_session_minutes <= 300:
        parser.error('--max-session-minutes must be in (0,300]')
    return train(args)


if __name__ == '__main__':
    raise SystemExit(main())

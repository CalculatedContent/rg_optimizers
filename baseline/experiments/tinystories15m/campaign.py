"""Screen peak LRs on validation, then train and analyze two matched finalists."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
GRID = {"adamw": (0.0002, 0.0005, 0.001), "sgdm": (0.02, 0.07, 0.2)}
DIVERGED = 3


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def train(spec, directory, args, pilot):
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / 'COMPLETE.json'
    failed = directory / 'diverged.json'
    steps = spec['steps']
    if not complete.exists() and not failed.exists():
        command = [sys.executable, str(HERE / 'train.py'),
                   '--device', 'tpu', '--data-dir', str(args.work / 'data'),
                   '--output-dir', str(directory), '--optimizer', spec['optimizer'],
                   '--seed', str(args.seed), '--lr', str(spec['lr']), '--steps', str(steps),
                   '--batch-size', str(args.batch_size), '--microbatch', str(args.microbatch),
                   '--checkpoint-every', str(math.ceil(steps / (4 if pilot else 20))),
                   '--eval-batches', str(args.eval_batches), '--warmup-steps', str(spec['warmup_steps'])]
        if pilot:
            command.append('--metrics-only')
        print(f'Training {directory.name}: {steps} updates, peak LR {spec["lr"]}', flush=True)
        result = subprocess.run(command, cwd=HERE)
        if result.returncode and not (result.returncode == DIVERGED and failed.is_file()):
            raise subprocess.CalledProcessError(result.returncode, command)
    if failed.is_file():
        return {**spec, 'status': 'diverged', 'diagnostic': str(failed)}
    if not complete.is_file():
        raise RuntimeError(f'Missing training completion record in {directory}')
    rows = sorted((read(path) for path in directory.glob('step-*.json')), key=lambda r: r['step'])
    if not rows or rows[-1]['step'] != steps:
        raise RuntimeError(f'Missing final metrics for {directory}')
    if any(not math.isfinite(row['val_ppl']) for row in rows):
        raise RuntimeError(f'Unexpected nonfinite validation perplexity in completed run {directory}')
    last = rows[-1]
    record = dict(**spec, status='complete', directory=str(directory),
                  final_val_ppl=last['val_ppl'], train_seconds=last['train_seconds'],
                  eval_seconds=sum(row['eval_seconds'] for row in rows), tokens_seen=last['tokens_seen'])
    if pilot:
        # The pilot is never resumed into a finalist: its cosine schedule was shorter.
        # COMPLETE.json and all measurements remain after releasing this recovery snapshot.
        (directory / 'latest.pt').unlink(missing_ok=True)
        return record
    best = min(rows, key=lambda r: r['val_ppl'])
    record.update(best_validation_checkpoint={key: best[key] for key in
                  ('step', 'tokens_seen', 'train_ppl', 'val_ppl', 'test_ppl')},
                  best_at_budget_limit=(best['step'] == steps),
                  validation_improved_at_last_measurement=(len(rows) > 1 and last['val_ppl'] < rows[-2]['val_ppl']))
    return record


def training_eta(summary, args):
    complete = [r for r in summary['pilots'] if r['status'] == 'complete']
    if not complete:
        return None
    rates, finalist_seconds = {}, {}
    remaining = 0.0
    for arm, grid in summary['config']['grid'].items():
        samples = [r for r in complete if r['optimizer'] == arm] or complete
        seconds_per_step = statistics.median(r['train_seconds'] / r['steps'] for r in samples)
        rates[arm] = seconds_per_step
        finalist_seconds[arm] = round(seconds_per_step * args.steps, 1)
        finished_pilots = sum(r['optimizer'] == arm for r in summary['pilots'])
        remaining += seconds_per_step * args.pilot_steps * (len(grid) - finished_pilots)
        if arm not in summary['finalists']:
            remaining += finalist_seconds[arm]
    return dict(remaining_training_seconds=round(remaining, 1),
                seconds_per_update=rates, finalist_training_seconds=finalist_seconds,
                includes='Training updates only. Evaluation, spectral analysis and orchestration are separate.')


def analyze(directory, ww_python):
    start = time.monotonic()
    subprocess.run([ww_python, str(HERE / 'analyze.py'), '--run-dir', str(directory)], check=True, cwd=HERE)
    spectra = [read(path)['summary'] for path in (directory / 'spectra').glob('step-*.json')]
    if not spectra or not (directory / 'trajectory.csv').is_file():
        raise RuntimeError(f'Missing WeightWatcher outputs in {directory}')
    return dict(measured_checkpoint_seconds=sum(r['weightwatcher_seconds'] for r in spectra),
                analysis_process_seconds=round(time.monotonic() - start, 2), checkpoints=len(spectra),
                trajectory=str(directory / 'trajectory.csv'))


def run(args):
    root = args.runs_dir
    config = dict(schema=1, seed=args.seed, data=str(args.work / 'data'), data_manifest=read(args.work / 'data' / 'manifest.json'),
                  device='tpu', skip_reference=args.skip_reference,
                  batch_size=args.batch_size, microbatch=args.microbatch, eval_batches=args.eval_batches,
                  pilot_steps=args.pilot_steps, steps=args.steps, warmup_steps=args.warmup_steps,
                  pilot_warmup_steps=min(args.warmup_steps, args.pilot_steps // 10),
                  grid={'adamw': args.adamw_lrs, 'sgdm': args.sgdm_lrs})
    manifest = root / 'campaign-config.json'
    if manifest.exists() and read(manifest) != config:
        raise RuntimeError(f'Run parameters changed. Choose a new --runs-dir to preserve {root}.')
    save(manifest, config)
    summary = dict(status='screening', config=config, pilots=[], finalists={}, diagnostics={})
    output = root / 'summary.json'
    if output.is_file():
        previous = read(output)
        if previous.get('status') == 'complete':
            print(f'Campaign already completed. Results: {output}', flush=True)
            return 0
    if not args.skip_reference:
        summary['status'] = 'scoring_reference'
        save(output, summary)
        subprocess.run([sys.executable, str(HERE / 'score_reference.py'), '--data-dir', str(args.work / 'data'),
                        '--output-dir', str(root), '--batch-size', str(args.batch_size),
                        '--microbatch', str(args.microbatch), '--eval-batches', str(args.eval_batches)],
                       check=True, cwd=HERE)
        summary['reference'] = read(root / 'reference.json')
    summary['status'] = 'screening'
    save(output, summary)

    # Interleave optimizer arms so throughput estimates cover both early in the screen.
    grid = config['grid']
    for index in range(max(map(len, grid.values()))):
        for arm, rates in grid.items():
            if index >= len(rates):
                continue
            lr = rates[index]
            directory = root / 'screen' / f'{arm}-lr{lr}'
            spec = dict(optimizer=arm, lr=lr, steps=args.pilot_steps, warmup_steps=config['pilot_warmup_steps'])
            summary['pilots'].append(train(spec, directory, args, pilot=True))
            estimate = training_eta(summary, args)
            summary['estimated_time'] = estimate
            save(output, summary)
            if estimate is not None:
                print(f'Pilot-based remaining training estimate: {estimate["remaining_training_seconds"] / 3600:.2f} h '
                      '(plus evaluation and WeightWatcher).', flush=True)

    summary['status'] = 'training_finalists'
    for arm, rates in grid.items():
        ranked = sorted((r for r in summary['pilots'] if r['optimizer'] == arm and r['status'] == 'complete'),
                        key=lambda r: r['final_val_ppl'])
        for rank, pilot in enumerate(ranked, start=1):
            lr = pilot['lr']
            directory = root / 'final' / f'{arm}-lr{lr}'
            spec = dict(optimizer=arm, lr=lr, steps=args.steps, warmup_steps=args.warmup_steps)
            result = train(spec, directory, args, pilot=False)
            if result['status'] == 'complete':
                result.update(pilot_validation_rank=rank, at_lowest_tested_lr=lr == min(rates),
                              at_highest_tested_lr=lr == max(rates))
                summary['finalists'][arm] = result
                break
            summary['diagnostics'].setdefault(arm, []).append(result)
            save(output, summary)
        if arm not in summary['finalists']:
            summary['finalists'][arm] = dict(status='all_candidates_diverged')
        summary['estimated_time'] = training_eta(summary, args)
        save(output, summary)

    # Finish all training before starting the separate native TPU environment.
    summary['status'] = 'analyzing_finalists'
    save(output, summary)
    finalists = [r for r in summary['finalists'].values() if r['status'] == 'complete']
    for arm, result in summary['finalists'].items():
        if result['status'] == 'complete':
            directory = Path(result['directory'])
            timing = analyze(directory, args.ww_python)
            result['weightwatcher'] = timing
            remaining = sum(len(list(Path(r['directory']).glob('step-*.pt'))) for r in finalists if 'weightwatcher' not in r)
            ww_seconds = remaining * timing['measured_checkpoint_seconds'] / timing['checkpoints']
            summary['estimated_time']['remaining_weightwatcher_seconds'] = round(ww_seconds, 1)
            if remaining:
                print(f'First finalist spectra predict {ww_seconds / 3600:.2f} h for the remaining {remaining} checkpoint fits.', flush=True)
            print(f'{arm}: {result["best_validation_checkpoint"]}', flush=True)
            save(output, summary)
    success = all(r['status'] == 'complete' for r in summary['finalists'].values())
    summary['status'] = 'complete' if success else 'incomplete_divergence'
    save(output, summary)
    print(f'Campaign {summary["status"]}. Results: {output}', flush=True)
    return 0 if success else DIVERGED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='experiment root containing data/')
    parser.add_argument('--ww-python', required=True, help='Python executable in the native TPU WeightWatcher environment')
    parser.add_argument('--runs-dir', type=Path, help='new directory inside the experiment root for a separate comparison (relative to --work)')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--microbatch', type=int, default=64)
    parser.add_argument('--pilot-steps', type=int, default=500)
    parser.add_argument('--steps', type=int, default=20_000)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--eval-batches', type=int, default=8)
    parser.add_argument('--adamw-lrs', type=float, nargs='+', default=list(GRID['adamw']))
    parser.add_argument('--sgdm-lrs', type=float, nargs='+', default=list(GRID['sgdm']))
    parser.add_argument('--skip-reference', action='store_true', help='skip the released-checkpoint evaluation')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    for rates in (args.adamw_lrs, args.sgdm_lrs):
        if len(set(rates)) != len(rates) or any(not math.isfinite(lr) or lr <= 0 for lr in rates):
            parser.error('Each optimizer grid must contain distinct finite positive learning rates.')
    if min(args.batch_size, args.microbatch, args.pilot_steps, args.steps, args.eval_batches) < 1:
        parser.error('Batch sizes, evaluation batches and step counts must be positive.')
    if args.batch_size % args.microbatch or args.microbatch % 8:
        parser.error('The global microbatch must divide the global batch and be divisible by 8 on TPU.')
    if not 0 <= args.warmup_steps < args.steps:
        parser.error('Warmup must be nonnegative and shorter than the finalist run.')
    args.work = args.work.resolve()
    args.runs_dir = (args.work / (args.runs_dir or 'runs')).resolve()
    if args.runs_dir == args.work or not args.runs_dir.is_relative_to(args.work):
        parser.error('--runs-dir must be a dedicated directory inside --work.')
    if args.runs_dir.exists() and not (args.runs_dir / 'campaign-config.json').exists():
        if any(p.name != 'campaign.lock' for p in args.runs_dir.iterdir()):
            parser.error('A new --runs-dir must be empty.')
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    with (args.runs_dir / 'campaign.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, 'Another campaign is active in this runs directory.\n')
        return run(args)


if __name__ == '__main__':
    sys.exit(main())

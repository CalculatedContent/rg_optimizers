"""Archive raw WeightWatcher diagnostics and rank completed trials by validation only."""
import csv
import json
import math
import shutil
import sys
from pathlib import Path

LRS = ('0.005', '0.01', '0.02', '0.04', '0.08')
MOMENTA = ('0.85', '0.90', '0.95', '0.97', '0.99')


def ppl(loss):
    if loss is None:
        return None
    return math.exp(loss) if math.isfinite(loss) and loss < 709 else None


def metric(record, partition):
    return ppl(record.get('metrics', {}).get(partition, {}).get('loss_nats_per_character'))


def main():
    source, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for lr in LRS:
        for momentum in MOMENTA:
            key = f'lr-{lr}-m-{momentum}'
            folder = source / f'muon-grid-diagnostics-{key}'
            row = dict(trial=key, muon_lr=float(lr), momentum=float(momentum), seed=1340,
                       status='missing', best_validation_step=None, best_validation_ppl=None,
                       endpoint_validation_ppl=None, selected_train_ppl=None,
                       selected_test_ppl=None, last_recorded_step=None)
            if folder.exists():
                shutil.copytree(folder, dest / key, dirs_exist_ok=True)
                row['status'] = 'incomplete'
                progress = list(folder.rglob('progress.json'))
                if progress:
                    row['last_recorded_step'] = json.loads(progress[0].read_text()).get('step')
                results = list(folder.rglob('result.json'))
                if len(results) == 1:
                    try:
                        obj = json.loads(results[0].read_text())
                        assert obj['seed'] == 1340 and obj['arm'] == 'muon'
                        assert obj['completed'] and obj['endpoint']['step'] == 20000
                        history = obj['history']
                        assert [h['step'] for h in history] == list(range(0, 20001, 500))
                        best = obj['validation_selected']
                        assert best['step'] > 0
                        selected_val = metric(best, 'validation')
                        assert selected_val is not None
                        row.update(status='completed', best_validation_step=best['step'],
                                   best_validation_ppl=selected_val,
                                   endpoint_validation_ppl=metric(obj['endpoint'], 'validation'),
                                   selected_train_ppl=metric(best, 'train'),
                                   selected_test_ppl=metric(best, 'test'),
                                   last_recorded_step=20000)
                    except (ValueError, KeyError, AssertionError, TypeError) as exc:
                        row['status'] = 'invalid_result'
                        row['error'] = str(exc)
            rows.append(row)
    rows.sort(key=lambda r: (r['best_validation_ppl'] is None,
                              r['best_validation_ppl'] if r['best_validation_ppl'] is not None else math.inf,
                              r['trial']))
    complete = [r for r in rows if r['status'] == 'completed']
    (dest / 'summary.json').write_text(json.dumps(dict(expected=25, completed=len(complete),
        selection='minimum validation perplexity (among post-update checkpoints, matching frozen driver); test and alpha never used',
        best=complete[0] if complete else None, trials=rows), indent=2, allow_nan=False) + '\n')
    fields = ['trial', 'muon_lr', 'momentum', 'seed', 'status', 'best_validation_step',
              'best_validation_ppl', 'endpoint_validation_ppl', 'selected_train_ppl',
              'selected_test_ppl', 'last_recorded_step', 'error']
    with (dest / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Completed {len(complete)}/25 trials; best validation-selected trial: {complete[0] if complete else None}')


if __name__ == '__main__':
    main()

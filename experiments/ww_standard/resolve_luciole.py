"""Resolve public file checksums only from the fixed publisher digest job."""
import csv
import json
import re
import subprocess
import time
from pathlib import Path

REPO = 'CalculatedContent/rg_optimizers'
REVISION = 'b2a11b3e7b372a6f2fdd74a303b715d33d35e307'
RUN = 51889219441
JOB = 160426457434


def resolve(rows, log):
    pattern = re.compile(r'^(?:[0-9T:.Z-]+ )?DIGEST (phase[123](?:-annealing)?-step[0-9]{7}) ([0-9a-f]{64}) ([0-9a-f]{64})$')
    pins = [m.groups() for line in log.splitlines() if (m := pattern.fullmatch(line.strip()))]
    if (len(pins) != 13 or [p[0] for p in pins] != [row['tag'] for row in rows] or
            len(set(p[1] for p in pins)) != 1 or len(set(p[2] for p in pins)) != 13):
        raise ValueError('Expected 13 distinct weight files in order and one tokenizer')
    for row, (tag, tok, weight) in zip(rows, pins, strict=True):
        row.update(sha=weight[:40], tokenizer_pin=tok, weights_pin=weight)
    return rows


def fetch(path):
    return subprocess.check_output(['gh','api',f'repos/{REPO}/actions/{path}'], text=True)


def main():
    for _ in range(125):
        r = json.loads(fetch(f'runs/{RUN}'))
        if (r['id'] != RUN or r['head_sha'] != REVISION or r['run_attempt'] != 1
                or r['path'] != '.github/workflows/ww-luciole-sources.yml'
                or r['head_branch'] != 'experiment/ww-ladders-1224-all' or r['event'] != 'push'):
            raise ValueError('Unexpected digest job identity')
        if r['status'] == 'completed':
            break
        time.sleep(30)
    if r['conclusion'] != 'success':
        raise RuntimeError('Publisher weight digest verification did not finish successfully')
    info = json.loads(fetch(f'runs/{RUN}/jobs'))
    if not any(j['id']==JOB and j['conclusion']=='success' for j in info['jobs']):
        raise RuntimeError('Missing successful digest job')
    with open('luciole_sources.csv') as f:
        rows = resolve(list(csv.DictReader(f)), fetch(f'jobs/{JOB}/logs'))
    with Path('luciole_stride10.csv').open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\\n')
        out.writeheader()
        out.writerows(rows)
    print('Pinned 13 Luciole weight hashes and verified the shared tokenizer.')


if __name__ == '__main__':
    main()

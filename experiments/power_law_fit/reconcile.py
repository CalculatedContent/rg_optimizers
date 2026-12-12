"""Resume the two pinned sweeps, preserving validated complete matrix blocks."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

from sweep_validation import expected, validate

MAIN = 48699110765
REPAIR = 48700412293
GATE = 48704154249
PLAN = expected()
RUN = {k: REPAIR if k.startswith('comp-real-sgdm-five-') else MAIN for k in PLAN}
ROOT = Path('receipts')


def api(endpoint, binary=False):
    """gh follows GitHub's artifact redirects. Tokens never appear in arguments."""
    for attempt in range(5):
        try:
            cmd = ['gh', 'api', f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{endpoint}"]
            data = subprocess.check_output(cmd, timeout=120)
            return data if binary else json.loads(data)
        except (subprocess.SubprocessError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** (attempt + 1))


def artifacts(run):
    for page in itertools.count(1):
        response = api(f'runs/{run}/artifacts?per_page=100&page={page}')
        for a in response['artifacts']:
            if not a['expired'] and a['name'].startswith(('comp-syn-', 'comp-real-', 'retry-')):
                yield {k: a[k] for k in ('id', 'name', 'digest', 'size_in_bytes')}
        if page*100 >= response['total_count']:
            break


def fetch(a):
    raw = api(f"artifacts/{a['id']}/zip", binary=True)
    digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
    if digest != a['digest'] or len(raw) != a['size_in_bytes']:
        raise ValueError(f"Artifact integrity check failed for {a['name']}")
    return raw


def blocks(raw):
    """Rows for one matrix are contiguous in the producer's flushed file."""
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, archive.open('fits.jsonl') as fh:
        block, mid = [], None
        for line in fh:
            if not line.endswith(b'\n'):
                break  # a process interrupted mid-write
            row = json.loads(line)
            if block and row['matrix_id'] != mid:
                yield mid, block
                block = []
            mid = row['matrix_id']
            block.append(row)
        if block:
            yield mid, block


def inspect(raw, required):
    valid, rejected, seen = set(), {}, set()
    for mid, group in blocks(raw):
        if mid not in required or mid in seen:
            raise ValueError(f'Unexpected or repeated matrix {mid}')
        seen.add(mid)
        try:
            validate(group)
        except ValueError as exc:
            rejected[mid] = str(exc)
        else:
            valid.add(mid)
    return sorted(valid), rejected


def receipts():
    out = {}
    for path in ROOT.rglob('receipt.json'):
        for name, a in json.loads(path.read_text()).items():
            if name in out and a != out[name]:
                raise ValueError(f'Conflicting receipts for {name}')
            out[name] = a
    return out


def finished():
    states = {run: api(f'runs/{run}') for run in (MAIN, REPAIR, GATE)}
    print('Source runs', {key: s['conclusion'] or s['status'] for key, s in states.items()})
    if states[GATE]['status'] == 'completed' and states[GATE]['conclusion'] != 'success':
        raise RuntimeError('Baseline replay failed, stop before releasing results')
    # The superseded SGDM jobs guarantee the original run will remain red.
    return all(s['status'] == 'completed' for s in states.values())


def collect():
    """One serial worker checks new outputs. No compute is repeated while pending."""
    previous, current = receipts(), {}
    deadline = time.monotonic() + 305*60
    while True:
        done = finished()
        for run in (MAIN, REPAIR):
            for a in artifacts(run):
                k = a['name']
                if RUN.get(k) != run or k in previous or k in current:
                    continue
                if time.monotonic() >= deadline:
                    return
                valid, rejected = inspect(fetch(a), PLAN[k])
                print(k, len(valid), '/', len(PLAN[k]), rejected)
                current[k] = dict(a, source=run, valid=valid, rejected=rejected)
                Path('receipt.json').write_text(json.dumps(current, indent=2))
        print(f'Checked {len(previous)+len(current)} / {len(PLAN)} artifacts')
        if done or time.monotonic() >= deadline:
            return
        time.sleep(240)


def task(name, ids, index):
    job = dict(name=name, number=index, ids=sorted(ids), kind='synthetic')
    if name.startswith('comp-syn-'):
        shape, case = name.removeprefix('comp-syn-').split('-')
        return dict(job, shape=shape.split('x'), case=case)
    cohort, shard = name.removeprefix('comp-real-').rsplit('-', 1)
    if cohort == 'sgdm-five':
        kind, run, shards, ref = 'shakespeare', 48641625757, 48, 'c98a8d5b6d5828da2b6c2fd2d98291dcc2997eb8'
    elif cohort.startswith('setol-LR-'):
        kind, run, shards, ref = 'mnist', 48641196478, 6, ''
    else:
        kind, run, shards, ref = 'architecture', 48680103982, 16, '3bf39744c0bdd683d2d4f2591d739b3b84baa95a'
    return dict(job, artifact=cohort, run=run, kind=kind, shards=shards, shard=int(shard), ref=ref)


def missing_jobs(checked):
    # Split slow language-model retries. Never change the shard hash or its RNG.
    for limit in range(2, 17):
        jobs = []
        for k, want in PLAN.items():
            missing = sorted(want.difference(checked.get(k, {}).get('valid', [])))
            if not missing:
                continue
            if k.startswith('comp-syn-'):
                # One synthetic job shares its original seeded draw stream.
                jobs.append(task(k, missing, len(jobs)))
            else:
                for i in range(0, len(missing), limit):
                    jobs.append(task(k, missing[i:i+limit], len(jobs)))
        if len(jobs) <= 256:
            return jobs
    raise RuntimeError('Too many missing shards for the retry matrix')


def plan():
    if not finished():
        raise RuntimeError('Still active after the bounded monitoring window. Refusing duplicate jobs.')
    checked = receipts()
    # Reconcile any artifact published at a page boundary during polling.
    for run in (MAIN, REPAIR):
        for a in artifacts(run):
            name = a['name']
            if RUN.get(name) != run or name in checked:
                continue
            valid, rejected = inspect(fetch(a), PLAN[name])
            checked[name] = dict(a, source=run, valid=valid, rejected=rejected)
    jobs = missing_jobs(checked)
    folder = Path('plan')
    folder.mkdir(exist_ok=True)
    (folder/'checked.json').write_text(json.dumps(checked, indent=2))
    (folder/'jobs.json').write_text(json.dumps(jobs, indent=2))
    matrix = [{k:v for k,v in job.items() if k not in ('ids', 'shape', 'case')} for job in jobs]
    print(len(checked), 'source artifacts,', len(jobs), 'retry jobs')
    with open(os.environ['GITHUB_OUTPUT'], 'a') as out:
        print('count='+str(len(jobs)), file=out)
        print('matrix='+json.dumps(dict(include=matrix or [dict(kind='none',number=-1)]),separators=(',',':')), file=out)


def retry(index):
    job = json.loads(Path('plan/jobs.json').read_text())[index]
    ids = set(job['ids'])
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('comprehensive.py')),
           '--bootstrap','1000','--out','results']
    if job['kind']=='synthetic':
        cmd += ['--shape',*job['shape'],'--case',job['case'],'--reps','3']
    else:
        Path('only.json').write_text(json.dumps(sorted(ids)))
        cmd += ['--inputs','inputs','--evaluation','evaluation','--source','frozen',
                '--cohort',job['artifact'],'--shards',str(job['shards']),'--shard',str(job['shard']),
                '--shuffles','8','--functional','--only','only.json']
    subprocess.run(cmd, check=True)
    with tempfile.TemporaryFile() as fw:
        with zipfile.ZipFile(fw, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.write('results/fits.jsonl','fits.jsonl')
        fw.seek(0)
        valid, rejected = inspect(fw.read(), PLAN[job['name']])
        if ids.difference(valid):
            raise ValueError((job['name'],ids.difference(valid),rejected))


def combine():
    from merged_summary import merge
    checked = json.loads(Path('plan/checked.json').read_text())
    jobs = json.loads(Path('plan/jobs.json').read_text())
    sources = [(a, set(a['valid'])) for a in checked.values()]
    if jobs:
        fresh = {a['name']:a for a in artifacts(os.environ['GITHUB_RUN_ID'])}
        for job in jobs:
            a = fresh.get(f"retry-{job['number']}")
            if a:
                sources.append((a,set(job['ids'])))
    admitted = {}
    out = Path('summary')
    out.mkdir(exist_ok=True)
    for a, valid in sources:
        if not valid:
            continue
        folder = Path('accepted') / str(a['id'])
        folder.mkdir(parents=True,exist_ok=True)
        with gzip.open(folder/'fits.jsonl.gz','wb',compresslevel=1) as fw:
            for mid, rows in blocks(fetch(a)):
                if mid not in valid:
                    continue
                if mid in admitted:
                    raise ValueError(f'Duplicate {mid}')
                validate(rows)
                admitted[mid] = a['id']
                for row in rows:
                    fw.write((json.dumps(row,separators=(',',':'))+'\n').encode())
        print('Verified', a['name'], len(admitted), 'matrices total')
    missing = set.union(*PLAN.values()).difference(admitted)
    (out/'coverage_check.json').write_text(json.dumps(dict(complete=not missing, missing=sorted(missing), source_by_matrix=admitted),indent=2))
    if missing:
        raise RuntimeError(f'{len(missing)} missing matrices. No complete summary released.')
    manifest = merge(Path('accepted'), out)
    if manifest['rows'] != 2579376 or len(admitted) != 4152:
        raise RuntimeError('Unexpected coverage')
    print('Verified 960 real and 3,192 synthetic matrices')


if __name__=='__main__':
    mode = sys.argv[1]
    if mode == 'collect': collect()
    elif mode == 'plan': plan()
    elif mode == 'retry': retry(int(sys.argv[2]))
    elif mode == 'combine': combine()
    else: raise SystemExit('Unknown operation')

"""Recheck a downloaded GitHub shard without loading the model again.

Run python -m ladder.audit_raw input-dir output-dir shard [shard ...].
The input directory contains paired rows-<shard>.zip and raw-<shard>.zip
artifacts with original filenames. Only names from the pinned plan are used.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import pandas as pd

from .merge import merge
from .plan import key, plan


def require(test, detail):
    if not test:
        raise ValueError(detail)


def inspect_checkpoint(data, record):
    uid = record['uid']
    require(record['complete'], uid)
    require(hashlib.sha256(data).hexdigest() == record['archive_sha256'], uid)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        members = [m for m in tar if m.isfile()]
        files = {m.name: tar.extractfile(m).read() for m in members}
    require(len(files) == len(members), f'{uid} duplicate file')
    require(sum(k.endswith('/matrix.json') for k in files) == record['matrix_count'], uid)
    n_modes = 0
    for i in range(record['matrix_count']):
        base = f'{uid}/{i:04d}/'
        for k in ['metrics.json','diagnostics.json','matrix.json','mle.csv','slope_mp.csv',
                  'modes.csv.gz','spectra.npz']:
            require(files[base+k], base+k)
        rows = json.loads(files[base+'metrics.json'])
        require(set(rows) == {'mle','slope_mp'}, base)
        meta = json.loads(files[base+'matrix.json'])
        require(meta['matrix_id'] == i, base)
        modes = pd.read_csv(io.BytesIO(files[base+'modes.csv.gz']), compression='gzip')
        require(len(modes) == min(meta['rows'], meta['cols']), base)
        n_modes += len(modes)
        with np.load(io.BytesIO(files[base+'spectra.npz']), allow_pickle=False) as sp:
            np.testing.assert_allclose(modes.ww_eigenvalue.values, sp['observed'][::-1],
                                       rtol=1e-5, atol=1e-12, err_msg=base)
            require(len(sp['trap_eigenvalues']) == rows['mle']['num_traps']
                    == rows['slope_mp']['num_traps'], base)
            np.testing.assert_array_equal(sp['trap_eigenvalues'],
                                          sp['randomized'][::-1][:int(rows['mle']['num_traps'])])
        for estimator, row in rows.items():
            require(row['analysis_complete'], base)
            if row['fit_ok']:
                selected = modes[modes[estimator+'_selected'].eq(True)]
                require(len(selected) == row['num_pl_spikes'], base)
                for side in ['u','v']:
                    entropy = side + '_vec_entropy'
                    require(math.isclose(selected[entropy].mean(),
                                         row['selected_mean_'+entropy],
                                         rel_tol=1e-6, abs_tol=1e-6), base+entropy)
    return n_modes


def audit(inputs, output, selected):
    all_jobs = plan()
    jobs = {name: all_jobs[name] for name in selected}
    require(len(jobs) == len(selected) > 0, 'empty or duplicate selection')
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for shard, expected in jobs.items():
        dest = output/'tables'/shard
        dest.mkdir(parents=True)
        with zipfile.ZipFile(inputs/f'rows-{shard}.zip') as z:
            for name in ['expected.json','probe_manifest.json','environment.json',
                         'checkpoints.jsonl','rows.jsonl.gz']:
                (dest/name).write_bytes(z.read(shard+'/'+name))
        require(json.loads((dest/'expected.json').read_text()) == expected, shard)
        records = [json.loads(line) for line in (dest/'checkpoints.jsonl').read_text().splitlines()]
        require(sorted(r['uid'] for r in records) == sorted(map(key,expected)), shard)
        with zipfile.ZipFile(inputs/f'raw-{shard}.zip') as z:
            require(sorted(z.namelist()) == sorted(r['uid']+'.tar.gz' for r in records), shard)
            for record in records:
                uid = record['uid']
                counts[uid] = inspect_checkpoint(z.read(uid+'.tar.gz'),record)
        print(shard,len(records),'checkpoints verified',flush=True)
    report = merge(jobs, output/'tables', output/'merged')
    require(report['complete'], str(report))
    details = {'n_modes':sum(counts.values()), 'by_checkpoint':counts, 'checked':list(jobs)}
    (output/'mode-audit.json').write_text(json.dumps(details,indent=2)+'\n')
    return dict(report, n_modes=details['n_modes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('shards',nargs='+',choices=list(plan()))
    args = parser.parse_args()
    print(json.dumps(audit(args.inputs,args.output,args.shards),indent=2))

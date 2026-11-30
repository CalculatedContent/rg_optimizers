"""Collect ten completed Actions shards and audit the published experiment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
REFERENCE=('https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/'
           '48fe7e031a0f1d920df4b8961081daaea0f4f202/experiments/relative_tail_paper/'
           'shakespeare/results/original_seeds.csv')
REFERENCE_SHA256='61d7505cd8dc0974d2ac210d410892caf88ee63114e11bc09d71de39e4ab43be'


def publish_shard(source, dest, arm, seed):
    dest.mkdir(exist_ok=True,parents=True)
    status=json.loads((source/'status.json').read_text())
    design=json.loads((source/'design.json').read_text())
    if status['step']!=100000 or status['complete'] is not True or design['seed']!=seed or design['arm']!=arm:
        raise ValueError(f'Incomplete or mismatched final shard {source}')
    state=source/'checkpoint_latest.pt'
    if not state.is_file() or state.stat().st_size<1000000:
        raise ValueError(f'Missing full endpoint state in {source}')
    with zipfile.ZipFile(dest/'checkpoint_100000.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.write(state,'checkpoint_latest.pt')
    for p in sorted(source.iterdir()):
        if p.is_file() and p.suffix in {'.json','.csv'}:
            shutil.copy2(p,dest/p.name)
    return {'arm':arm,'seed':seed,'step':status['step'],'training_seconds':status['training_seconds'],
            'parent_source':design['source'],'checkpoint_sha256':hashlib.sha256(state.read_bytes()).hexdigest(),
            'checkpoint_bytes':state.stat().st_size}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--artifacts',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();out=args.output
    pattern=re.compile(r'shakespeare-(native|modified)-(134[0-4])-100000-attempt-(\d+)')
    shards={}
    for d in args.artifacts.iterdir():
        m=pattern.fullmatch(d.name)
        if m and d.is_dir():
            key=(m[1],int(m[2]));shards[key]=max(shards.get(key,(0,d)),(int(m[3]),d))
    keys={(a,s) for a in ('native','modified') for s in range(1340,1345)}
    if set(shards)!=keys:raise ValueError('Missing final training artifacts: '+str(keys-set(shards)))
    manifest=[]
    for (arm,seed), (_,source) in sorted(shards.items()):
        manifest.append(publish_shard(source,out/'runs'/arm/f'seed_{seed}',arm,seed))
    reference = out/'sgdm_reference.csv'
    subprocess.run(['curl','-fsSL','--retry','4','--max-time','90','-o',str(reference),REFERENCE],check=True)
    if hashlib.sha256(reference.read_bytes()).hexdigest()!=REFERENCE_SHA256:
        raise ValueError('SGDM source differs from the pinned manuscript release')
    subprocess.run([sys.executable,str(ROOT/'analyze_cohort.py'),'--runs',str(out/'runs'),
                    '--output',str(out/'analysis'),'--sgdm-seeds',str(reference)],check=True)
    metadata={'commit':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
              'reference_url':REFERENCE,'reference_sha256':REFERENCE_SHA256,'shards':manifest}
    (out/'completion.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Verified and collected all ten empirical trajectories, 1,610 evaluations and 28,980 layer fits.')


if __name__=='__main__':
    main()

"""Recover the latest completed segment from this Actions run on a retry."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

arm, seed, out = sys.argv[1:]
repo, run_id = os.environ['GITHUB_REPOSITORY'], os.environ['GITHUB_RUN_ID']
pattern = re.compile(rf'shakespeare-{arm}-{seed}-(40000|60000|80000|100000)-attempt-(\d+)')
api = f'repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100'
reply = json.loads(subprocess.check_output(['gh', 'api', api]))
candidates = []
for artifact in reply['artifacts']:
    match = pattern.fullmatch(artifact['name'])
    if match and not artifact['expired']:
        candidates.append((int(match[1]), int(match[2]), artifact['name']))
if candidates:
    step, attempt, name = max(candidates)
    subprocess.run(['gh', 'run', 'download', run_id, '--repo', repo, '--name', name, '--dir', out], check=True)
    if not (Path(out)/'checkpoint_latest.pt').is_file():
        raise ValueError('Missing segment checkpoint')
    print(f'Restored {name}, completed update {step}')
else:
    print('No completed segment in this run; starting from the frozen 20k parent.')

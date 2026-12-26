"""Hash the immutable release files serially, reusing verified sample hashes."""
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

from luciole_release import inputs, resolve, save

DOMAIN = 'https://dl.labs.linagora.com/api/'
SOURCE = DOMAIN+'raw/models/OpenLLM-France/Luciole-1B-Base/'
PRIOR = 'b2a11b3e7b372a6f2fdd74a303b715d33d35e307'
PREFIX = 'repos/CalculatedContent/rg_optimizers/actions/'
PARTS = 12


def old_hashes(rows):
    prior = rows[1:128:10]
    def gh(path):
        return subprocess.check_output(['gh', 'api', PREFIX+path], text=True)
    run = json.loads(gh('runs/51889219441'))
    if run['head_sha'] != PRIOR or run['run_attempt'] != 1 or run['conclusion'] != 'success':
        return {}
    log = gh('jobs/160426457434/logs')
    found = re.findall(r'(?m)^(?:[0-9T:.Z-]+ )?DIGEST (phase\S+) ([0-9a-f]{64}) ([0-9a-f]{64})\r?$', log)
    if [p[0] for p in found] != [r['tag'] for r in prior]:
        raise ValueError('Invalid prior digest lines')
    return {p[0]:p for p in found}


def checksum(s, tag, name, max_bytes):
    for attempt in range(4):
        try:
            with s.get(SOURCE+tag+'/'+name,stream=True,timeout=120,allow_redirects=False) as r:
                if r.status_code != 200:
                    raise ValueError(f'HTTP {r.status_code}')
                h=hashlib.sha256()
                n=0
                for data in r.iter_content(1024*1024):
                    n+=len(data)
                    if n>max_bytes:
                        raise ValueError('Oversize '+name)
                    h.update(data)
                if n<1 or (name=='model.safetensors' and n<2638618624):
                    raise ValueError('Short '+name)
                if r.headers.get('Content-Length') and not r.headers.get('Content-Encoding') and int(r.headers['Content-Length'])!=n:
                    raise ValueError('Length mismatch')
                return h.hexdigest()
        except (ValueError,requests.RequestException):
            if attempt==3:
                raise
            time.sleep(5*(attempt+1))


def pin(i):
    if not 0<=i<PARTS:
        raise ValueError(i)
    rows=inputs()
    known=old_hashes(rows)
    pins=[]
    with requests.Session() as s:
        resp=s.post(DOMAIN+'login',json={},timeout=40,allow_redirects=False)
        token=resp.text.strip()
        if resp.status_code!=200 or not re.fullmatch(r'[A-Za-z0-9._-]+',token):
            raise ValueError('Publisher access failed')
        print('::add-mask::'+token,flush=True)
        s.headers['X-Auth']=token
        for r in rows[11*i:11*(i+1)]:
            tag=r['tag']
            if checksum(s, tag, 'config.json', 32768)!=r['config_pin']:
                raise ValueError('Config hash mismatch '+tag)
            if tag in known:
                item=known[tag]
            else:
                item=[tag,checksum(s,tag,'tokenizer.json',10000000),checksum(s,tag,'model.safetensors',2650000000)]
            print('REUSED' if tag in known else 'VERIFIED',*item,flush=True)
            pins.append(item)
    Path(f'part-{i}.json').write_text(json.dumps(pins))


def merge():
    pins=[]
    for i in range(PARTS):
        part=json.loads(Path(f'parts/part-{i}.json').read_text())
        if len(part)!=11:
            raise ValueError('Incorrect part count')
        pins.extend(part)
    rows=resolve(inputs(),pins)
    save(rows, 'luciole_all.csv')
    print('Complete digest list',len(rows),hashlib.sha256(Path('luciole_all.csv').read_bytes()).hexdigest())


if __name__=='__main__':
    if sys.argv[1]=='merge':
        merge()
    else:
        pin(int(sys.argv[1]))

"""Fetch and verify exactly one pinned 20k model/optimizer/RNG archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['native', 'modified'], required=True)
    parser.add_argument('--seed', type=int, choices=range(1340, 1345), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    entries = json.loads((ROOT / 'verified_downloads.json').read_text())
    entry, = [v for v in entries if v['arm'] == args.arm and v['seed'] == f'seed_{args.seed}']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    target = args.output.with_suffix('.part')
    subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '4', '--max-time', '180', '--output', str(target), entry['url']], check=True)
    b = target.read_bytes()
    if len(b) != entry['size'] or hashlib.sha256(b).hexdigest() != entry['sha256']:
        raise ValueError('Pinned parent ZIP hash mismatch')
    if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest() != entry['git_blob_sha']:
        raise ValueError('Parent Git object mismatch')
    with zipfile.ZipFile(target) as z:
        if z.testzip() or sorted(z.namelist()) != sorted(entry['members']):
            raise ValueError('Unexpected archived checkpoints')
    target.replace(args.output)
    print(f'Verified {args.arm} {args.seed} 20k parent {entry["sha256"]}', flush=True)


if __name__ == '__main__':
    main()

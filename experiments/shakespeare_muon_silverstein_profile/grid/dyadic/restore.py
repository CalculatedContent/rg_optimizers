"""Restore extra.json from the 1,376-record manifest and lossless XZ chunks.

Anywhere: python path/to/dyadic/restore.py [--output /new/path/extra.json].
To rebuild the input chunks from the original extra.json, use --pack.
The archive concatenates IEEE 754 little-endian doubles in CSV row order,
groups each of the eight byte positions for compression, then compresses
and splits the resulting single XZ stream into pieces of at most 450,000 bytes.
All per-spectrum SHA-256 digests are verified before writing any output.
Only the Python standard library is needed.
"""
import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path
import struct
import tempfile

HERE = Path(__file__).resolve().parent
PARTS = HERE / 'inputs'
LIMIT = 450_000
NAME = 'extra.f64.xz.'
SOURCE = HERE / 'extra.json'


def manifest():
    with (HERE / 'extra.csv').open(newline='') as f:
        rows = [(r['label'], int(r['m']), r['digest']) for r in csv.DictReader(f)]
    if len(rows) != 1376 or len(set(r[0] for r in rows)) != len(rows):
        raise ValueError('Unexpected or duplicated manifest entries')
    return rows


def verify(label, block, digest):
    if hashlib.sha256(block).hexdigest() != digest:
        raise ValueError(f'Wrong spectrum digest for {label}')


def pack(rows):
    spectra = json.loads(SOURCE.read_text())
    if set(spectra) != {label for label, _, _ in rows}:
        raise ValueError('Spectrum labels differ from manifest')
    raw = bytearray()
    for label, n, digest in rows:
        block = struct.pack(f'<{n}d', *spectra[label])
        verify(label, block, digest)
        raw.extend(block)
    compressed = lzma.compress(b''.join(raw[i::8] for i in range(8)), preset=3)
    PARTS.mkdir(exist_ok=True)
    pieces = [compressed[i:i+LIMIT] for i in range(0, len(compressed), LIMIT)]
    for i, piece in enumerate(pieces):
        (PARTS / f'{NAME}{i:03d}').write_bytes(piece)
    print(f'Wrote {len(pieces)} parts, {len(compressed):,} compressed bytes')


def restore(rows, output):
    chunks = sorted(PARTS.glob(NAME+'*'))
    if not chunks or any(p.name != f'{NAME}{i:03d}' or p.stat().st_size > LIMIT
                         for i, p in enumerate(chunks)):
        raise ValueError('Missing or invalid XZ parts')
    data = lzma.decompress(b''.join(p.read_bytes() for p in chunks))
    count = sum(n for _, n, _ in rows)
    if len(data) != count * 8:
        raise ValueError('Archive size differs from manifest')
    raw = bytearray(len(data))
    for i in range(8):
        raw[i::8] = data[i*count:(i+1)*count]
    spectra = {}
    offset = 0
    for label, n, digest in rows:
        block = raw[offset:offset+8*n]
        verify(label, block, digest)
        spectra[label] = struct.unpack(f'<{n}d', block)
        offset += len(block)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as f:
        json.dump(spectra,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    Path(f.name).replace(output)
    print(f'Verified {len(spectra):,} spectra ({count:,} eigenvalues) → {output}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument('--pack', action='store_true')
    options.add_argument('--output', type=Path, default=SOURCE)
    args = cli.parse_args()
    if args.pack:
        pack(manifest())
    else:
        restore(manifest(), args.output)

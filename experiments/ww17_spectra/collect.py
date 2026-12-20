"""Check shard coverage and spectrum hashes, then compute per-model summaries."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import zipfile

import numpy as np


def table(path, items):
    fields = list(dict.fromkeys(k for r in items for k in r))
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def collect(root):
    manifest = json.loads((root / 'models.lock.json').read_text())
    combined, summary, report = [], [], []
    for key, meta in manifest.items():
        seen, done, issues, rows = set(), set(), [], []
        if 'error' in meta:
            issues.append(meta["error"])
        for group in sorted((root / "shards").glob(key + "-[0-9][0-9]")):
            if not (group / 'complete.json').exists():
                issues.append('unfinished ' + group.name)
                continue
            sig = json.loads((group / 'complete.json').read_text())
            files = set(sig["files"])
            if done & files or not files <= set(meta['files']) or sig['key'] != key:
                raise RuntimeError(f"duplicate or unexpected shards in {group}")
            with (group / 'fits.csv').open() as f:
                batch = list(csv.DictReader(f))
            if len(batch) != sig['n'] or {r['file'] for r in batch} != files:
                raise RuntimeError(f"coverage error in {group}")
            with np.load(group / 'spectra.npz', allow_pickle=False) as z:
                if len(z.files) != len(batch):
                    raise RuntimeError(f"spectrum count mismatch in {group}")
                for r in batch:
                    if (r['matrix'] in seen or r['revision'] != meta['sha'] or
                            r['group'] != group.name or r['repo'] != meta['repo']):
                        raise RuntimeError(f"duplicate or inconsistent matrix in {group}")
                    seen.add(r['matrix'])
                    x = z[r["spectrum"]]
                    if (x.shape != (min(int(r["rows"]),int(r["cols"])),) or
                            not np.all(np.isfinite(x)) or np.any(np.diff(x)<0) or x[0]<0 or
                            hashlib.sha256(x.tobytes()).hexdigest() != r['spectrum_sha256']):
                        raise RuntimeError("spectrum failed integrity check: " + r['matrix'])
            rows.extend(batch)
            done |= files
        for role in (["Q","KV_A","KV_B"] if key in ("moonlight","moon-instruct") else ["Q","K"]):
            if not any(r["role"]==role for r in rows):
                issues.append("missing " + role)
        for method in ('ww', 'slope'):
            if not any(r[method+'_status']=='ok' for r in rows):
                issues.append("no successful " + method + " estimates")
        if done != set(meta.get('files', [])):
            issues.append('missing shards')
        report.append(dict(key=key, files=len(done), expected=len(meta.get('files', [])),
                           matrices=len(rows), issues=' | '.join(issues)))
        combined.extend(rows)
        for role in ["all", *sorted({r['role'] for r in rows})]:
            sel = [r for r in rows if role == 'all' or r['role']==role]
            paired = [r for r in sel if r['paired']=='True']
            rec = dict(key=key, role=role, matrices=len(sel), paired=len(paired),
                       complete=not issues)
            for method in ['ww','slope']:
                rec[method+'_ok'] = sum(r[method+'_status']=='ok' for r in sel)
                a = [float(r[method+'_alpha']) for r in paired]
                if a:
                    rec[method+'_mean'] = mean(a)
                    rec[method+'_sd'] = stdev(a) if len(a)>1 else None
                    rec[method+'_distance_to_two'] = mean(abs(v-2) for v in a)
            summary.append(rec)
    table(root / 'coverage.csv', report)
    table(root / 'matrices.csv', combined)
    table(root / 'summary.csv', summary)
    lines = ['# WeightWatcher results', '',
             'Means use the same eligible matrices for WWFit and Slope MP. SD is the sample standard deviation over these matrices. The last two columns count all finite, converged estimates before screening.', '',
             '|Model|Role|Paired / total|WWFit α ± SD|Slope MP α ± SD|WWFit OK|Slope MP OK|',
             '|---|---|---:|---:|---:|---:|---:|']
    for s in summary:
        if s['role'] not in ('all','K','Q','KV_A','KV_B'):
            continue
        def fmt(method):
            if not s['paired']:
                return '—'
            val = f"{s[method+'_mean']:.3f}"
            return val if s['paired']==1 else val + f" ± {s[method+'_sd']:.3f}"
        mark = '' if s['complete'] else ' (partial)'
        lines.append(f"|{s['key']}{mark}|{s['role']}|{s['paired']} / {s['matrices']}|"
                     f"{fmt('ww')}|{fmt('slope')}|{s['ww_ok']}|{s['slope_ok']}|")
    lines.extend(['', 'See coverage.csv for missing shards. Matrix roles and shapes vary across models. Use the per-role rows for comparisons. Each NPZ archive is under shards/<group>/spectra.npz and the spectrum column in matrices.csv selects the array.', ''])
    (root / 'README.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    if any(r['issues'] for r in report):
        print(report)
        raise SystemExit("Incomplete study. Retain partial outputs and rerun failed jobs.")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))

from pathlib import Path
import csv,hashlib
out=Path('bundle')
records=list(csv.DictReader(open(out/'inventory.csv')))
eligible=[row for row in records if row['eligible']=='True']
with (out/'README.md').open('w') as f:
    count=sum(int(row['verified']) for row in records)
    planned=sum(int(row['submitted']) for row in records)
    f.write(f"""# Pretraining checkpoint results

The audit verified **{count} of {planned} checkpoints**. Across {len(records)} training runs, **{len(eligible)}** have at least five comparable, distinct checkpoints. The inventory flags short controls and language-transfer runs. See [the protocol](../README.md) before interpreting trends.

- [Coverage by run](inventory.csv) and [loss and perplexity by checkpoint](checkpoints.csv)
- [K, Q, K+Q and whole-block means](means.csv.gz) and [per-matrix estimates](matrix_fits.csv.gz)
- [Within-run rank correlations](correlations.csv)
- [Missing records](missing.csv) and [diagnostics](failures.csv)
- [Raw records](measurements.zip), [artifact digests](provenance.json) and [file checksums](SHA256SUMS)
""")
with (out/'SHA256SUMS').open('w') as f:
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS':print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name,sep='  ',file=f)

"""Split the native metrics export into Git-friendly gzip tables preserving CSV bytes."""
from pathlib import Path
import gzip,hashlib,csv
folder=Path('native')
folder.mkdir(exist_ok=True)
with gzip.open('gollem_metrics.csv.gz','rb') as f:
    head=f.readline()
    data=f.readlines()
assert len(data)==39414
assert all(b'\n' not in b[:-1] for b in data)
groups=[]
for line in data:
    idx=int(line.split(b',',1)[0])
    g=(idx-247)//24
    if g>=len(groups):groups.append([])
    groups[g].append(line)
rows=[]
full=hashlib.sha256(head)
for i,g in enumerate(groups):
    start=int(g[0].split(b',',1)[0]);end=int(g[-1].split(b',',1)[0])
    filename=folder/f'gollem_metrics_{start}_{end}.csv.gz'
    raw=head+b''.join(g)
    body=gzip.compress(raw,compresslevel=6,mtime=0)
    assert len(body)<6_000_000,(filename,len(body))
    filename.write_bytes(body)
    check=gzip.decompress(filename.read_bytes())
    assert raw==check
    full.update(check[len(head):])
    rows.append([filename.as_posix(),start,end,len(g),len(body),hashlib.sha256(body).hexdigest()])
assert full.hexdigest()==hashlib.sha256(gzip.decompress(Path('gollem_metrics.csv.gz').read_bytes())).hexdigest()
with open('native_manifest.csv','w') as fd:
    w=csv.writer(fd);w.writerow(['path','first_index','last_index','rows','bytes','sha256']);w.writerows(rows)
print('CSV SHA256', full.hexdigest())
print('rows',sum(row[3] for row in rows))

import csv,hashlib,shutil,zipfile
from pathlib import Path
def runs():
    paths=Path('archive')
    paths.mkdir(exist_ok=True)
    with open('workflow_records.csv') as source,open('runs.csv','w') as out:
        data=csv.DictReader(source);w=csv.DictWriter(out,fieldnames=data.fieldnames+['archive','bytes','sha256'])
        w.writeheader()
        for r in data:
            name=r['artifact_group']
            p=Path('survey.zip') if name=='survey' else Path('raw',name+'.zip')
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None and not any(n.endswith('.error.txt') for n in z.namelist())
            w.writerow(r|dict(archive='archive/'+p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
if __name__=='__main__':runs()

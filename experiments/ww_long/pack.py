"""Create a portable study archive and compact data for the experiment branch."""
import gzip,shutil,sys,zipfile
from pathlib import Path
import pandas as pd

def full(base,dest):
    base=Path(base);dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    tables=sorted(base.glob('*.csv'))
    plots=list(base.glob('*.png'))+list(base.glob('*.pdf'))
    for p in tables+[base/'matrix_fits.csv.gz']+plots:
        if p.suffix!='.csv' or p.stat().st_size<=90000:
            shutil.copyfile(p,dest/p.name)
        else:
            (dest/(p.name+'.gz')).write_bytes(gzip.compress(p.read_bytes(),mtime=0))
    with zipfile.ZipFile(base/'Long_training_data.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for path in tables+plots:
            z.write(path,'results/'+path.name)
        z.writestr("results/matrix_fits.csv",gzip.decompress((base/'matrix_fits.csv.gz').read_bytes()))
        for path in list(Path('.').glob('*.py'))+list(map(Path,['requirements.txt','analysis-requirements.txt','plan.csv','repos.json','README.md','runs.csv','workflow_records.csv'])):
            z.write(path,path.name)
        for n in pd.read_csv('runs.csv').artifact_group:
            p=Path('survey.zip') if n=='survey' else Path('raw',n+'.zip')
            z.write(p,'archive/'+p.name)
    with zipfile.ZipFile(base/'Long_training_data.zip') as f:
        assert f.testzip() is None
        assert len(pd.read_csv(f.open('results/checkpoints.csv')))==len(pd.read_csv('plan.csv'))
        print(len(f.namelist()),'verified archive members')

if __name__=='__main__':full(*sys.argv[1:3])

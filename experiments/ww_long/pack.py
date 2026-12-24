"""Compact, verified contents for repository storage."""
import gzip,shutil,sys,zipfile
from pathlib import Path
import pandas as pd

def datasets(source,dest):
    base=Path(source)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    for p in base.glob('*.csv*'):
        if p.name.endswith('.gz') or p.stat().st_size <= 90000:
            shutil.copyfile(p,dest/p.name)
        else:
            (dest/(p.name+'.gz')).write_bytes(gzip.compress(p.read_bytes(),mtime=0))

def full(base,dest):
    base=Path(base);dest=Path(dest)
    datasets(base,dest)
    with zipfile.ZipFile(base/'Long_training_data.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for path in list(base.glob('*.csv'))+[Path('plan.csv'),Path('README.md'),Path('runs.csv')]:
            z.write(path,path.name)
        z.writestr("matrix_fits.csv",gzip.decompress((base/'matrix_fits.csv.gz').read_bytes()))
        for path in list(Path('.').glob('*.py'))+[Path('requirements.txt'),Path('analysis-requirements.txt')]:
            z.write(path,'code/'+path.name)
    with zipfile.ZipFile(base/'Long_training_data.zip') as f:
        assert f.testzip() is None
        assert len(pd.read_csv(f.open('checkpoints.csv')))==len(pd.read_csv('plan.csv'))
    shutil.copyfile(base/'Long_training_plots.pdf',dest/'Long_training_plots.pdf')
    shutil.copyfile(base/'Long_training_summary.png',dest/'Long_training_summary.png')

if __name__=='__main__':
    full(*sys.argv[1:3])

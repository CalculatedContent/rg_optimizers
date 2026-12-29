"""Split large compressed count tables into ordinary CSV.gz files for review on GitHub."""
import gzip, io
from pathlib import Path
import csv
HERE=Path(__file__).resolve().parent
def encode(rows):
    f=io.StringIO(newline='')
    w=csv.writer(f,lineterminator='\n')
    w.writerows(rows)
    return gzip.compress(f.getvalue().encode('utf8'),mtime=0)
for method in ['log_sqrt2','log_2','log_4']:
    src=HERE/f'bins_{method}.csv.gz'
    if not src.exists(): continue
    for path in HERE.glob(f'bins_{method}_part*.csv.gz'):path.unlink()
    if src.stat().st_size>425000:
        with gzip.open(src,'rt') as f:
            header,*rows=csv.reader(f)
        parts=[rows]
        while any(len(encode([header,*chunk]))>425000 for chunk in parts):
            split=[]
            for chunk in parts:
                i=len(chunk)//2
                while chunk[i][0]==chunk[i-1][0]:i+=1
                split.extend((chunk[:i],chunk[i:]))
            parts=split
        assert [row for chunk in parts for row in chunk]==rows
        for i,chunk in enumerate(parts):
            (HERE/f'bins_{method}_part{i+1}.csv.gz').write_bytes(encode([header,*chunk]))
        print('Split',src,len(parts),'parts')
        src.unlink()

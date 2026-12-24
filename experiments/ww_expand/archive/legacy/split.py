"""Split the normalized earlier inputs at checkpoint boundaries for reuse in Git."""
from pathlib import Path
import gzip,csv,sys
def op(j,header):
    f=gzip.open('legacy-%02d.csv.gz'%j,'wb',compresslevel=5)
    f.write(header)
    return f
with gzip.open(sys.argv[1],'rb') as f:
    head=next(f);j=0;last='';w=op(j,head)
    for line in f:
        uid=line.split(b',',5)[4]
        if w.tell()>15500000 and uid!=last:
            w.close();j+=1;w=op(j,head)
        w.write(line)
        last=uid
    w.close()

"""Runner-only bootstrap artifact validation and original full-run reference."""
from pathlib import Path
import csv,sys
import pandas as pd
from collections import Counter
root=Path(sys.argv[1])
rows=pd.read_csv(root/'vgg_sensitivity.csv')
assert len(rows)==72 and rows.id.nunique()==24
assert rows.requested.eq(2520).all()
assert not rows.duplicated(['id','method','statistic']).any()
print('VGG reference verified',len(rows),'rows,',24*2520,'shared draws')

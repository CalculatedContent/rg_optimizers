"""Report average metrics without pooling the repeated examples across seeds."""
import pandas as pd
s=pd.read_csv('mnist/results/spectra.csv')
m=pd.read_csv('mnist/results/metrics.csv')
assert len(s)==60 and len(m)==1350
s['abs_gap']=s.gap_ww.abs()
s['exact_gap']=s.gap_ww==0
s.groupby(['lr','layer'])['epoch alpha_ww a4 curve k_ww k_erg k_fixed k5 gap_ww abs_gap exact_gap offset_ww energy_ww'.split()].mean().to_csv('mnist/layers.csv')
d=m.groupby(['lr','split','case'])['r1 r2 n baseline_correct correct accuracy delta_pp lost gained changed ce delta_ce exact_accuracy exact_labels'.split()].mean()
d.to_csv('mnist/truncation.csv')
print(d.loc[(.32,'test','WW')])

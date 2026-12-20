"""Summarize descriptive comparisons stratified by Slope MP's fitted overlap."""
import pandas as pd
from pathlib import Path
OUT=Path(__file__).resolve().parent/'results'
def groups(df):
    paired=df[df.paired]
    for key in ['all',*df.key.unique()]:
        d=paired if key=='all' else paired[paired.key==key]
        for tag,s in [('all',d),('overlap',d[d.slope_overlap.eq(True)]),
                      ('separated',d[d.slope_overlap.eq(False)])]:
            sub=s[s.common_n.ge(10)]
            assert not (sub.slope_common_log_rmse==sub.ww_common_log_rmse).any()
            row=dict(model=key,group=tag,paired=len(s),at_bound=s.slope_at_bound.eq(True).sum(),
                     ww_within_0p2=s.ww_alpha.between(1.8,2.2).sum(),
                     slope_within_0p2=s.slope_alpha.between(1.8,2.2).sum(),
                     slope_closer_to_2=(abs(s.slope_alpha-2)<abs(s.ww_alpha-2)).sum(),
                     scored=len(sub),ww_sets_cutoff=(sub.ww_cutoff>=sub.slope_cutoff).sum())
            for metric in ['log_rmse','ks','ad']:
                u=sub['ww_common_'+metric]-sub['slope_common_'+metric]
                row['slope_lower_'+metric]=(u>0).sum()
                row['median_ww_minus_slope_'+metric]=u.median()
            yield row
if __name__=='__main__':
    df=pd.read_csv(OUT/'fits.csv',float_precision='round_trip')
    summary=pd.DataFrame(groups(df))
    summary.to_csv(OUT/'contrast.csv',index=False)
    print(summary.iloc[:,:11].to_string(index=False))

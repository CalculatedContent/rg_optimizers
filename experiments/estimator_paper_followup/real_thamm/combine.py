"""Combine completed primary and supplemental reports without double counting."""
from pathlib import Path
import sys,tempfile
import pandas as pd
from report import main, require, METHODS
from run import METRICS

def combine(primary,extra,out):
    def read(path):
        df=pd.read_csv(path, dtype={"id":str})
        require(not df.duplicated(["id","method"]).any(),"duplicate matrix/method")
        require(df.groupby("id").method.apply(lambda s:set(s)==set(METHODS)).all(),"incomplete method coverage")
        return df
    a,b=read(primary),read(extra)
    require(a.id.nunique()==852,"expected complete primary matrix file")
    require(b.selection.eq("verified_replay").all() and b.group.eq("SETOL").all(),"invalid supplement")
    require(b.value.eq(b.best_test_accuracy).all() and b.step.eq(b.best_test_epoch).all(),"invalid peak")
    require(set(b.id)<=set(a.loc[a.selection.eq("fallback_final"),"id"]),"supplement duplicates peak or introduces unknown matrix")
    c=pd.concat([a[~a.id.isin(b.id)],b],ignore_index=True)
    fields=list(pd.read_csv(Path(__file__).with_name("manifest.csv"),nrows=0))
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        c[fields].drop_duplicates().to_csv(d/"manifest.csv",index=False)
        c[METRICS].to_csv(d/"metrics.csv",index=False)
        main(d/"manifest.csv",d,out)

if __name__=="__main__":
    combine(*map(Path,sys.argv[1:]))

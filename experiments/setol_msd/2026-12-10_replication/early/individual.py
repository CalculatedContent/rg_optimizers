from early import *
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as pool: rows=pool.starmap(run,[(s,True) for s in range(1340,1345)])
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(HERE/'individual.csv',index=False)
    print(df[df.rule=='WW'][['seed','group','different_top1','delta_ce','delta_pp']].to_string(index=False))

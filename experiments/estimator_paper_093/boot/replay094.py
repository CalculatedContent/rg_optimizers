"""Refit only the sample-level methods on the archived MLE null."""
from runner import *
import runner

def test_shard(index):
    rows, arrays = load()
    assert 0 <= index < 24
    keys=sorted(rows, key=lambda k: (-rows[k]['m'],k))[index::24]
    out=Path("fresh")
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for batch,ids in enumerate([keys[j:j+6] for j in range(0,len(keys),6)]):
            obs=[]
            tasks=[]
            for key in ids:
                r,x=rows[key],arrays[key]
                shape=r["m"],r["n"]
                names=HISTORICAL + (("WWFit",) if r["group"]=="Wiki" else ())
                o=[dict(fit(x,shape,name,True),id=key,group=r["group"],seed=r["seed"],
                        m=r["m"],n=r["n"],input_sha256=r["sha256"]) for name in names]
                assert o[0]["status"]=="ok"
                obs.extend(o)
                tasks.extend(batches(r,x,o,0,360))
            path=out/f"samples-{index:02d}-{batch:02d}.csv.gz"
            run_blocks(pool,tasks,path)
            d=summary(pd.DataFrame(obs),csvread(path))
            csvwrite(out/f"paired-{index:02d}-{batch:02d}.csv",d)
            print("paired",d.groupby(["method","decision"]).size().to_dict())
        i=sorted(k for k in rows if rows[k]["group"]=="VGG")[index//2]
        trimmed=bool(index%2)
        x=arrays[i][:-1] if trimmed else arrays[i]
        r=dict(rows[i],id=i+("_trimmed" if trimmed else "_full"))
        obs=[dict(fit(x,(len(x),r["n"]),name,True,True),id=r["id"],seed=1) for name in HISTORICAL]
        assert all(v["status"]=="ok" for v in obs)
        target=out/f"vgg-seeds-{index:02d}.csv.gz"
        run_blocks(pool,batches(r,x,obs,0,360,True),target)
        df=pd.DataFrame(obs)
        sims=csvread(target)
        native=summary(df,sims,"native_ks",2520)
        endpoint=summary(df,sims,"xmax_ks",2520)
        full=pd.concat([native,endpoint[endpoint.method=="Slope_MP"]],ignore_index=True)
        csvwrite(out/f"sensitivity-{index:02d}.csv",full)
        print(full[["id","method","statistic","valid","exceed","decision"]].to_string(index=False))

def combine(root):
    root=Path(root)
    for name,count in [('paired',1815),('sensitivity',72)]:
        d=pd.concat([csvread(p) for p in sorted(root.rglob(name+'-*.csv'))],ignore_index=True)
        assert len(d)==count,(name,len(d))
        if name=='paired':
            assert d.id.nunique()==884 and not d.duplicated(['id','method']).any()
            assert set(d.method)=={'Thamm_MLE','WWFit','Slope_MP'}
            print(d.groupby(['group','method','decision']).size().to_string())
            common=d[d.group!='Wiki']
            print(common.groupby(['method','decision']).size().to_string())
        else:
            assert not d.duplicated(['id','method','statistic']).any()
            print(d[['id','method','statistic','p_lower','p_upper','decision']].to_string(index=False))
        csvwrite(Path("summaries")/(name+'.csv'),d)

if __name__=="__main__":
    if sys.argv[1]=='combine':
        combine(sys.argv[2])
    else:
        test_shard(int(sys.argv[1]))

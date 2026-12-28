"""Run from experiment root after the checkpoint audit, before creating manifests."""
from methods import Inputs, averages, comparisons, combined, controls
from report import build

def main():
    ctx=Inputs()
    z,sensitivity=averages(ctx)
    u,v=comparisons(ctx,z,sensitivity)
    s=combined(ctx,z,u,v)
    z,sensitivity,v=map(ctx.restore,(z,sensitivity,v))
    for key,frame in [('methods_summary',s),('final_releases',z[z.tag=='main'])]:
        frame.to_csv(ctx.out/(key+'.csv'),index=False)
    for key,frame in [('all_averages',z),('within',u),('across',v),('sensitivity',sensitivity)]:
        frame.to_csv(ctx.out/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    agg,effects=controls(ctx,z)
    build(ctx,z,u,s,agg,effects)
    print('AVERAGES',ctx.size,ctx.count,'snapshots',len(z),'estimates',len(ctx.shared),'common saves')

if __name__=='__main__':
    main()

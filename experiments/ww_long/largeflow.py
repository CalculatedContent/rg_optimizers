"""Keep model order while giving each 1B checkpoint a separate worker."""
from pathlib import Path
from makeflow import flow,names

def big():
    f=Path('run.yml')
    jobs=[]
    last=None
    for job,idx,workers in [('first',slice(19,21),8),('long_hubble',slice(21,22),16),('ai2',slice(22,24),8)]:
        flow('large',names[idx],workers)
        header,b=f.read_text().split('  pretraining:\n',1)
        a,collate=b.split('  collate:\n',1)
        section='  '+job+':\n'+('    needs: '+last+'\n' if last else '')
        jobs.append(section+a.replace('name: large checkpoint worker','name: '+job+' checkpoint worker'))
        last=job
    collate=collate.replace('needs: pretraining','needs: [first, long_hubble, ai2]').replace('-eq 16','-eq 48')
    f.write_text(header+''.join(jobs)+'  collate:\n'+collate)
if __name__=='__main__':big()

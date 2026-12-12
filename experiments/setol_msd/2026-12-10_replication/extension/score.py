"""Evaluate a compact checkpoint against Tiny Shakespeare test characters.
Usage: python score.py --model sgdm_1340
"""
import numpy as np, argparse,hashlib,csv
from pathlib import Path
from scipy.special import softmax,ndtr,logsumexp
ROOT=Path(__file__).resolve().parent
def ln(x,w):
    z=x-x.mean(-1,keepdims=True)
    return z*(1/np.sqrt(np.mean(z*z,axis=-1,keepdims=True)+np.float32(1e-5)))*w

def native(test,m):
    """No zero padding. Q and K widths vary, values have width 32, scale stays fixed."""
    logits=[]
    for start in range(0,len(test)-1,64*32):
        end=min(start+64*32,len(test)-1)
        n=(end-start)//64
        for a,b,t in [(start,start+n*64,64),(start+n*64,end,(end-start)%64)]:
            if a>=b:continue
            tok=test[a:b].reshape(-1,t)
            x=m['wte'][tok]+m['wpe'][:t]
            mask=np.tri(t,dtype=bool)
            for j in range(4):
                p=f'h.{j}.'
                z=ln(x,m[p+'ln_1'])
                hs=[]
                for h in range(4):
                    key=p+f'attn.head{h}.'
                    q=z@m[key+'q'].T
                    k=z@m[key+'k'].T
                    s=(q@k.swapaxes(1,2))*np.float32(1/np.sqrt(32))
                    prob=softmax(np.where(mask,s,-np.inf),axis=-1)
                    value=z@m[p+'attn.v'][32*h:32*h+32].T
                    hs.append(prob@value)
                x=x+np.concatenate(hs,axis=-1)@m[p+'attn.c_proj'].T
                g=ln(x,m[p+'ln_2'])@m[p+'mlp.c_fc'].T
                x=x+(g*ndtr(g))@m[p+'mlp.c_proj'].T
            logits.append((ln(x,m['ln_f'])@m['wte'].T).reshape(-1,65))
    return np.concatenate(logits)


def load(name):
    with open(ROOT/'compact.csv') as f:
        rows={x['tag']+'_'+x['seed']:x for x in csv.DictReader(f)}
    r=rows[name]
    p=ROOT/'packed'/(name+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    m=dict(np.load(p,allow_pickle=False))
    assert sum(a.size for a in m.values())==738560
    return m,r

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--model',default='sgdm_1340')
    args=a.parse_args()
    m,r=load(args.model)
    text=(ROOT/'input.txt').read_bytes()
    assert hashlib.sha256(text).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    text=text.decode('utf-8')
    vocab={c:i for i,c in enumerate(sorted(set(text)))}
    test=np.array([vocab[c] for c in text[int(.95*len(text)):]],np.uint8)
    x=native(test,m)
    y=test[1:]
    ce=np.mean(logsumexp(x.astype(float),axis=1)-x[np.arange(len(y)),y])
    print('Test characters',len(y),'correct',int((x.argmax(1)==y).sum()),'CE',ce,'perplexity',np.exp(ce))
    print('Recorded count',r['correct'],'recorded CE',r['ce'])
    assert abs(ce-float(r['ce']))<1e-5
if __name__=='__main__':main()

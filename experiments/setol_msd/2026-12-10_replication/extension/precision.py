"""Check whether the one historical endpoint difference is sensitive to precision."""
from transfer import *
m=load_model(srcpath('long',1341)/'final.npz')
test=corpus()[-1];y=truth(test)
a=forward(test,m);b=forward(test,{k:v.astype(float) for k,v in m.items()})
pa=a.argmax(1);pb=b.argmax(1)
margin=lambda raw: np.diff(np.sort(raw,axis=1)[:,-2:],axis=1).ravel()
ma=margin(a);mb=margin(b)
ids=np.union1d(np.flatnonzero(pa!=pb),np.argsort(ma)[:8])
t=pd.DataFrame(dict(position=ids,truth=y[ids],prediction32=pa[ids],prediction64=pb[ids],margin32=ma[ids],margin64=mb[ids]))
t.to_csv(BASE/'precision.csv',index=False)
print('correct32',sum(pa==y),'correct64',sum(pb==y),'changed',sum(pa!=pb))
print(t.to_string(index=False))

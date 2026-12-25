"""Read saved fold predictions, compare whole samples and study innovations."""
from oil_dynamics import *
x,y,tr,va,ho=data()
a,b=np.zeros_like(y,dtype=float),np.zeros_like(y,dtype=float)
ids=[]
for k in range(3):
    d=np.load(ROOT/'output'/f'fold{k}.npz')
    i=d['ids'];ids.extend(i);a[i]=d['old'];b[i]=d['new']
    print('Fold',k,len(i),abs(a[i]-y[i]).mean(),abs(b[i]-y[i]).mean())
assert sorted(ids)==list(range(len(x)))
old,new=abs(a-y),abs(b-y)
delta=(old-new).mean(1)
rng=np.random.default_rng(42)
means=np.concatenate([rng.choice(delta,(100,len(delta))).mean(1) for _ in range(30)])
print('OOF',old.mean(),new.mean(),delta.mean(),np.quantile(means,[.025,.975]),(delta>0).mean())
c=x[:,:,1].astype(float)
v=x[:,:,4]
m=np.take_along_axis(v,np.maximum.accumulate((v!=0)*np.arange(168),axis=1),axis=1)
g=.73+.21/(1+np.exp(2*c-.5*m))
var=np.zeros_like(g)
for j in range(168):var[:,j]=var[:,j-1]*g[:,j]**2+.4**2
r=y-b;u=r[:,1:]-g[:,73:]*r[:,:-1]
print('Innovation std, lag1 corr, Gaussian reference',u.std(),np.corrcoef(u[:,1:].flat,u[:,:-1].flat)[0,1],np.sqrt(2*var[:,72:]/np.pi).mean())
for d in [old,new]:
    print('MAE by 24h',d.reshape(-1,4,24).mean((0,2)))
    for mode in [-1,1]:
        print('mode',mode,[float(d[(m[:,72:]==mode)&(c[:,72:]>=lo)&(c[:,72:]<hi)].mean()) for lo,hi in [(-100,-1),(-1,0),(0,1),(1,100)]])
for alpha in [0,.05,.1,.25,.5,1]:
    print('V7 weight',alpha,abs(alpha*a+(1-alpha)*b-y).mean())

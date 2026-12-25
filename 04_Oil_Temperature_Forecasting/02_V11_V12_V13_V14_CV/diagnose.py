from base import *
x,y,*_=data()
print('nonfinite',(~np.isfinite(x)).sum(),(~np.isfinite(y)).sum(),'unique',len(np.unique(x.reshape(len(x),-1),axis=0)),np.unique(x[:,0,4]),np.unique(x[:,:,4]))
p=np.empty_like(y,dtype=float)
for k in range(3):
    d=np.load(ROOT/'output'/f'fold{k}.npz')
    p[d['ids']]=d['new']
a,c,d,e,m,f,l,h=inputs(x)
r=y-p;err=abs(r)
g=.73+.21/(1+np.exp(2*c-.5*m))
u=r[:,1:]-g[:,73:]*r[:,:-1]
print('resid',r.mean(),r.std(),np.mean(r**4)/r.std()**4)
print('u',u.mean(),u.std(),np.mean(u**4)/u.std()**4)
print('time',err.mean(0).min(),err.mean(0).max(),np.argmax(err.mean(0))+1)
for j in [a,c,d,e,m,f]:
 print('by feature',[(round(float(err[q].mean()),5),round(float(r[q].mean()),5)) for q in [j[:,72:]<(-1 if j is not m else 0),j[:,72:]>(1 if j is not m else 0)]])
ma=err.mean(1);q=ma>=np.percentile(ma,90)
print('sample',np.quantile(ma,[.5,.9,.99]),'hard/easy',c[q,72:].mean(),c[~q,72:].mean(),(m[q,72:]>0).mean(),(m[~q,72:]>0).mean())
print('compact mae',abs(predict(x,compact())-y).mean())

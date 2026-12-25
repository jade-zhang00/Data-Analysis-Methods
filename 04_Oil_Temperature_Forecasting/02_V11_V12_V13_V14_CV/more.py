from base import *
x,y,*_=data()
m=inputs(x)[4][:,72:];c=x[:,72:,1]
ds=[]
for seed in [2026,42]:
    z=np.load(D/f'trials{seed}.npz')
    b=np.load(D/f'base{seed}.npz')
    r=y-z['V8'];u=abs(r);h=u.mean(1);idx=h>=np.quantile(h,.9)
    print('diagnosis',seed,'gap',b['gap'].mean(0),'sd_fold',b['gap'][:,1].std(ddof=1),'range',b['gap'][:,1].min(),b['gap'][:,1].max(),'p90',np.percentile(h,90),'hard c and m',c[idx].mean(),(m[idx]==1).mean(),c[~idx].mean(),(m[~idx]==1).mean())
    for label,mask in [('weak',c< -1),('strong',c>=1),('high',m>0),('normal',m<0)]:
        print(label,u[mask].mean(),r[mask].mean())
    g=.73+.21/(1+np.exp(2*c[:,1:]-.5*m[:,1:]))
    innov=r[:,1:]-g*r[:,:-1]
    print('innovation',innov.std(),np.corrcoef(innov[:,1:].flat,innov[:,:-1].flat)[0,1])
    print('marginal prediction',h.std(ddof=1)/np.sqrt(3389))
    if (D/f'combo{seed}.npz').exists():
        v=abs(y-np.load(D/f'combo{seed}.npz')['V14'])
        ds.append([(abs(y-z[k])-v).mean(1) for k in ['V11','V12']])
if ds:
    for d in np.mean(ds,axis=0):
        print('V14 paired gain, approximate 95% CI',d.mean(),d.mean()+np.array([-1,1])*1.96*d.std(ddof=1)/np.sqrt(len(d)))

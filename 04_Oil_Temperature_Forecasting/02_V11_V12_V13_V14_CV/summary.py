from base import *
x,y,*_=data()
c=x[:,:,1];v=x[:,:,4];m=np.take_along_axis(v,np.maximum.accumulate((v!=0)*np.arange(168),axis=1),axis=1)
weak=(m[:,72:]==1)&(c[:,72:]<-1);strong=(m[:,72:]==-1)&(c[:,72:]>=1)
def metrics(seed):
    z=np.load(D/f'trials{seed}.npz')
    a={k:z[k] for k in z.files if k!='params'}
    a['V13']=np.load(D/f'tree{seed}.npy')
    if (D/f'combo{seed}.npz').exists():
        z=np.load(D/f'combo{seed}.npz')
        a.update({k:z[k] for k in z.files if k!='params'})
    return a
sets=[metrics(k) for k in [2026,42]]
for k in sets[0]:
    gains=[];fold=[];overall=[];h=[];s=[];q=[];days=[]
    for seed,z in zip([2026,42],sets):
        err=abs(y-z[k]);gain=(abs(y-z['V8'])-err).mean(1)
        overall.append(err.mean());h.append(err[weak].mean());s.append(err[strong].mean())
        q.append(np.quantile(err.mean(1),.9));days.append(err.reshape(-1,4,24).mean((0,2)))
        gains.append(gain);fold.append([gain[ix].mean() for ix in split(seed)])
    diff=np.mean(gains,axis=0)
    rng=np.random.default_rng(22)
    means=np.concatenate([rng.choice(diff,(100,len(diff))).mean(1) for _ in range(30)])
    print(k,'seeds',np.round(overall,8),'avg',round(np.mean(overall),8),'gain',round(diff.mean(),8),'CI',np.round(np.quantile(means,[.025,.975]),8),'wins',np.sum(np.array(fold)>0,axis=1),'weak strong p90',np.round([np.mean(h),np.mean(s),np.mean(q)],7),'days',np.mean(days,0).round(7))

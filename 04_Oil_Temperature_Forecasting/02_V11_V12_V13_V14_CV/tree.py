from base import *
from sklearn.ensemble import HistGradientBoostingRegressor
def run(seed):
    x,y,*_=data()
    folds=split(seed)
    z=np.load(D/f'base{seed}.npz')
    a,c,d,e,m,f,l,h=inputs(x)
    r=np.random.default_rng(seed)
    times=r.integers(1,96,(len(y),8))
    # Causal covariates, no previous target in the predictor.
    feats=np.stack([q[:,72:] for q in [a,c,d,e,m,f,l,h,sm(a,.988),sm(f,.988),sm(c,.9),sm(c,.99),sm(m,.88),sm(d,.9)]],2).astype('f')
    result=np.empty_like(y,dtype=float)
    for k,va in enumerate(folds):
        tr=np.concatenate(folds[:k]+folds[k+1:]);w=z['w'][k]
        g=w[0]+w[1]/(1+np.exp(w[2]*c[:,72:]+w[3]*m[:,72:]+w[4]))
        err=y[tr]-predict(x[tr],w)
        err[:,1:]-=g[tr,1:]*err[:,:-1]
        t=times[tr]
        model=HistGradientBoostingRegressor(max_iter=24,learning_rate=.06,max_leaf_nodes=7,min_samples_leaf=250,l2_regularization=5,early_stopping=False,random_state=seed)
        model.fit(feats[tr[:,None],t].reshape(-1,14),np.take_along_axis(err,t,axis=1).ravel())
        correction=model.predict(feats[va].reshape(-1,14)).reshape(-1,96)
        for j in range(1,96):correction[:,j]+=g[va,j]*correction[:,j-1]
        result[va]=z['p'][va]+correction
        print(k,abs(result[va]-y[va]).mean(),flush=True)
    np.save(D/f'tree{seed}.npy',result)
if __name__=='__main__':run(int(sys.argv[1]))

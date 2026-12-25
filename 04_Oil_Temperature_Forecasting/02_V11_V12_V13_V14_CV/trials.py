from base import *
# Use the same V8 fit within each fold. Apply one damped local update.
def adjust(x,y,ids,w):
    free=np.delete(np.arange(29),[22,26])
    G=np.zeros((4,29,29));B=np.zeros((4,29))
    for j in range(0,len(ids),320):
        rows=ids[j:j+320]
        X=inputs(x[rows]);c,m=X[1],X[4]
        p,J=simulate(X,w,True);err=y[rows]-p
        a=J.reshape(-1,29)
        for q,weight in enumerate([1,1/np.sqrt(err**2+.05),1+((c[:,72:]< -1)&(m[:,72:]>0)).astype(float)]):
            t=a.T if q==0 else a.T*weight.ravel()
            G[q]+=t@a;B[q]+=t@err.ravel()
        g=w[0]+w[1]/(1+np.exp(w[2]*c[:,73:]+w[3]*m[:,73:]+w[4]))
        err[:,1:]-=g*err[:,:-1]
        J[:,1:]-=g[:,:,None]*J[:,:-1]
        err[:,0]*=.5;J[:,0]*=.5
        a=J.reshape(-1,29)
        G[3]+=a.T@a;B[3]+=a.T@err.ravel()
    variants={}
    for key,q in [('V8a',0),('V9',1),('V10',2),('V11',3)]:
        A=G[q]+np.diag(1e-5*G[q].diagonal()+1e-9)
        u=w.copy();u[free]+=np.linalg.solve(A[np.ix_(free,free)],B[q,free])
        variants[key]=u
    # Reduced model: omit small direct linear terms and share opposed lag weights.
    s=w.copy();s[[6,7,21,23]]=0;s[14]=-s[12];s[15]=s[13]
    P=np.eye(29)[:,np.delete(free,[np.where(free==i)[0][0] for i in (6,7,14,15,21,23)])]
    P[14]=-P[12];P[15]=P[13]
    variants['V12']=s+P@np.linalg.solve(P.T@G[0]@P+np.eye(P.shape[1])*1e-6,P.T@(B[0]-G[0]@(s-w)))
    return variants

def run(seed):
    x,y,*_=data()
    folds=split(seed)
    z=np.load(D/f'base{seed}.npz')
    ps={'V8':z['p']};params=[]
    for k,va in enumerate(folds):
        t=time.time();tr=np.concatenate(folds[:k]+folds[k+1:])
        vs=adjust(x,y,tr,z['w'][k])
        params.append(np.stack(list(vs.values())))
        for key,w in vs.items():
            if key not in ps:ps[key]=np.empty_like(y,dtype=float)
            ps[key][va]=predict(x[va],w)
        print(k,time.time()-t,[abs(p[va]-y[va]).mean() for p in ps.values()],flush=True)
    np.savez(D/f'trials{seed}.npz',**ps,params=params)
if __name__=='__main__':run(int(sys.argv[1]))

from base import *

def refine(x,y,tr,w):
    # In V14 constrain both lag effects to their active modes and remove four direct terms.
    free=[i for i in range(29) if i not in (6,7,14,15,21,22,23,26)]
    P=np.eye(29)[:,free];P[14]=-P[12];P[15]=P[13]
    s=w.copy();s[[6,7,21,23]]=0;s[14]=-s[12];s[15]=s[13]
    A=0;B=0
    for j in range(0,len(tr),320):
        rows=tr[j:j+320]
        X=inputs(x[rows])
        p,J=simulate(X,w,True)
        g=w[0]+w[1]/(1+np.exp(w[2]*X[1][:,73:]+w[3]*X[4][:,73:]+w[4]))
        err=y[rows]-p
        err[:,1:]-=g*err[:,:-1];J[:,1:]-=g[:,:,None]*J[:,:-1]
        err[:,0]*=.5;J[:,0]*=.5
        T=J.reshape(-1,29);A+=T.T@T;B+=T.T@err.ravel()
    return s+P@np.linalg.solve(P.T@A@P+np.eye(P.shape[1])*1e-6,P.T@(B-A@(s-w)))
def run(seed):
    x,y,*_=data()
    folds=split(seed);z=np.load(D/f'base{seed}.npz')
    result=np.empty_like(y,dtype=float);weights=[]
    for k,va in enumerate(folds):
        tr=np.concatenate(folds[:k]+folds[k+1:])
        w=refine(x,y,tr,z['w'][k]);weights.append(w)
        result[va]=predict(x[va],w)
        print(k,abs(result[va]-y[va]).mean(),flush=True)
    np.savez(D/f'combo{seed}.npz',V14=result,params=weights)
if __name__=='__main__':run(int(sys.argv[1]))

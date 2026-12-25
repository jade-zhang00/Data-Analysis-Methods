"""Python 3.10+, numpy, scipy. Run python oil_dynamics.py to fit and export.
Use --evaluate for the fixed split and ablations. No data from other test rows are used.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
ROOT=Path(__file__).resolve().parent
# Rounded starting values from system identification on the development split.
start=np.array([.735,.205,2,-.5,0,37,0,0,2,4.5,1.2,2,1.5,1.5,-1.5,1.5,6,1,.4,10,1,0,.988,0,10,1,.988,1,1],float)

def inputs(x):
    a,c,d,e,v,f=x.astype(float).transpose(2,0,1)
    m=np.take_along_axis(v,np.maximum.accumulate((v!=0)*np.arange(168),axis=1),axis=1)
    l,h=[a[:,np.maximum(0,np.arange(168)-k)] for k in (4,16)]
    return a,c,d,e,m,f,l,h

def sm(a,k):
    return lfilter([1-k],[1,-k],a,axis=1)

def simulate(X,w,jac=False,feedback=False):
    a,c,d,e,m,f,l,h=X
    lo,span,u,v,b,base,A,D,E,M,F,Q,L,H,LM,HM,T,ta,td,K,ka,P,k,ff,R,rf,r,tl,th=w[:29]
    s=1/(1+np.exp(u*c+v*m+b))
    g=lo+span*s
    al=np.tanh(tl*l);ah=np.tanh(th*h)
    t=np.tanh(ta*a+td*d);aa=np.tanh(ka*a);af=np.tanh(rf*f)
    slow1=sm(K*aa+P*a,k);slow2=sm(ff*f+R*af,r)
    z=A*a+D*d+E*e+M*m+F*f+Q*(a*a-1)+(L+LM*m)*al+(H+HM*m)*ah+T*t+slow1+slow2
    heat=np.zeros_like(a)
    for j in range(168):
        prev=heat[:,j-1]
        if feedback:g[:,j]+=w[29]*np.tanh(prev/8)
        heat[:,j]=g[:,j]*prev+(1-g[:,j])*z[:,j]
    pred=base+heat[:,72:]
    if not jac:return pred
    prev=np.roll(heat,1,axis=1);prev[:,0]=0
    delta=prev-z
    dg=-span*s*(1-s)*delta
    one=np.ones_like(a)
    # Forward sensitivities of the exponential histories and thermal recurrence.
    def derivative(x,hist,k):
        last=np.roll(hist,1,axis=1);last[:,0]=0
        return lfilter([1],[1,-k],last-x,axis=1)
    dz=[a,d,e,m,f,a*a-1,al,ah,m*al,m*ah,t,T*a*(1-t*t),T*d*(1-t*t),
        sm(aa,k),sm(K*a*(1-aa*aa),k),sm(a,k),derivative(K*aa+P*a,slow1,k),
        sm(f,r),sm(af,r),sm(R*f*(1-af*af),r),derivative(ff*f+R*af,slow2,r),
        (L+LM*m)*l*(1-al*al),(H+HM*m)*h*(1-ah*ah)]
    J=np.stack([delta,s*delta,c*dg,m*dg,dg,one*0]+[(1-g)*z0 for z0 in dz]+([delta*np.tanh(prev/8)] if feedback else []),axis=2)
    if feedback:g+=delta*w[29]*(1-np.tanh(prev/8)**2)/8
    for j in range(1,168):J[:,j]+=g[:,j,None]*J[:,j-1]
    J[:,:,5]=1
    return pred,J[:,72:]

def fit(x,y,ids,variant='full',steps=3):
    w=start.copy()
    feedback=variant=='feedback'
    if feedback:w=np.r_[w,0.]
    fixed={'linear':[27,28],'shared':[14,15],'constant':[1,2,3,4],'single':[22,26],'no_mode_gate':[3]}.get(variant,[])
    if variant=='linear':
        w[27:29]=.0001;w[12:16]*=6000
    if variant=='shared':w[14:16]=0
    if variant=='constant':w[0]=.85;w[1:5]=0
    if variant=='no_mode_gate':w[3]=0
    if variant=='single':w[22]=w[26]=.988
    for _ in range(steps):
        G=np.zeros((len(w),len(w)));B=np.zeros(len(w))
        for i in range(0,len(ids),320):
            j=ids[i:i+320]
            X=inputs(x[j])
            pred,J=simulate(X,w,True,feedback)
            err=y[j]-pred
            if variant=='innovation':
                g=.735+.205/(1+np.exp(2*X[1][:,73:]-.5*X[4][:,73:]))
                err[:,1:]-=g*err[:,:-1]
                J[:,1:]-=g[:,:,None]*J[:,:-1]
                err[:,0]*=.5;J[:,0]*=.5
            J=J.reshape(-1,len(w))
            G+=J.T@J;B+=J.T@err.ravel()
        free=np.delete(np.arange(len(w)),fixed)
        G+=np.diag(1e-5*np.diag(G)+1e-9)
        update=np.linalg.solve(G[np.ix_(free,free)],B[free])
        w[free]+=update
        w[[22,26]]=w[[22,26]].clip(.96,.997)
    return w

def predict(x,w):
    return np.vstack([simulate(inputs(x[i:i+400]),w,feedback=len(w)>29) for i in range(0,len(x),400)])

def data():
    x,y=[np.load(ROOT/(s+'.npy')) for s in ('train_x','train_y')]
    tr,va,ho=np.split(np.random.default_rng(42).permutation(len(x)),[10000,12000])
    return x,y,tr,va,ho

def check():
    x,y,tr,va,ho=data()
    for name in ['full','innovation','feedback','linear','shared','constant','no_mode_gate','single']:
        w=fit(x,y,tr,name)
        print(name,w.round(5),flush=True)
        z=predict(x[np.r_[va,ho]],w)
        print(name,'MAE',abs(z[:len(va)]-y[va]).mean(),abs(z[len(va):]-y[ho]).mean(),flush=True)
        np.save(ROOT/('output/'+name+'.npy'),z)

def compact():
    # Coefficients rounded after fitting. Heat retention and saturation are shared over time.
    w=start.copy()
    w[:2]=.73,.21
    w[19],w[24]=12,9.6
    return w

def export():
    # Full-data calibration subject to the chosen common slow decay.
    x,y,*_=data()
    w=fit(x,y,np.arange(len(x)),'single')
    test=np.load(ROOT/'test_x.npy')
    assert test.shape==(3389,168,6)
    result=predict(test,w)
    np.testing.assert_allclose(predict(test[:1],w),result[:1],rtol=0,atol=1e-9)
    with (ROOT/'sample_submission.csv').open(encoding='utf-8-sig') as file:
        rows=list(csv.reader(file))
    assert rows[0]==['sample_id']+['y_step_%d'%i for i in range(1,97)]
    assert [r[0] for r in rows[1:]]==list(map(str,range(3389)))
    assert np.isfinite(result).all() and result.shape==(3389,96)
    path=ROOT/'submission_v8.csv'
    with path.open('w',encoding='utf8',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(rows[0])
        for record,row in zip(rows[1:],result):
            writer.writerow([record[0]]+[f'{v:.6f}' for v in row])
    saved=np.loadtxt(path,delimiter=',',skiprows=1)
    np.testing.assert_array_equal(saved[:,0],np.arange(3389))
    np.testing.assert_allclose(saved[:,1:],result,atol=5.1e-7,rtol=0)
    print(path,saved.shape,w)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate',action='store_true')
    if parser.parse_args().evaluate:
        (ROOT/'output').mkdir(exist_ok=True)
        check()
    else:export()

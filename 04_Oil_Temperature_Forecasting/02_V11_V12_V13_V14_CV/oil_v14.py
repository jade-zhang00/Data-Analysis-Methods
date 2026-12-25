#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Transformer oil-temperature prediction: V14 full-data refit.

Requirements: Python 3.10+, NumPy, SciPy.
Put train_x.npy, train_y.npy, test_x.npy and sample_submission.csv in --data-dir.
Example:
  python oil_v14.py --data-dir . --out submission_v14.csv
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

START = np.array([
    .735,.205,2,-.5,0,37,0,0,2,4.5,1.2,2,1.5,1.5,-1.5,1.5,
    6,1,.4,10,1,0,.988,0,10,1,.988,1,1
], dtype=float)


def inputs(x):
    a,c,d,e,v,f=x.astype(float).transpose(2,0,1)
    idx=np.maximum.accumulate((v!=0)*np.arange(168),axis=1)
    m=np.take_along_axis(v,idx,axis=1)
    l,h=[a[:,np.maximum(0,np.arange(168)-k)] for k in (4,16)]
    return a,c,d,e,m,f,l,h


def smooth(a,k):
    return lfilter([1-k],[1,-k],a,axis=1)


def simulate(X,w,jac=False,feedback=False):
    a,c,d,e,m,f,l,h=X
    lo,span,u,v,b,base,A,D,E,M,F,Q,L,H,LM,HM,T,ta,td,K,ka,P,k,ff,R,rf,r,tl,th=w[:29]
    s=1/(1+np.exp(u*c+v*m+b))
    g=lo+span*s
    al=np.tanh(tl*l); ah=np.tanh(th*h)
    t=np.tanh(ta*a+td*d); aa=np.tanh(ka*a); af=np.tanh(rf*f)
    slow1=smooth(K*aa+P*a,k); slow2=smooth(ff*f+R*af,r)
    z=A*a+D*d+E*e+M*m+F*f+Q*(a*a-1)+(L+LM*m)*al+(H+HM*m)*ah+T*t+slow1+slow2
    heat=np.zeros_like(a)
    for j in range(168):
        prev=heat[:,j-1]
        if feedback:
            g[:,j]+=w[29]*np.tanh(prev/8)
        heat[:,j]=g[:,j]*prev+(1-g[:,j])*z[:,j]
    pred=base+heat[:,72:]
    if not jac:
        return pred
    prev=np.roll(heat,1,axis=1); prev[:,0]=0
    delta=prev-z
    dg=-span*s*(1-s)*delta
    def derivative(x,hist,k):
        last=np.roll(hist,1,axis=1); last[:,0]=0
        return lfilter([1],[1,-k],last-x,axis=1)
    dz=[a,d,e,m,f,a*a-1,al,ah,m*al,m*ah,t,T*a*(1-t*t),T*d*(1-t*t),
        smooth(aa,k),smooth(K*a*(1-aa*aa),k),smooth(a,k),derivative(K*aa+P*a,slow1,k),
        smooth(f,r),smooth(af,r),smooth(R*f*(1-af*af),r),derivative(ff*f+R*af,slow2,r),
        (L+LM*m)*l*(1-al*al),(H+HM*m)*h*(1-ah*ah)]
    J=np.stack([delta,s*delta,c*dg,m*dg,dg,np.zeros_like(a)]+[(1-g)*z0 for z0 in dz],axis=2)
    if feedback:
        g+=delta*w[29]*(1-np.tanh(prev/8)**2)/8
    for j in range(1,168):
        J[:,j]+=g[:,j,None]*J[:,j-1]
    J[:,:,5]=1
    return pred,J[:,72:]


def fit_single(x,y,ids,steps=3):
    w=START.copy()
    # Match the V8 single/shared slow-decay specification used by V14.
    fixed=[22,26]
    w[22]=w[26]=.988
    for _ in range(steps):
        G=np.zeros((len(w),len(w))); B=np.zeros(len(w))
        for i in range(0,len(ids),320):
            rows=ids[i:i+320]
            X=inputs(x[rows])
            pred,J=simulate(X,w,True)
            err=y[rows]-pred
            J=J.reshape(-1,len(w))
            G+=J.T@J; B+=J.T@err.ravel()
        free=np.delete(np.arange(len(w)),fixed)
        G+=np.diag(1e-5*np.diag(G)+1e-9)
        w[free]+=np.linalg.solve(G[np.ix_(free,free)],B[free])
        w[[22,26]]=w[[22,26]].clip(.96,.997)
    return w


def refine_v14(x,y,ids,w):
    # V14: constrain lag effects to active modes; remove four direct terms;
    # fit using the innovation (pre-whitened residual) objective.
    free=[i for i in range(29) if i not in (6,7,14,15,21,22,23,26)]
    P=np.eye(29)[:,free]
    P[14]=-P[12]
    P[15]=P[13]
    s=w.copy()
    s[[6,7,21,23]]=0
    s[14]=-s[12]
    s[15]=s[13]
    A=np.zeros((29,29)); B=np.zeros(29)
    for j in range(0,len(ids),320):
        rows=ids[j:j+320]
        X=inputs(x[rows])
        p,J=simulate(X,w,True)
        g=.735+.205/(1+np.exp(2*X[1][:,73:]-.5*X[4][:,73:]))
        err=y[rows]-p
        err[:,1:]-=g*err[:,:-1]
        J[:,1:]-=g[:,:,None]*J[:,:-1]
        err[:,0]*=.5
        J[:,0]*=.5
        T=J.reshape(-1,29)
        A+=T.T@T
        B+=T.T@err.ravel()
    return s+P@np.linalg.solve(P.T@A@P+np.eye(P.shape[1])*1e-6,
                               P.T@(B-A@(s-w)))


def predict(x,w):
    return np.vstack([simulate(inputs(x[i:i+400]),w) for i in range(0,len(x),400)])


def main():
    ap=argparse.ArgumentParser(description='Fit V14 on all training samples and create submission CSV.')
    ap.add_argument('--data-dir',default='.',help='Directory containing train_x.npy, train_y.npy, test_x.npy and sample_submission.csv')
    ap.add_argument('--out',default='submission_v14.csv',help='Output CSV path')
    args=ap.parse_args()
    root=Path(args.data_dir).resolve()
    x=np.load(root/'train_x.npy'); y=np.load(root/'train_y.npy')
    test=np.load(root/'test_x.npy')
    assert x.shape==(13673,168,6),x.shape
    assert y.shape==(13673,96),y.shape
    assert test.shape==(3389,168,6),test.shape
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(test).all()
    ids=np.arange(len(x))
    print('Fitting V8 base parameters on all training rows...',flush=True)
    w0=fit_single(x,y,ids)
    print('Applying V14 constrained innovation refinement...',flush=True)
    w=refine_v14(x,y,ids,w0)
    print('Predicting test rows...',flush=True)
    pred=predict(test,w)
    # Verify independent-row inference: one-row and batch results must agree.
    np.testing.assert_allclose(predict(test[:1],w)[0],pred[0],rtol=0,atol=1e-9)
    template_path=root/'sample_submission.csv'
    with template_path.open(encoding='utf-8-sig',newline='') as f:
        template=list(csv.reader(f))
    expected=['sample_id']+[f'y_step_{i}' for i in range(1,97)]
    assert template[0]==expected,template[0]
    assert len(template)==3390
    assert [r[0] for r in template[1:]]==[str(i) for i in range(3389)]
    assert pred.shape==(3389,96) and np.isfinite(pred).all()
    out=Path(args.out)
    if not out.is_absolute(): out=root/out
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(template[0])
        for row,p in zip(template[1:],pred):
            writer.writerow([row[0]]+[f'{v:.6f}' for v in p])
    with out.open(encoding='utf-8',newline='') as f:
        saved=list(csv.reader(f))
    assert len(saved)==3390 and all(len(r)==97 for r in saved)
    assert saved[0]==template[0]
    assert [r[0] for r in saved[1:]]==[str(i) for i in range(3389)]
    vals=np.asarray([r[1:] for r in saved[1:]],dtype=float)
    assert np.isfinite(vals).all()
    np.testing.assert_allclose(vals,pred,rtol=0,atol=5.1e-7)
    print(f'OK: {out}')
    print(f'CSV shape: {len(saved)} rows x {len(saved[0])} columns')
    print(f'Prediction range: [{vals.min():.6f}, {vals.max():.6f}]')
    print('Parameters:',np.array2string(w,precision=7))

if __name__=='__main__':
    main()

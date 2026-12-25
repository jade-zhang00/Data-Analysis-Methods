"""Run: python experiment.py --data-dir /path/to/input --out output
Only numpy/pandas required. Teacher labels are read after predictions freeze.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key] = '1'
import argparse, json, time, platform, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42

def clean(raw):
    d = raw.drop(columns=['Survived'], errors='ignore').copy()
    def norm(s):
        return s.astype('string').str.strip().str.lower()
    d['Pclass'] = pd.to_numeric(norm(d.Pclass).replace(
        {'first':'1','second':'2','third':'3'}), errors='coerce')
    d.loc[~d.Pclass.isin([1,2,3]), 'Pclass'] = np.nan
    d['Sex'] = norm(d.Sex).replace({'m':'male','man':'male',
                                   'f':'female','woman':'female'})
    d.loc[~d.Sex.isin(['male','female']), 'Sex'] = pd.NA
    d['Embarked'] = norm(d.Embarked).replace(
        {'southampton':'s','cherbourg':'c','queenstown':'q'})
    d.loc[~d.Embarked.isin(['s','c','q']), 'Embarked'] = pd.NA
    for c, lo, hi in [('Age',0,100),('SibSp',0,10),
                      ('Parch',0,10),('Fare',0,1000)]:
        d[c] = pd.to_numeric(d[c],errors='coerce')
        bad = ~d[c].between(lo,hi)
        if c in ['SibSp','Parch']:
            bad |= d[c].mod(1).ne(0)
        d.loc[bad,c] = np.nan
    cabin = norm(d.Cabin)
    cabin = cabin.mask(cabin.isin(['unknown','nan','none','?','']))
    d['Cabin'] = cabin
    return d

NUM = ['Age','SibSp','Parch','Fare']
CATS = {'Pclass':[1,2,3], 'Sex':['female','male'],
        'Embarked':['c','q','s']}

def fit_transform(train, test):
    a,b = train.copy(),test.copy()
    fill = {}
    for c in NUM + list(CATS):
        v = a[c].median() if c in NUM else a[c].mode().iloc[0]
        fill[c] = float(v) if isinstance(v,(int,float,np.number)) else v
        a[c], b[c] = a[c].fillna(v), b[c].fillna(v)
    def matrix(d):
        z = d[NUM].to_numpy(float)
        z[:,3] = np.log1p(z[:,3])
        return np.column_stack([z,d.Cabin.notna().to_numpy(float)] +
            [(d[c] == v).to_numpy(float) for c,vs in CATS.items() for v in vs])
    x,t = matrix(a),matrix(b)
    mu,sd = x[:,:4].mean(0),x[:,:4].std(0)
    sd[sd==0]=1
    x[:,:4]=(x[:,:4]-mu)/sd
    t[:,:4]=(t[:,:4]-mu)/sd
    for d in [a,b]:
        d['CabinKnown']=d.Cabin.notna().astype(int)
    names = NUM+['CabinKnown']+[f'{c}_{v}' for c,vs in CATS.items() for v in vs]
    return x,t,a,b,{'fill':fill,'mean':mu.tolist(),'std':sd.tolist(),'features':names}

def knn(x,y,t,k):
    dist = np.sum((t[:,None,:]-x[None,:,:])**2,axis=2)
    # Stable ordering resolves equal distances by original train row order.
    idx = np.argsort(dist,axis=1,kind='stable')[:,:k]
    return (y[idx].mean(1)>=0.5).astype(int)

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-500,500)))

def ann(x,y,t,lr,epochs=3000):
    rng=np.random.default_rng(SEED)
    w1=rng.normal(0,np.sqrt(2/x.shape[1]),(x.shape[1],16))
    b1=np.zeros((1,16))
    w2=rng.normal(0,np.sqrt(1/16),(16,1))
    b2=np.zeros((1,1)); yy=y[:,None]; losses=[]
    for _ in range(epochs):
        z=x@w1+b1; h=np.maximum(z,0); logits=h@w2+b2
        losses.append(float(np.mean(np.logaddexp(0,logits)-yy*logits)))
        delta=(sigmoid(logits)-yy)/len(x)
        dw2=h.T@delta; db2=delta.sum(0,keepdims=True)
        dz=(delta@w2.T)*(z>0)
        dw1=x.T@dz; db1=dz.sum(0,keepdims=True)
        w1-=lr*dw1; b1-=lr*db1; w2-=lr*dw2; b2-=lr*db2
    def proba(v):
        return sigmoid(np.maximum(v@w1+b1,0)@w2+b2).ravel()
    last=proba(x)
    loss=float(np.mean(-(y*np.log(np.clip(last,1e-15,1))+
                           (1-y)*np.log(np.clip(1-last,1e-15,1)))))
    return (proba(t)>=.5).astype(int),losses,loss,float(np.mean((last>=.5)==y))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default=str(Path.cwd()/'data'))
    p.add_argument('--out',default='output'); args=p.parse_args()
    root=Path(args.data_dir); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    paths=[root/f'titanic_student_{s}_polluted.csv' for s in ['train','test']]
    raw=[pd.read_csv(v) for v in paths]
    assert [len(v) for v in raw]==[445,446]
    y=raw[0].Survived.to_numpy(int); assert set(y)=={0,1}
    clean0=[clean(v) for v in raw]
    x,t,a,b,prep=fit_transform(*clean0)
    assert x.shape==(445,13) and t.shape==(446,13)
    assert np.isfinite(x).all() and np.isfinite(t).all()
    predictions={}; rows=[]; curves={}
    for k in [3,5,7,11]:
        pred=knn(x,y,t,k) # warm up, excluded
        timings=[]
        for _ in range(21):
            start=time.perf_counter(); pp=knn(x,y,t,k)
            timings.append(time.perf_counter()-start)
            assert np.array_equal(pred,pp)
        key=f'KNN_k{k}'; predictions[key]=pred
        rows.append({'model':key,'seconds':float(np.median(timings)),
                     'min_seconds':min(timings),'max_seconds':max(timings)})
    for lr in [.1,.01,.001,.0001]:
        start=time.perf_counter()
        pred,loss,last,acc=ann(x,y,t,lr)
        key=f'ANN_lr{lr}'; predictions[key]=pred; curves[key]=loss
        rows.append({'model':key,'train_seconds':time.perf_counter()-start,
                     'initial_loss':loss[0],'final_loss':last,'train_accuracy':acc})
    # Only now load the teacher labels; no fitting or parameter changes below.
    truth_path=root/'titanic_teacher_test_ground_truth.csv'
    truth=pd.read_csv(truth_path).Survived.to_numpy(int)
    assert len(truth)==len(t) and set(truth)=={0,1}
    for r in rows:
        pred=predictions[r['model']]
        r.update(correct=int((pred==truth).sum()),accuracy=float((pred==truth).mean()),
                 confusion=[[int(((truth==i)&(pred==j)).sum()) for j in [0,1]] for i in [0,1]])
    audits=[]
    for split,r,c,f in zip(['train','test'],raw,clean0,[a,b]):
        for col in c:
            audits.append({'split':split,'column':col,'raw_missing':int(r[col].isna().sum()),
              'invalid_added':int(c[col].isna().sum()-r[col].isna().sum()),
              'after_rule_missing':int(c[col].isna().sum()),'final_missing':int(f[col].isna().sum()),
              'raw_unique':int(r[col].nunique()),'final_unique':int(f[col].nunique())})
        final=f.drop(columns='Cabin').copy()
        if split=='train':
            final.insert(0,'Survived',y)
        final.to_csv(out/f'{split}_cleaned.csv',index=False)
    pd.DataFrame(predictions).assign(Survived_true=truth).to_csv(out/'predictions.csv',index_label='row_0based')
    pd.DataFrame(audits).to_csv(out/'cleaning_audit.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    result={'seed':SEED,'preprocessing':prep,'results':rows,'curves':curves,'audit':audits,
      'baseline':float(np.mean(truth==0)),'truth_counts':np.bincount(truth).tolist(),
      'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
      'platform':platform.platform(),
      'sha256':{v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in paths+[truth_path]}}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k in ['results','preprocessing','baseline','versions']},ensure_ascii=False,indent=2))
if __name__=='__main__':
    main()

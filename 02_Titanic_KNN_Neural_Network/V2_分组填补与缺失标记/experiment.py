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
UNKNOWN = 'Unknown'
MIN_GROUP_SIZE = 5
CATS = {'Pclass':[1,2,3,UNKNOWN], 'Sex':['female','male',UNKNOWN],
        'Embarked':['c','q','s',UNKNOWN]}
MISSING_FLAGS = [f'{c}Missing' for c in NUM]


def fit_transform(train, test):
    """Fit all statistics on train only, then apply frozen rules to both sets.

    Inputs must already have been passed through clean(). The returned frames
    retain raw-scale values and record which rule filled each missing value.
    """
    a,b = train.copy(),test.copy()
    for d in (a,b):
        # Preserve uncertainty BEFORE replacing missing entries.
        for c in NUM:
            d[f'{c}Missing'] = d[c].isna().astype(int)
        for c in CATS:
            d[c] = d[c].astype(object).where(d[c].notna(), UNKNOWN)
        d['CabinKnown'] = d.Cabin.notna().astype(int)

    # Estimate from ORIGINAL valid training values, never already-filled values.
    global_medians = {}
    for c in NUM:
        valid = a[c].dropna()
        if valid.empty:
            raise ValueError(f'{c}: no valid training values for imputation')
        v = float(valid.median())
        # Family counts must remain integers even for even-sized samples.
        global_medians[c] = float(np.floor(v + .5)) if c in ['SibSp','Parch'] else v

    def group_statistics(column, keys):
        usable = a[column].notna()
        for key in keys:
            usable &= a[key].ne(UNKNOWN)
        stats = a.loc[usable].groupby(keys, sort=False)[column].agg(['count','median'])
        mapping, records = {}, []
        for key, row in stats.iterrows():
            key = key if isinstance(key,tuple) else (key,)
            key = tuple(v.item() if isinstance(v,np.generic) else v for v in key)
            count,median = int(row['count']),float(row['median'])
            records.append({'key':list(key),'count':count,'median':median,
                            'eligible':count>=MIN_GROUP_SIZE})
            if count >= MIN_GROUP_SIZE:
                mapping[key] = median
        return mapping,records

    age_joint,age_joint_records = group_statistics('Age',['Sex','Pclass'])
    age_sex,age_sex_records = group_statistics('Age',['Sex'])
    fare_joint,fare_joint_records = group_statistics('Fare',['Pclass','Embarked'])
    fare_class,fare_class_records = group_statistics('Fare',['Pclass'])

    for d in (a,b):
        for c in NUM:
            d[f'{c}FillSource'] = 'observed'
        for column,levels in [
            ('Age',[(('Sex','Pclass'),age_joint,'Sex+Pclass'),
                    (('Sex',),age_sex,'Sex')]),
            ('Fare',[(('Pclass','Embarked'),fare_joint,'Pclass+Embarked'),
                     (('Pclass',),fare_class,'Pclass')])]:
            for idx in d.index[d[column].isna()]:
                value,source = global_medians[column],'global'
                for keys,mapping,label in levels:
                    key = tuple(d.at[idx,c] for c in keys)
                    if key in mapping:
                        value,source = mapping[key],label
                        break
                d.at[idx,column] = value
                d.at[idx,f'{column}FillSource'] = source
        for c in ['SibSp','Parch']:
            missing = d[c].isna()
            d.loc[missing,c] = global_medians[c]
            d.loc[missing,f'{c}FillSource'] = 'global'

    def matrix(d):
        z = d[NUM].to_numpy(float,copy=True)
        z[:,3] = np.log1p(z[:,3])
        return np.column_stack([z,d.CabinKnown.to_numpy(float)] +
            [(d[c] == v).to_numpy(float) for c,vs in CATS.items() for v in vs] +
            [d[MISSING_FLAGS].to_numpy(float)])

    x,t = matrix(a),matrix(b)
    mu,sd = x[:,:4].mean(0),x[:,:4].std(0)
    sd[sd==0]=1
    x[:,:4]=(x[:,:4]-mu)/sd
    t[:,:4]=(t[:,:4]-mu)/sd
    names = ['Age_z','SibSp_z','Parch_z','log1p_Fare_z','CabinKnown']
    names += [f'{c}_{v}' for c,vs in CATS.items() for v in vs]
    names += MISSING_FLAGS
    prep = {'strategy':'grouped_v2','min_group_size':MIN_GROUP_SIZE,
            'global_medians':global_medians,
            'age_by_sex_pclass':age_joint_records,'age_by_sex':age_sex_records,
            'fare_by_pclass_embarked':fare_joint_records,'fare_by_pclass':fare_class_records,
            'unknown_category':UNKNOWN,'missing_indicators':MISSING_FLAGS,
            'mean':mu.tolist(),'std':sd.tolist(),'features':names}
    return x,t,a,b,prep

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
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default=str(Path(__file__).resolve().parent/'data'))
    p.add_argument('--out',default='output'); args=p.parse_args()
    root=Path(args.data_dir); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    paths=[root/f'titanic_student_{s}_polluted.csv' for s in ['train','test']]
    raw=[pd.read_csv(v) for v in paths]
    assert [len(v) for v in raw]==[445,446]
    y=raw[0].Survived.to_numpy(int); assert set(y)=={0,1}
    clean0=[clean(v) for v in raw]
    x,t,a,b,prep=fit_transform(*clean0)
    assert x.shape==(445,len(prep['features']))
    assert t.shape==(446,len(prep['features']))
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

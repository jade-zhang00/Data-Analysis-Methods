"""Paired cross-validation. Requires oil_predict.py, oil_dynamics.py, NumPy, SciPy and g++."""
import oil_predict as old
from oil_dynamics import *
import sys
def fold(i):
    old.compile_scan()
    x,y,*_=data()
    splits=np.array_split(np.random.default_rng(2026).permutation(len(x)),3)
    va=splits[i];tr=np.concatenate([j for k,j in enumerate(splits) if k!=i])
    F=old.features(x)
    preds=[]
    for epochs,head in [(85,False),(65,True)]:
        fun=old.model(F[tr],y[tr],epochs=epochs,head=head)
        preds.append(fun(F[va]))
    base=np.mean(preds,axis=0)
    w=fit(x,y,tr,'single')
    new=predict(x[va],w)
    print(i,'MAE',abs(base-y[va]).mean(),abs(new-y[va]).mean())
    np.savez(ROOT/'output'/f'fold{i}.npz',ids=va,old=base,new=new)
if __name__=='__main__':
    (ROOT/'output').mkdir(exist_ok=True)
    for i in ([int(sys.argv[1])] if len(sys.argv)>1 else range(3)):fold(i)

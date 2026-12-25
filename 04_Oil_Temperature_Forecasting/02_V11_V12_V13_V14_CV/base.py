from oil_dynamics import *
import time,sys
D=Path(__file__).resolve().parent
def split(seed):
    return np.array_split(np.random.default_rng(seed).permutation(13673),10)
def main(seed):
    x,y,*_=data()
    folds=split(seed)
    p=np.zeros_like(y,dtype=float);ws=[];gap=[]
    for k,j in enumerate(folds):
        t=time.time()
        i=np.concatenate(folds[:k]+folds[k+1:])
        w=fit(x,y,i,'single')
        p[j]=predict(x[j],w)
        ws.append(w)
        gap.append([abs(y[i]-predict(x[i],w)).mean(),abs(y[j]-p[j]).mean()])
        print(k,*gap[-1],time.time()-t,flush=True)
    np.savez(D/f'base{seed}.npz',p=p,w=ws,gap=gap)
if __name__=='__main__':main(int(sys.argv[1]))

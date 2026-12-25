"""Residual learning diagnostics. Run after oil_dynamics.py. Requires PyTorch."""
from oil_dynamics import *
import torch
from torch import nn
torch.set_num_threads(2)
class Temporal(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='TCN':
            layers=[]
            for j in range(6):
                delay=2**j
                layers.extend([nn.ConstantPad1d((2*delay,0),0),nn.Conv1d(12,12,3,dilation=delay),nn.SiLU()])
            self.enc=nn.Sequential(*layers)
        else:
            self.enc=getattr(nn,kind)(12,12,batch_first=True)
        self.head=nn.Linear(12,1)
        nn.init.zeros_(self.head.bias)
    def forward(self,x):
        if self.kind=='TCN':
            z=x.transpose(1,2)
            for j in range(0,18,3):z=z+self.enc[j:j+3](z)
            z=z.transpose(1,2)
        else:z=self.enc(x)[0]
        return self.head(z[:,72:]).squeeze(-1)

def compare():
    x,y,tr,va,ho=data()
    a,c,d,e,m,f,l,h=inputs(x)
    base=predict(x,fit(x,y,tr))
    feat=torch.tensor(np.stack([a,c,d,e,m,f,l,h,sm(a,.988),sm(f,.988),m*l,m*h],2),dtype=torch.float32)
    target=torch.tensor(y-base,dtype=torch.float32)
    test=np.r_[va,ho]
    print('base',abs(target[va]).mean().item(),abs(target[ho]).mean().item())
    for kind in ['LSTM','TCN','GRU']:
        for seed in [42,2024,2026]:
            torch.manual_seed(seed)
            net=Temporal(kind);opt=torch.optim.Adam(net.parameters(),lr=.004)
            best=np.inf
            for epoch in range(6):
                for batch in torch.randperm(len(tr)).split(256):
                    ix=tr[batch.numpy()]
                    opt.zero_grad()
                    diff=net(feat[ix])-target[ix]
                    loss=torch.sqrt(diff**2+.05).mean()
                    loss.backward();opt.step()
                with torch.no_grad():
                    out=torch.cat([net(feat[j]) for j in np.array_split(test,16)])
                    score=(out[:len(va)]-target[va]).abs().mean().item()
                    if score<best:best=score;pred=out.clone()
            print(kind,seed,best,(pred[len(va):]-target[ho]).abs().mean().item(),flush=True)
if __name__=='__main__':compare()

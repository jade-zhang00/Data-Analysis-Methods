"""Additional feature ablations. Optimize the remaining terms after dropping each factor."""
from oil_dynamics import *
x,y,tr,va,ho=data()
w0=fit(x,y,tr,'single')
for name,cols in [('no_long_memory',[19,20,21,23,24,25]),('no_delays',[12,13,14,15,27,28]),('no_load_disturbance_interaction',[18]),('no_load_square',[11])]:
    w=w0.copy()
    free=np.delete(np.arange(len(w)),cols+[22,26])
    w[cols]=0
    for it in range(3):
        G=0;B=0
        for i in range(0,len(tr),320):
            ids=tr[i:i+320]
            p,J=simulate(inputs(x[ids]),w,True)
            J=J.reshape(-1,len(w))[:,free]
            G+=J.T@J;B+=J.T@(y[ids]-p).ravel()
        w[free]+=np.linalg.solve(G+np.diag(.0001*np.diag(G)+1e-6),B)
    print(name,abs(predict(x[va],w)-y[va]).mean(),abs(predict(x[ho],w)-y[ho]).mean(),flush=True)

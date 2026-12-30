"""Same orders, same exits, slow random views instead of the real score (60 seeds)."""
from port7 import *;import sys
g=np.arange(8,ND-1);q=np.array([D0[i]+np.searchsorted(SM[D0[i]:D1[i]],125) for i in g]);o={}
EXS=dict(wide=dict(stop=1.5,mx=1360),trail=dict(stop=.75,trail=1.5,mx=1360))
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng(1000+s);z=pd.DataFrame(r.normal(size=(len(g)+60,8))).ewm(halflife=r.choice([5,10,20])).mean().to_numpy()[60:]
    for ex,kw in EXS.items():
        b=Book('c',*pick(z,q),**kw)
        for rk in(.0025,.005,.007):
            for t in(0.,.022):a=abc([b],[rk],[.021],target=t,show_=False)[0][:,-1]*100;o[s,ex,rk,t]=a
pd.to_pickle(o,f'{S}/coin27_{sys.argv[1]}.pkl')

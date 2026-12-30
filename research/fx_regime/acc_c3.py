import sys;sys.argv=['states.py','60'];from states import *;from port7 import abc
s=np.asarray(Z['carry with fear falling (own)'],float);y=np.sign(np.nan_to_num(daily(lf27.z0(lf27.dy(lf27.yy,20)))));T_=[]
for k in np.flatnonzero(costA<.12):
    x=s[:,k]
    for t in np.flatnonzero((x[1:]!=0)&(x[1:]!=x[:-1]))+1:
        if t<10 or t>b.n-4 or bad[t+1] or y[t,k]!=x[t]:continue
        e=np.flatnonzero(x[t+1:]!=x[t]);u=min(t+2+(e[0] if len(e) else b.n),b.n-1);T_.append((b.st[t+1],costA[k],k,int(x[t]),b.st[u]-b.st[t+1]))
T_.sort();q,_,p,d,m=map(np.array,zip(*T_));B=Book('c3',q,p,d,stop=.5,mx=np.minimum(m,2720));rng=np.random.default_rng(0)
def go(B,rk,show=True):
    r=abc([B],[rk],[.021],target=0.,show_=False);a=r[0][:,-1]*100;v=r[8][(r[7]>0)&~np.isnan(r[8])]
    if show:print(f"{YEAR} r{rk*100:.2f} {a.mean():+.2f}% {a.round(1).tolist()} >=2 {(a>=1.99).sum()} neg {(a<0).sum()} pips {v[v>0].mean():+.0f}/{v[v<=0].mean():+.0f} n {len(v)/NMO:.0f} win {(v>0).mean()*100:.0f} day {r[1]*100:.1f} low {r[2]*100:.1f}")
    return a.mean()
for rk in(.0015,.003,.005):
    a=go(B,rk);uq,inv=np.unique(q,return_inverse=True);z_=[]
    for _ in range(40):j=np.minimum(D0[rng.integers(8,ND-3,len(uq))]+(uq-D0[di[uq]]),N-10);z_.append(go(Book('f',j[inv],p,d*rng.choice([-1,1],len(uq))[inv],stop=.5,mx=np.minimum(m,2720)),rk,False))
    print(f'     coin: mean {np.mean(z_):+.2f} share as good {np.mean(np.array(z_)>=a):.2f}',flush=True)

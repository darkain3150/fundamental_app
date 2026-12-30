"""The three states, own exit only, in the account with all lines. No monthly target. fake = same trades' clock, pair and holding time, on other days with coin side."""
import sys;sys.argv=['states.py','60'];from states import *;from port7 import abc
nm3=['month stretch comes back (own)','carry with fear falling (own)','fear rising: havens (own)'];LB=[];rng=np.random.default_rng(3)
def tr(s):
    q,p,d,m=[],[],[],[]
    for k in np.flatnonzero(costA<.12):
        x=s[:,k];on=np.flatnonzero((x[1:]!=0)&(x[1:]!=x[:-1]))+1
        for t in on:
            if t<10 or t>len(x)-4 or bad[t+1]:continue
            e=np.flatnonzero(x[t+1:]!=x[t]);u=t+1+e[0]+1 if len(e) else len(x)-1;u=min(u,len(x)-1);q.append(b.st[t+1]);p.append(k);d.append(int(x[t]));m.append(b.st[u]-b.st[t+1])
    o=np.lexsort((costA[p],q));return [np.array(v)[o] for v in(q,p,d,m)]
Tr=[tr(np.asarray(Z[n],float)) for n in nm3];mk_=lambda n,t:Book(n,t[0],t[1],t[2],stop=3.,mx=np.minimum(t[3],2720))
def fk(t):
    q,p,d,m=t;uq,inv=np.unique(q,return_inverse=True);j=np.minimum(D0[rng.integers(8,ND-3,len(uq))]+(uq-D0[di[uq]]),N-10);s=rng.choice([-1,1],len(uq));return [j[inv],p,d*s[inv],m]
def line(n,B,rk,show=True):
    r=abc(B,[rk]*len(B),[.021]*len(B),target=0.,show_=False);a=r[0][:,-1]*100;v=r[8][(r[7]>0)&~np.isnan(r[8])]
    if show:print(f"{YEAR} {n:30s} r{rk*100:.1f} {a.mean():+.2f}% {a.round(1).tolist()} >=2 {(a>=1.99).sum()} neg {(a<0).sum()} pips {v[v>0].mean():+.0f}/{v[v<=0].mean():+.0f} n {len(v)/NMO:.0f} win {(v>0).mean()*100:.0f} day {r[1]*100:.1f} low {r[2]*100:.1f}",flush=True)
    return a
B=[mk_(n,t) for n,t in zip(nm3,Tr)]
for n,x in zip(nm3,B):line(n,[x],.005)
for rk in(.003,.005,.007):
    a=line('ALL THREE',B,rk);z=[line('',[mk_('f',fk(t)) for t in Tr],rk,False) for _ in range(40)];print(f"      fake: mean {np.mean([v.mean() for v in z]):+.2f}% >=2 {np.mean([(v>=1.99).sum() for v in z]):.1f} | share as good {np.mean([v.mean()>=a.mean() for v in z]):.2f}")

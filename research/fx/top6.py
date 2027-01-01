"""6巡目: EURUSD・USDJPY だけ、値幅が費用に対して大きい時だけの天井。決めごとは README.md。使い方: top6.py"""
import numpy as np,fx
from numba import njit
from lexfx5 import units,pick,score,box
@njit(cache=True)
def hold(s,q,v,vq,live,b):
    o=np.zeros_like(s);n=0
    for j in range(2):
        p=0.
        for i in range(len(s)):
            if i and b[i]!=b[i-1]: p=0.
            if live[i,j]:
                if p*s[i,j]<=0: p=0.
                if p==0 and abs(s[i,j])>q[j] and v[i,j]>=vq[j]: p=1. if s[i,j]>0 else -1.;n+=1
            o[i,j]=p
    return o,n
def act(B):
    d=np.abs(np.diff(B.X,axis=0,prepend=B.X[:1]));d[np.r_[True,B.b[1:]!=B.b[:-1]]]=0;c=np.cumsum(d,0);r=c.copy();r[8:]-=c[:-8];v=r/B.cost;v[np.r_[False,B.b[1:]!=B.b[:-1]]|(np.arange(len(v))<8)]=0;return v
Z,I=units();BX={s:box(s) for s in 'AB'};AC={s:act(BX[s]) for s in 'AB'};R={}
for a,b in('AB','BA'):
    T,G=pick(Z,I,a);sa,s=score(Z,BX[a],T,G),score(Z,BX[b],T,G);B=BX[b];print('==',a+'で選び'+b+'で測る')
    for p in(.9,.95,.98):
        for v in(0,.5,.8,.9,.95):
            ok=BX[a].ok[:,0];q=np.quantile(np.abs(sa),p,axis=0);vq=np.quantile(AC[a][ok],v,axis=0) if v else np.full(7,-1.);w,n=hold(s,q,AC[b],vq,B.ok,B.b);w=w*B.u;g,k,r=B.account(w,parts=True);y=(g-k+r).sum(1);R.setdefault((p,v),[]).append(B.sr(y)[-1])
            print(f' 点の上位{100-100*p:.0f}% 値幅の上位{100-100*v:.0f}%','年の回数',round(n/(B.wk.sum()/252)),'費用前',B.sr(g.sum(1)),'費用後',B.sr(y),'持つ時間',round(float((w[:,:2]!=0).mean()),2),flush=True)
m=max(R,key=lambda k:min(R[k]));print('天井(小さい方の最良)',m,R[m])

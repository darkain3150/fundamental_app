"""37巡目: 時間帯のつながり。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25,r32
from r26 import *
K=np.where((mn>=1110)|(mn<180),0,np.where(mn<500,1,np.where(mn<810,2,np.where(mn<1015,3,-1))));cg=np.append(True,K[1:]!=K[:-1]);l=np.cumsum(cg)-1;s=np.where(cg)[0];kd=K[s];en=np.append(s[1:],len(K))-1;mv=np.sign(C[en]-O[s])
def cond(k,p):
    """区間の種類 k の直前にある、いちばん近い種類 p の区間の動き(終わったものだけ)"""
    x=np.zeros(len(s));last=0.
    for i in range(len(s)):
        if kd[i]==k: x[i]=last;last=0.
        if kd[i]==p: last=mv[i]
    return x
def go(k,p,j=0,x=None):
    x=cond(k,p) if x is None else x;q=np.where(kd==k)[0];v=x[q]
    if j: v=np.concatenate([np.zeros(j),v[:-j]])
    d=np.zeros(len(s));d[q]=v;return sim(d[l],O,H,L,C,ST,NN,200.)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    nm=['アジア','欧州','米国','引け前'];n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);B=n(R0)+n(grid(r3,b3)[0]);print('今の組',f(r15.day(B)))
    for k in range(4): r,b,o,c=go(k,k,0,np.ones(len(s)));print('ずっと買い',nm[k],'建てた',c,f(r25.day(r)),'1回の平均pips',round(r.sum()/max(c,1)*np.nanmean(np.where(NN>0,NN,np.nan))/100,1))
    with ProcessPoolExecutor(4) as P:
        for k,p in((1,0),(3,2),(0,2),(2,1)):
            r,b,o,c=go(k,p);g=f(r25.day(r));T=np.array(list(P.map(sc,[(k,p,j) for j in range(201)],chunksize=10)));q=(T[1:,0]<T[0,0]).mean();ok=g['選1']>0 and g['選2']>0 and q>=.95;R1=grid(r,b)[0];print(f'{nm[k]}は{nm[p]}に続く','建てた',c,g,'条件の順位',round(q*100,1),round((T[1:,1]<T[0,1]).mean()*100,1),'今の組との相関',round(cut(r15.day(R1)).corr(cut(r15.day(B))),2),'★選' if ok else '')
            if ok: print('   足した組',f(r15.day(B+n(R1))),flush=True)
    print('終了')

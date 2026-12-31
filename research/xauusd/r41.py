"""41巡目: ほかの市場の状態で夜の買いを休む。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r14,r15,r25,r32
from r26 import *
l,s,nt=r32.legs();x=r32.prev(s);i_=np.searchsorted(ts,r23.TS[s],side='right')-1;q=np.where(nt)[0]
def at(v): return np.where(i_>=0,np.asarray(v,float)[np.maximum(i_,0)],np.nan)[q]
AG,UJ,AU=at(r14.other('XAGUSD')),at(r14.other('USDJPY')),at(CL)
ch=lambda v,n:np.append(np.full(n,np.nan),v[n:]-v[:-n])
F={'銀5回':ch(AG,5)<0,'銀20回':ch(AG,20)<0,'ドル円5回':ch(UJ,5)>0,'金20回(比較用)':ch(AU,20)<0};NA={'銀5回':np.isnan(ch(AG,5)),'銀20回':np.isnan(ch(AG,20)),'ドル円5回':np.isnan(ch(UJ,5)),'金20回(比較用)':np.isnan(ch(AU,20))}
def go(z=None,j=0):
    d=np.where(nt,1.,np.minimum(x,0))
    if z is not None: z=np.concatenate([np.zeros(j,bool),z[:-j]]) if j else z;d[q[z]]=0
    return sim(d[l],O,H,L,C,ST,NN,200.)
def sc(a): y=r25.day(go(F[a[0]],a[1])[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r,b,o,c=go();g0=f(r25.day(r));t0=f(r15.day(n(R0)+n(grid(r,b)[0])));print('③ 建てた',c,g0,'\n今の組',t0);D=pd.to_datetime(r23.UD[s[q]]);res={}
    with ProcessPoolExecutor(4) as P:
        for k,z in F.items():
            r,b,o,c=go(z);g=f(r25.day(r));t=f(r15.day(n(R0)+n(grid(r,b)[0])));X=np.array(list(P.map(sc,[(k,j) for j in range(201)],chunksize=10)));p=(X[1:,0]<X[0,0]).mean();e=pd.Series(z,index=D).sort_index();m=[int(e[a_:v].sum()) for a_,v in SG.values()];res[k]=(g,t,p,m)
            print(k,'建てた',c,'休む夜',m,'判定なし',int(NA[k].sum()),g,'\n   順位',round(p*100,1),round((X[1:,1]<X[0,1]).mean()*100,1),'\n   組',t)
    z4=res['金20回(比較用)'][0]
    for k,(g,t,p,m) in res.items():
        ok=all(g[a_]>g0[a_] for a_ in('選1','選2','全')) and p>=.95 and sum(t[a_]>t0[a_] for a_ in('確1','確2','最後'))>=2 and min(m)>=20
        if k.startswith('銀'): ok=ok and all(g[a_]>z4[a_] for a_ in('選1','選2','全'))
        print(k,'★' if ok else '-')
    print('終了')

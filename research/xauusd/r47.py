"""47巡目: 元の組の持ち高を、夜(買い手)と昼(売り手)に合わせて減らす。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25,r32
from numba import njit
from r26 import *
R0,W0,o0=base();ix=np.searchsorted(ts,r23.TS,side='right')-1;Q=np.where(ix>=0,o0[np.maximum(ix,0)],0.).astype(float)
@njit
def walk(w,O,H,L,C,ST,cost):
    """目標の持ち高(値幅あたり)から損益。止まる時間は増やさない"""
    n=len(C);r=np.zeros(n);b=np.zeros(n);o=np.zeros(n);p=0.
    for i in range(n):
        g=p*(O[i]-C[i-1]) if i else 0.
        t=w[i]
        if ST[i]: t=np.sign(p)*min(abs(p),abs(t)) if t*p>0 else 0.
        g-=cost*abs(t-p);p=t;x=p*(L[i]-O[i]) if p>0 else p*(H[i]-O[i]);r[i]=g+p*(C[i]-O[i]);b[i]=min(g+x,r[i]);o[i]=p
    return r,b,o
night=lambda j=0: want(j)>0
def go(k,j=0,cost=200.):
    if k<0: return walk(Q,O,H,L,C,ST,cost)
    n=night(j);return walk(np.where((Q>0)==n,Q,Q*(0. if k==1 else .5)),O,H,L,C,ST,cost)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();r3,b3,_,_=r32.go(3);G3=n(grid(r3,b3)[0]);t0=f(r15.day(n(R0)+G3));r,b,o=go(-1);g0=f(r25.day(r));print('元の組(30分の節目)',f(r15.day(R0)),'\n元の組(5分足)',g0,'\n今の組',t0,'\n今の組(5分足)',f(r15.day(n(grid(r,b)[0])+G3)))
    with ProcessPoolExecutor(4) as P:
        for k,nm in((1,'休む'),(2,'半分')):
            r,b,o=go(k);g=f(r25.day(r));t=f(r15.day(n(grid(r,b)[0])+G3));X=np.array(list(P.map(sc,[(k,j) for j in range(288)],chunksize=12)));p=(X[1:,0]<X[0,0]).mean()
            ok=all(g[z]>g0[z] for z in('選1','選2','全')) and p>=.95 and t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2
            print(nm,g,'費用0の全期間',f(r25.day(go(k,0,0.)[0]))['全'],'順位',round(p*100,1),round((X[1:,1]<X[0,1]).mean()*100,1),'\n   ③との組',t,'★' if ok else '',flush=True)
    N=night();yr=r23.ny.year.values;r=go(-1,0,0.)[0]
    for nm,m in(('買い・夜',(Q>0)&N),('買い・昼',(Q>0)&~N),('売り・夜',(Q<0)&N),('売り・昼',(Q<0)&~N)): x=np.where(m,r,0.);print('内訳(費用0)',nm,'足の割合',round(float(m.mean()),2),'年ごとの合計',{int(y):round(float(x[yr==y].sum()/R0.std()),0) for y in range(2023,2027)},f(r25.day(x)))
    print('終了')

"""46巡目: 元の組(抜けの形3つ)の終わり方に、追う損切りを当てる。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r13,r15,r22,r32
from numba import njit
from r26 import *
Bs=r22.bases();U=np.nan_to_num(pd.Series(r13.N).ffill().values);PX=M.p.values.astype(float);WD=(1.,2.,3.,4.)
@njit
def trail(w,p,N,k):
    """戻り: 新しい持ち高, 閉じた時の (同じ向きの続きの始まり, 本数)"""
    o=w.copy();c=0.;best=0.;u=0.;s0=0;off=False;a=[(0,0)]
    for i in range(len(w)):
        g=np.sign(w[i])
        if g!=c: c=g;best=p[i];u=N[i];s0=i;off=False
        elif c!=0:
            best=max(best*c,p[i]*c)*c
            if not off and u>0 and (best-p[i])*c>=k*u: off=True;a.append((s0,i-s0))
        if off: o[i]=0.
    return o,a[1:]
def runs(w): g=np.sign(w);c=np.where(np.append(True,g[1:]!=g[:-1]))[0];e=np.append(c[1:],len(g));k=g[c]!=0;return c[k],e[k]
SDv=[r22.sd(r15.day(r13.pnl(b)[0])) for b in Bs]     # 重みは元の形の揺れで固定
def total(P):
    """P: [(元の番号, 持ち高)] を等分して足す"""
    return sum(r13.pnl(w)[0]/SDv[i] for i,w in P)/(len(P)/len(Bs))
TR=[[trail(b,PX,U,k) for k in WD] for b in Bs]
def rnd(seed):
    g=np.random.default_rng(seed);P=[]
    for i,b in enumerate(Bs):
        s,e=runs(b)
        for _,a in TR[i]:
            w=b.copy();z=g.choice(len(s),len(a),replace=False)
            for (_,n_),q in zip(a,z): w[min(s[q]+n_,e[q]):e[q]]=0
            P.append((i,w))
    y=r15.day(total(P));return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();r3,b3,_,_=r32.go(3);G3=n(grid(r3,b3)[0]);R0=total(list(enumerate(Bs)));print('元の計算との差',np.abs(R0-base()[0]).max());R1=total([(i,o) for i in range(len(Bs)) for o,_ in TR[i]]);y=r15.day(R1);g0,t0,g,t=f(r15.day(R0)),f(r15.day(n(R0)+G3)),f(y),f(r15.day(n(R1)+G3))
    print('持った回数',[len(runs(b)[0]) for b in Bs],'閉じた',[[len(a) for _,a in x] for x in TR])
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(rnd,range(200),chunksize=5)))
    p=(X[:,0]<sh(cut(y))).mean();ok=all(g[z]>g0[z] for z in('選1','選2','全')) and p>=.95 and t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2
    print('元の組',g0,'\n追う損切り',g,'\n今の組',t0,'\n入れ替えた組',t,'\n無作為 選ぶの順位',round(p*100,1),'全',round((X[:,1]<sh(y)).mean()*100,1),'中央',np.median(X,0).round(2),'★' if ok else '');print('終了')

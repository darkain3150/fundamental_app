"""129巡目: まとまって動いた分と、少しずつ動いた分。決めごとは TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import base,cells,ext124 as E
from numba import njit
KS=(8,46,230,920);DS=(.25,.5,1.,2.);Q=5520;PN=('少しずつの分','まとまった分','度合いで切替')
def five():
    """5分ごとの終値。(始まり ms, 終値)を old と now だけから(伏せた 2021-10〜2022 の部分は使わない)"""
    _,D,*_=base.get();return {k:(D[k]['ms'],D[k]['C'].astype(float)) for k in('old','now')}
@njit
def brick(c,i0,n,d):
    """i0[t]: 節目 t までに終わった5分足の本数。最後に d×値幅だけ動いた向き"""
    o=np.zeros(len(i0));a=c[0];s=0.;p=0
    for t in range(len(i0)):
        for q in range(p,i0[t]):
            h=d*n[t]
            if h>0 and abs(c[q]-a)>=h: s=1. if c[q]>a else -1.;a=c[q]
        p=i0[t];o[t]=s
    return o
def sigs(ms,c,nm,N):
    """ms,c: 5分足(始まりと終値)。nm,N: 節目の時刻と値幅(同じ単位)。節目より前に終わった足だけを使う"""
    r=np.r_[0.,np.diff(c)];gap=np.r_[True,np.diff(ms)>1800000];a=pd.Series(np.where(gap,np.nan,np.abs(r)));m=a.rolling(5520,min_periods=1000).mean().shift().values
    J=np.where(gap|(np.abs(r)>4*m),r,0.);J[0]=0;cj=np.cumsum(J);cc=np.cumsum(r-J);cs=np.cumsum(np.sign(r));i0=np.searchsorted(ms,nm);e=np.maximum(i0-1,0);n=np.where(N>0,N,np.nan);T=np.arange(len(nm));o=[]
    S=lambda v:pd.Series(v)
    for v in(cc,cj):
        for k in KS: j=min(k,46);o.append(np.nan_to_num((S(v[e]).diff(k)/(n*(k/46)**.5)).clip(-1,1).values[T//j*j]))
    for k in KS:
        j=min(k,46);R=S(c[e]).diff(k);f=np.sign(R)*S(cs[e]).diff(k)/S(i0).diff(k);p=f.rolling(Q,min_periods=Q//2).rank(pct=True)*2-1;o.append(np.nan_to_num(((R/(n*(k/46)**.5)).clip(-1,1)*p).values[T//j*j]))
    for d in DS: o.append(brick(c,i0,np.nan_to_num(n),d))
    return np.array(o)
def pos(F,B,cut=None):
    W=np.zeros((16,len(B.x)));u=[]
    for q in np.unique(B.b):
        r=np.flatnonzero(B.b==q);k='now' if q==2 else 'old';ms,c=F[k];lo=np.searchsorted(ms,B.ms[r[0]]-400*86400000);hi=np.searchsorted(ms,cut if cut else B.ms[r[-1]]+1);ms,c=ms[lo:hi],c[lo:hi]
        if cut: r=r[B.ms[r]<=cut]
        if len(r)==0 or len(ms)<2000: continue
        i=np.maximum(np.searchsorted(ms,B.ms[r])-1,0);g=np.median(B.x[r]/c[i]);u.append((int(q),round(float(g),3),float(np.abs(B.x[r]/g-c[i]).max().round(4))));W[:,r]=sigs(ms,c*g,B.ms[r],B.N[r])
    return W,u
def rows(B,S):
    F=five();W,u=pos(F,B);print('単位の比と値段の最大の食い違い',u);bad=0
    for z in(.2,.55,.9):
        for q in np.unique(B.b):
            r=np.flatnonzero(B.b==q);t=B.ms[r[int(len(r)*z)]];V,_=pos(F,B,t);s=r[B.ms[r]<=t];bad+=int((~np.isclose(V[:,s],W[:,s],atol=1e-9)).sum())
    print('先読みの食い違い',bad,'持っている割合',(W!=0).mean(1).round(2),'買いの割合',((W>0).sum(1)/(W!=0).sum(1)).round(2));W=W/np.where(B.N>0,B.N,1)*(B.N>0);G=[];K=[]
    for w in W: a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,E.C,a,k);G.append(a);K.append(k)
    G=np.array(G);K=np.array(K);D=[B.wk&(B.db==i) for i in range(3)];print('費用の年率シャープ',np.array([np.mean([K[j][d].mean()/G[j][d].std()*252**.5 for d in D]) for j in range(16)]).round(2));print('形どうしの相関(1日の損益、1日の長さと幅1倍)\n',np.corrcoef(G[[1,5,9,14]][:,B.wk]).round(2));return G,K,W
if __name__=='__main__': E.rows=rows;E.run({**{(p,f'{k}本'):0 for p in PN for k in KS},**{('同じ幅で建て直す',f'{d}倍'):0 for d in DS}})

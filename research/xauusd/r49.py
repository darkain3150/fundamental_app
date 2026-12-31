"""49巡目: 金だけの短い行き過ぎ(銀・通貨が付いてこない動き)。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r13,r14,r15,r17,r32
from numba import njit
from r26 import *
K=2880
def split():
    g=np.diff(np.log(M.p.values.astype(float)),prepend=np.nan)*100;X=np.column_stack([np.diff(np.log(np.asarray(z,float)),prepend=np.nan)*100 for z in [r17.fx(c) for c in('eurusd','gbpusd','audusd','usdchf','usdjpy')]+[r14.other('XAGUSD')]]);ok=np.isfinite(g)&np.isfinite(X).all(1);A=np.where(ok[:,None],np.column_stack([np.ones(len(g)),X]),0);y=np.where(ok,g,0)
    cs=lambda z:np.concatenate([np.zeros((1,)+z.shape[1:]),np.cumsum(z,0)]);S=cs(A[:,:,None]*A[:,None,:]);T=cs(A*y[:,None]);e=np.full(len(g),np.nan)
    for i in range(K,len(g)):
        if ok[i]: e[i]=y[i]-A[i,1:]@np.linalg.solve(S[i]-S[i-K],T[i]-T[i-K])[1:]
    y0=np.where(np.isfinite(e),y,np.nan);return e,y0,(~ok).sum(),1-np.nanvar(e)/np.nanvar(y0)
@njit
def hold(z,sg,lim,th):
    w=np.zeros(len(z));c=0.;k=0;d=0.
    for i in range(len(z)):
        if c!=0:
            k+=1
            if not np.isfinite(z[i]) or z[i]*d<=0 or k>=lim: c=0.
        elif np.isfinite(z[i]) and abs(z[i])>th: d=np.sign(z[i]);c=sg*d;k=0
        w[i]=c
    return w
e,y0,bad,R2=split()
def score(x): s=pd.Series(x);a=s.rolling(4,min_periods=4).sum();return (a/a.rolling(K,min_periods=int(K*.8)).std().shift()).values
Z={'金だけの分':score(e),'比較用 金そのもの':score(y0)};W={(k,sg):hold(z,sg,8,2.) for k,z in Z.items() for sg in(-1.,1.)}
def sc(a): w=W[a[0]];j=96*a[1];y=r15.day(r13.pnl(np.concatenate([np.zeros(j),w[:-j]]) if j else w)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);T=n(R0)+n(grid(r3,b3)[0]);t0=f(r15.day(T));G={k:f(r15.day(r13.pnl(w)[0])) for k,w in W.items()};print('今の組',t0,'\n欠けた節目',bad,'説明できる割合',round(R2,3))
    dy=pd.Series(1,index=pd.DatetimeIndex(M.day.values))
    with ProcessPoolExecutor(4) as P:
        for k,w in W.items():
            r,_,c=r13.pnl(w);y=r15.day(r);g=G[k];en=np.where((w!=0)&(np.append(0,w[:-1])!=w))[0];q=dy.iloc[en];cn=sum(len(q[a:z]) for a,z in(SG['選1'],SG['選2']));X=np.array(list(P.map(sc,[(k,j) for j in range(101)],chunksize=5)));p=(X[1:,0]<X[0,0]).mean();c0=G[('比較用 金そのもの',k[1])];t=f(r15.day(T+n(r)))
            w0=r13.pnl(w)[0].sum();ok=k[0][0]!='比' and g['選1']>0 and g['選2']>0 and p>=.95 and cn>=20 and g['選1']>c0['選1'] and g['選2']>c0['選2']
            print(k[0],'戻る' if k[1]<0 else '続く','建てた',len(en),'選ぶ2区間',cn,g,'順位',round(p*100),round((X[1:,1]<X[0,1]).mean()*100),'今の組との相関',round(cut(y).corr(cut(r15.day(T))),2),'\n   足した組',t,('★選'+('★組' if t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 else '')) if ok else '',flush=True)
    print('終了')

"""48巡目: 金の動きを、通貨で説明できる分とできない分に分ける。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r13,r15,r17,r19,r32
from r26 import *
K=2880
def split():
    g=np.diff(np.log(M.p.values.astype(float)),prepend=np.nan);X=np.column_stack([np.diff(np.log(r17.fx(c)),prepend=np.nan) for c in('eurusd','gbpusd','audusd','usdchf','usdjpy')]);ok=np.isfinite(g)&np.isfinite(X).all(1);A=np.where(ok[:,None],np.column_stack([np.ones(len(g)),X])*100,0);A[ok,0]=1;y=np.where(ok,g*100,0)
    cs=lambda z:np.concatenate([np.zeros((1,)+z.shape[1:]),np.cumsum(z,0)]);S=cs(A[:,:,None]*A[:,None,:]);T=cs(A*y[:,None]);E=np.full(len(g),np.nan);B=np.full((len(g),5),np.nan)
    for i in range(K,len(g)): b=np.linalg.solve(S[i]-S[i-K],T[i]-T[i-K]);B[i]=b[1:];E[i]=(A[i,1:]@b[1:]) if ok[i] else 0.
    k=np.isfinite(E);ex=np.where(k,np.cumsum(np.where(k,E,0)),np.nan);rs=np.where(k,np.cumsum(np.where(k,y-E,0)),np.nan);return ex,rs,np.where(k,np.cumsum(np.where(k,y,0)),np.nan),B,(~ok).sum(),1-np.nanvar(y[k]-E[k])/np.nanvar(y[k])
ex,rs,al,B,bad,R2=split();avg=lambda x:np.mean([r17.latch(x,n) for n in r19.NS],0);W={'比較用 金そのもの':avg(al),'説明できない分':avg(rs),'説明できる分':avg(ex)}
def sc(a): w=W[a[0]];j=96*a[1];y=r15.day(r13.pnl(np.concatenate([np.zeros(j),w[:-j]]) if j else w)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);T=n(R0)+n(grid(r3,b3)[0]);t0=f(r15.day(T));print('今の組',t0,'\n欠けた節目',bad,'説明できる割合',round(R2,3),'係数の年ごとの中央\n',pd.DataFrame(B,columns=['EUR','GBP','AUD','CHF','JPY']).groupby(pd.to_datetime(M.day.values).year).median().round(2).to_string())
    with ProcessPoolExecutor(4) as P:
        for k,w in W.items():
            r,_,c=r13.pnl(w);y=r15.day(r);g=f(y);X=np.array(list(P.map(sc,[(k,j) for j in range(101)],chunksize=5)));p=(X[1:,0]<X[0,0]).mean();t=f(r15.day(T+n(r)));ok=k[0]!='比' and g['選1']>0 and g['選2']>0 and p>=.95
            print(k,'変わった回数',c,g,'順位',round(p*100),round((X[1:,1]<X[0,1]).mean()*100),'今の組との相関',round(cut(y).corr(cut(r15.day(T))),2),'\n   足した組',t,('★選'+('★組' if t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 else '')) if ok else '',flush=True)
    print('終了')

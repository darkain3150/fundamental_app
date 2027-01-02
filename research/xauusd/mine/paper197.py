"""197巡目の付録: 論文(arXiv 2511.08571v1)の約定の置き方の確認。候補にしない。日足だけ、見るのは A・B の期間だけ"""
import sys,os
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../../fx',H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,case188 as k8
from drv196 import nyday
def daily():
    o=[]
    for S in'AB':
        B=k8.load(S,15);d=nyday(B.ms);g=pd.DataFrame(dict(c=B.a[3],h=B.a[1],l=B.a[2]),index=d).groupby(level=0);x=g.agg(dict(c='last',h='max',l='min'));o.append(x[(g.size()>=60)&(x.index.dayofweek<5)])
    x=pd.concat(o);return x[~x.index.duplicated()].sort_index()
def run(x,L,W):
    """持ち高 w[t]: t 日の終値までで決めた量。建値-2ATR・最高値-1.5ATR・30日・勢いが消えたら0"""
    c=x.c;y=np.log(c);u=y.ewm(span=L,adjust=False).mean().diff();z=((u-u.rolling(W).mean())/u.rolling(W).std()).clip(-3,3);p=(.6*(z+3)/6+.4*(c>c.shift(50))).where(z.notna());r=c.pct_change();s=r.pow(2).ewm(alpha=.06,adjust=False).mean().pow(.5);v=np.minimum(2,.15/252**.5/s)*((p-.5)/.5).clip(0,1)
    a=pd.concat([x.h-x.l,(x.h-c.shift()).abs(),(x.l-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean();C,A,P,U,V=(k.values for k in(c,a,p,u,v));w=np.zeros(len(C));on=False;e=k=0.;n=0;q=0
    for t in range(len(C)):
        if on:
            k=max(k,C[t]);n+=1
            if C[t]<=e-2*A[t] or C[t]<=k-1.5*A[t] or n>=30 or 1-P[t]>.5: on=False
        elif P[t]>=.52 and U[t]>0 and A[t]>0: on=True;e=k=C[t];n=0;q+=1
        w[t]=V[t] if on and np.isfinite(V[t]) else 0.
    return pd.Series(w,x.index),r,q
if __name__=='__main__':
    x=daily();print('日数',len(x),x.index[0].date(),x.index[-1].date(),'最大の空き(日)',int(x.index.to_series().diff().dt.days.max()));sh=lambda v:round(float(v.mean()/v.std()*252**.5),2)
    for W in(250,2400):
        for L in(5,10,20):
            w,r,q=run(x,L,W);k=.00007/2;o=[]
            for nm,lag in(('決めた日の値動きを付ける',0),('翌日の値動きを付ける(正しい)',1),('1日遅れ',2)):
                v=w.shift(lag).fillna(0);y=v*r-k*(v-v.shift().fillna(0)).abs()
                for a,b in(('2006','2014'),('2015','2021')):
                    if W==2400 and a=='2006': continue
                    o.append((nm,a+'〜'+b,sh(y[a:b]),round(float(np.corrcoef(y[a:b],r[a:b].fillna(0))[0,1]),2)))
            print('平均の窓',W,'長さ',L,'回数',q,o)

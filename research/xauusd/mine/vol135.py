"""135巡目: 値幅の物差しを早いものへ替える。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_path,cells,judge
from score import Box
B=Box(rb_path.M+'lex3_tmp.npz');w=judge.cand2(B);sr=lambda y:y.mean(-1)/y.std(-1)*252**.5;u=pd.DatetimeIndex(pd.to_datetime(B.ms,unit='ms',utc=True)).tz_convert('America/New_York').tz_localize(None);day=(u+pd.Timedelta('7h')).normalize().values
def mult(x,N,b,day):
    o=np.full(len(x),np.nan)
    for q in np.unique(b):
        r=np.flatnonzero(b==q);d=day[r];f=np.flatnonzero(np.r_[True,d[1:]!=d[:-1]]);p=pd.Series(x[r][f].astype(float));v=(p.diff()**2).ewm(alpha=.06,min_periods=20).mean()**.5;z=pd.Series(N[r][f])/v;z=z.replace([np.inf,0],np.nan);m=(z/z.rolling(250,min_periods=60).mean()).values;o[r]=np.repeat(m,np.diff(np.r_[f,len(r)]))     # 日の最初の節目の値段は前日の終わりの値
    return o
m=mult(B.x,B.N,B.b,day);r=np.flatnonzero(B.b==1);bad=sum(int((~np.isclose(mult(B.x[r[:c]],B.N[r[:c]],B.b[r[:c]],day[r[:c]]),m[r[:c]],equal_nan=True)).sum()) for c in(9001,20345,len(r)-777))
M1=np.where(np.isnan(m),1.,m);print('先読みの食い違い',bad,'倍率 1%・50%・99%・最大',np.nanpercentile(m,[1,50,99,100]).round(2),'欠け',np.isnan(m).mean().round(3))
def pnl(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g-k
a,b=pnl(w),pnl(w*M1);ok=np.bincount(B.di,np.isnan(m),minlength=B.nd)==0;P=[B.wk&ok&(B.db==i) for i in range(3)]+[B.wk&ok];dd=lambda y:(np.maximum.accumulate(np.cumsum(y))-np.cumsum(y)).max();rng=np.random.default_rng(135)
for n,p in zip(('s1','s2','s3','全部'),P):
    A,C=a[p]/a[p].std(),b[p]/b[p].std();k=len(A)//5;X,Y=A[:k*5].reshape(k,5),C[:k*5].reshape(k,5);I=rng.integers(k,size=(2000,k));d=sr(Y[I].reshape(2000,-1))-sr(X[I].reshape(2000,-1));print(n,'元',sr(A).round(3),'替えた形',sr(C).round(3),'差',(sr(C)-sr(A)).round(3),'0以下の割合%',(d<=0).mean()*100,'差の誤差',d.std().round(3),'最大下落(揺れの倍数)',dd(A).round(1),dd(C).round(1),'最悪日',A.min().round(1),C.min().round(1))

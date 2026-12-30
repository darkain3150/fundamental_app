"""Which states carry information about net R? Univariate (weekly clustered) and out-of-month models."""
import sys,numpy as np,pandas as pd,lightgbm as lgb
from feat import *
from sklearn.linear_model import Ridge
M=mkt();out=[]
def ct(x,w):a=pd.Series(np.asarray(x)).groupby(np.asarray(w)).sum();return a.sum()/np.sqrt((a**2).sum())
for stop,H in ((.5,24),(1.,72),(2.,120)):
    T,F,E=table(M,stop,H);print(f'\n### stop {stop} ATR, max {H}h (rows {len(T)}): average net R of a random entry {T.y.mean():+.4f}')
    r=[]
    for f in F:
        x=T[f];s=np.sign(x) if x.nunique()<12 else np.where(x>x.quantile(.8),1,0);k=np.asarray(s)>0;y=T.y[k]-T.y.mean();a=y.mean();r.append((f,k.sum(),T.y[k].mean(),ct(y,T.w[k]),*(T.y[k&np.isin(T.m,g)].mean() for g in ((1,2,3),(4,5,6),(7,8,9)))))
    R=pd.DataFrame(r,columns=['with-direction state (top 20%)','n','netR','t','Q1','Q2','Q3']).sort_values('t');print(pd.concat([R.head(9),R.tail(9)]).round(3).to_string())
    X=T[F+E].fillna(0).to_numpy();P={}
    for scheme in ('walk-forward','leave-month-out'):
        for nm in ('ridge','gbm'):
            pr=np.full(len(T),np.nan)
            for m in range(4 if scheme[0]=='w' else 1,10):
                te=(T.m==m).to_numpy();lo,hi=T.i[te].min(),T.i[te].max();tr=((T.i+H<lo) if scheme[0]=='w' else ((T.i+H<lo)|(T.i>hi+H+480))).to_numpy()
                if nm=='ridge':mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9;f=Ridge(alpha=3e4).fit(((X[tr]-mu)/sd).clip(-4,4),T.y[tr]);pr[te]=f.predict(((X[te]-mu)/sd).clip(-4,4))
                else:f=lgb.LGBMRegressor(n_estimators=150,learning_rate=.03,num_leaves=8,min_child_samples=1500,subsample=.5,subsample_freq=1,colsample_bytree=.3,reg_lambda=50,verbose=-1,n_jobs=4,random_state=0).fit(X[tr],T.y[tr]);pr[te]=f.predict(X[te])
            k=~np.isnan(pr);q=pd.Series(pr[k]).groupby(T.m[k].to_numpy()).rank(pct=True).to_numpy();t=T[k];top=q>.95;out.append((stop,H,scheme,nm,np.corrcoef(pr[k],t.y)[0,1],t.y[top].mean(),ct(t.y[top],t.w[top]),' '.join(f'{x:+.2f}' for x in t.y[top].groupby(t.m[top]).mean())))
print('\nout-of-month models: top 5% of candidates');print(pd.DataFrame(out,columns=['stop','H','scheme','model','corr','top5% netR','t','by month']).round(3).to_string())

"""2巡目: 機械学習。決めごとは README.md。使い方: ml.py"""
import numpy as np,pandas as pd,fx,ideas,sys,book
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as H
def table(B):
    D,V=B.D,B.V;n=len(D);F=[((D-D.shift(k))/V/k**.5).values for k in(1,3,5,20,60,120,250)];F.append(((D-D.rolling(20).mean())/V).values);F.append((D.diff().rolling(20).std()/D.diff().rolling(250).std()).values)
    ms=(D.index.values.astype('datetime64[ms]').astype('int64'))+20*3600000;r=np.c_[fx.asof(*fx.fred('DFF',1),ms),np.stack([fx.asof(*fx.fred(fx.RATE[c],60),ms) for c in fx.CUR],1)];q=r[:,1:]-r[:,:1];F.append(q);F.append(np.r_[np.full((120,7),np.nan),q[120:]-q[:-120]])
    S=dict(EUR='DEXUSEU',JPY='DEXJPUS',GBP='DEXUSUK',AUD='DEXUSAL',CAD='DEXCAUS',CHF='DEXSZUS',NZD='DEXUSNZ');o=[]
    for c in fx.CUR: t,v=fx.fred(S[c],8);v=np.log(v)*(-1 if c in('JPY','CAD','CHF') else 1);o.append(fx.asof(t,v,ms)-fx.asof(t,v,ms-5*365*86400000))
    F.append(np.stack(o,1));t,v=fx.fred('NASDAQCOM',2);z=np.full(len(v),np.nan);z[20:]=np.log(v[20:]/v[:-20]);F.append(np.repeat(fx.asof(t,z,ms)[:,None],7,1))
    X=np.stack(F,2);T=np.mean([((D.shift(-k)-D)/V/k**.5).values for k in(1,5)],0);return X,T
def span(B):
    a=(pd.to_datetime(B.ms,unit='ms').normalize().values.astype('datetime64[D]')).astype(int);return [(a[B.b==i].min(),a[B.b==i].max()) for i in np.unique(B.b)]
def fit(X,T,day,name,seed=0):
    ok=np.isfinite(X).all(1)&np.isfinite(T);X,T,day=X[ok],T[ok],day[ok];m,s=X.mean(0),X.std(0)+1e-12;Z=np.clip((X-m)/s,-4,4)
    if name=='ridge':
        y=np.unique(day,return_inverse=True)[1];y=y*5//(y.max()+1);best=min((sum(((T[y==k]-Ridge(a).fit(Z[y!=k],T[y!=k]).predict(Z[y==k]))**2).sum() for k in range(5)),a) for a in(1e1,1e2,1e3,1e4,1e5,1e6))[1];M=[Ridge(best).fit(Z,T)]
    else: M=[H(max_depth=3,learning_rate=.03,max_iter=300,min_samples_leaf=200,early_stopping=False,random_state=i,max_features=.5).fit(Z,T) for i in range(seed,seed+5)]
    def f(Q):
        g=np.isfinite(Q).all(1);o=np.full(len(Q),np.nan);o[g]=np.mean([k.predict(np.clip((Q[g]-m)/s,-4,4)) for k in M],0);return o
    return f
def main():
    Bx={s:fx.Box(s) for s in 'AB'};P={s:table(Bx[s]) for s in 'AB'};G={s:book.gold(s)[Bx[s].wk] for s in 'AB'};rng=np.random.default_rng(3)
    def rows(s):
        d=Bx[s].Dt;k=np.zeros(len(d),bool)
        for a,b in span(Bx[s]): k|=(d>=a)&(d<b-7)
        return k
    def trade(s,f):
        X=P[s][0];o=f(X.reshape(-1,X.shape[2])).reshape(X.shape[:2]);return o,Bx[s]
    for name in('ridge','boost'):
        for a,b in('AB','BA'):
            X,T=P[a];k=rows(a);d=np.repeat(Bx[a].Dt[k],7)
            def go(T_):
                f=fit(X[k].reshape(-1,X.shape[2]),T_[k].ravel(),d,name);sd=np.nanstd(f(X[k].reshape(-1,X.shape[2])))+1e-12;o,B=trade(b,f);w=ideas.size(B,B.daily(np.clip(o/sd/2,-1,1)));return B,w
            B,w=go(T);g,c,r=B.account(w,parts=True);y=(g-c+r).sum(1);h=y[B.wk];z=G[b];d2=[round(book.sr(z/z.std()+v*h/h.std())-book.sr(z),3) for v in(.25,.5,1)]
            print(name,a+'で学習→'+b,'費用前',B.sr(g.sum(1)),'費用後',B.sr(y),'金との相関',round(float(np.corrcoef(h,z)[0,1]),2),'足した差',d2,flush=True)
            N=[];n=k.sum()
            for _ in range(50 if name=='ridge' else 12):
                T2=T.copy();T2[k]=np.roll(T[k],int(rng.integers(250,n-250)),0);B,w=go(T2);N.append(book.sr(B.account(w)[B.wk]))
            print('  ずらした世界の費用後 中央',round(float(np.median(N)),2),'95%点',round(float(np.quantile(N,.95)),2),'位置',round(float(np.mean(np.array(N)<book.sr(h)))*100,1),flush=True)
if __name__=='__main__': main()

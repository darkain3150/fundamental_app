"""218巡目: 似た国どうしのクロスの戻り。決めごとは ../xauusd/TICK_RESULTS.md。使い方: near218.py"""
import os,sys,numpy as np,pandas as pd;H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import fx
W=fx.W;yr=lambda y:y.mean()/y.std()*252**.5;te=lambda y:y.mean()/y.std()*len(y)**.5
def rate(c,d): t,v=fx.fred(fx.RATE[c],1 if c=='USD' else 60);i=np.searchsorted(t,d.values.astype('datetime64[ms]').astype('int64'),'right')-1;assert (i>=0).all();return v[i]
def one(c):
    t,b,a=fx.raw(c,[y for y in range(2005,2026) if os.path.exists(f"{W}fxm5/{c}_{y}.npz")]);ms=pd.to_datetime(t*60000,unit='ms');h=(ms.hour==12);q=(a[:,0]-b[:,0])[h];sp=pd.Series(q,ms[h]).groupby(ms[h].year).quantile(.9)
    i=np.flatnonzero(h&(np.r_[True,ms[1:].date!=ms[:-1].date]|np.r_[True,~h[:-1]]));i=i[i+1<len(t)];d=ms[i].normalize();m=(a+b)/2;s=pd.Series(m[i,0],d);x=pd.Series(m[i+1,0],d);ok=d.dayofweek<5;s,x=s[ok],x[ok]   # s: 12:00の始値(合図)、x: 次の足の始値(約定)
    assert s.index.is_unique;l=np.log(s);z=(l-l.rolling(60).mean())/l.rolling(60).std();sg=l.diff().rolling(60).std();T=(-z/2).clip(-1,1).values;w=np.zeros(len(s));cur=0.
    for k in range(len(s)):
        if T[k]==T[k] and abs(T[k]-cur)>.25: cur=T[k]
        w[k]=cur
    w=w/sg.values;w=np.where(np.isfinite(w),w,0);pip=1e-4;cost=(sp.reindex(s.index.year).values/2+.5*pip)/x.values;r=np.r_[np.diff(np.log(x.values)),0];dw=np.abs(np.diff(w,prepend=0));gap=np.r_[np.diff(s.index.values).astype('timedelta64[D]').astype(int),1];ca=(rate(c[:3].upper(),s.index)-rate(c[3:].upper(),s.index))/36500*gap
    return pd.DataFrame(dict(g=w*r,n=w*r-dw*cost+np.minimum(w*ca,0),f=w*r-dw*cost,dw=dw*sg.fillna(0).values,sp=sp.reindex(s.index.year).values/pip),s.index)
if __name__=='__main__':
    C=['audnzd','eurgbp','eurchf'];D={c:one(c) for c in C};P=pd.concat({c:D[c].n for c in C},axis=1).dropna();G=pd.concat({c:D[c].g for c in C},axis=1).dropna();print('広がり90%点(pips) 2023・2025',{c:D[c].sp.groupby(D[c].index.year).first().loc[[2023,2025]].round(2).tolist() for c in C},'売買/年',{c:round(float(D[c].dw.mean()*252),1) for c in C})
    RG=dict(前=('2021-10-01','2024-01-01'),後=('2024-01-01','2026-01-01'),合=('2021-10-01','2026-01-01'),古1=('2006-01-01','2015-01-01'),古2=('2015-01-01','2021-10-01'))
    for n,(a,b) in RG.items():
        k=(P.index>=a)&(P.index<b);print(n,'費用前',round(yr(G[k].mean(axis=1)),2),'費用後',round(yr(P[k].mean(axis=1)),2),'÷誤差',round(te(P[k].mean(axis=1)),2),'組ごと 前/後',{c:(round(yr(G[c][k]),2),round(yr(P[c][k]),2)) for c in C})
    Z=np.load(W+'a214.npz');y=P.mean(axis=1)
    for S in'AB':
        d=pd.to_datetime(Z[S+'_ud'],unit='D')[Z[S+'_wk']];k=Z[S+'_wk'];c=pd.Series(Z[S+'_c'][k]+.5*Z[S+'_y'][k],d) if len(Z[S+'_c'])==len(k) else None;v=y.reindex(d).fillna(0);c3=c/c.std();t=c3+.5*v/v.std();m=lambda q:q.groupby(q.index.to_period('M')).sum();lo=m(c3)<0
        print(S,'候補3',round(yr(c3),2),'相関 日',round(c3.corr(v),2),'月',round(m(c3).corr(m(v)),2),'足すと',round(yr(t),2),'候補3が負けた月の損益の平均(1日の揺れ)',round(float((m(v)/v.std())[lo].mean()),2),int(lo.sum()),'か月')

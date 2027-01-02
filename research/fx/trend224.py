"""224巡目: 28組の遅い流れ。費用と約定は near218.py と同じ。決めごとは ../xauusd/TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd;H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import fx;from near218 import rate,yr,te
from concurrent.futures import ProcessPoolExecutor
W=fx.W;AL=sorted({f.split('_')[0] for f in os.listdir(W+'fxm5') if f.endswith('.npz') and len(f.split('_')[0])==6})
def one(c):
    t,b,a=fx.raw(c,[y for y in range(2005,2026) if os.path.exists(f'{W}fxm5/{c}_{y}.npz')]);ms=pd.to_datetime(t*60000,unit='ms');h=(ms.hour==12);sp=pd.Series((a[:,0]-b[:,0])[h],ms[h]).groupby(ms[h].year).quantile(.9)
    i=np.flatnonzero(h&(np.r_[True,ms[1:].date!=ms[:-1].date]|np.r_[True,~h[:-1]]));i=i[i+1<len(t)];d=ms[i].normalize();m=(a+b)/2;s=pd.Series(m[i,0],d);x=pd.Series(m[i+1,0],d);ok=d.dayofweek<5;s,x=s[ok],x[ok];assert s.index.is_unique
    l=np.log(s);sg=l.diff().rolling(60).std();T=(sum(np.sign(l-l.shift(n)) for n in(20,60,250))/3).values;w=np.zeros(len(s));cur=0.
    for k in range(len(s)):
        if T[k]==T[k] and abs(T[k]-cur)>.5: cur=T[k]
        w[k]=cur
    w=w/sg.values;w=np.where(np.isfinite(w),w,0);pip=1e-2 if c.endswith('jpy') else 1e-4;cost=(sp.reindex(s.index.year).values/2+.5*pip)/x.values;r=np.r_[np.diff(np.log(x.values)),0];dw=np.abs(np.diff(w,prepend=0));gap=np.r_[np.diff(s.index.values).astype('timedelta64[D]').astype(int),1];ca=(rate(c[:3].upper(),s.index)-rate(c[3:].upper(),s.index))/36500*gap
    return c,pd.DataFrame(dict(g=w*r,n=w*r-dw*cost+np.minimum(w*ca,0),f=w*r-dw*cost+w*ca,dw=dw*sg.fillna(0).values),s.index)
if __name__=='__main__':
    assert len(AL)==28,AL
    with ProcessPoolExecutor(3) as Q: D=dict(Q.map(one,AL))
    M=lambda k,C:pd.concat({c:D[c][k] for c in C},axis=1).mean(axis=1);US=[c for c in AL if 'usd' in c];CR=[c for c in AL if 'usd' not in c]
    print('売買/年',round(float(np.mean([D[c].dw.mean()*252 for c in AL])),1))
    for n,(a,b) in dict(前=('2021-10-01','2024-01-01'),後=('2024-01-01','2026-01-01'),合=('2021-10-01','2026-01-01'),古1=('2006-01-01','2015-01-01'),古2=('2015-01-01','2021-10-01')).items():
        print(n,{nm:dict(前=round(yr(M('g',C)[a:b][:-1]),2),後=round(yr(M('n',C)[a:b][:-1]),2),誤差比=round(te(M('n',C)[a:b][:-1]),2),受取あり=round(yr(M('f',C)[a:b][:-1]),2)) for nm,C in(('28組',AL),('対ドル',US),('クロス',CR))})
    Z=np.load(W+'a214.npz');y=M('n',AL);m=lambda q:q.groupby(q.index.to_period('M')).sum()
    for S in'AB':
        k=Z[S+'_wk'];d=pd.to_datetime(Z[S+'_ud'],unit='D')[k];c=pd.Series(Z[S+'_c'][k]+.5*Z[S+'_y'][k],d);v=y.reindex(d).fillna(0);c3=c/c.std();t=c3+.5*v/v.std();print(S,'候補3',round(yr(c3),2),'相関 日',round(c3.corr(v),2),'月',round(m(c3).corr(m(v)),2),'足すと',round(yr(t),2))

"""220巡目: 株の急落の翌日の午前に金を売る。決めごとは TICK_RESULTS.md。使い方: margin220.py"""
import os,sys;sys.argv=['x'];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,recent,feat
d=recent.all_();d=d[d.ms>=recent.T('2018-01-01')].reset_index(drop=True);ny=pd.to_datetime(d.ms,unit='ms',utc=True).dt.tz_convert('America/New_York');d['d']=ny.dt.tz_localize(None).dt.normalize();d['t']=ny.dt.hour*60+ny.dt.minute
tt,v=feat.hour('usa500idxusd');days=pd.DatetimeIndex(sorted(d.d[(d.t==600)].unique()));days=days[days.dayofweek<5]
c16=(days+pd.Timedelta('16h')).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[ms]').astype('int64')
j=np.searchsorted(tt,c16,'right')-1;age=(c16-np.asarray(tt)[j])/36e5;s=pd.Series(np.where(age<=2,v.values.astype(float)[j],np.nan),days);ch=s/s.shift()-1
i=np.searchsorted(d.ms.values,c16)-1;g=pd.Series(d.c.values[i],days);up=g>g.rolling(60).mean()
R=[]
for dd,x in d[(d.t>=510)&(d.t<=720)].groupby('d'):
    if dd not in days: continue
    k=days.get_loc(dd)
    if k<61 or not np.isfinite(ch.iloc[k-1]): continue
    e=x[(x.st==0)&(x.t<=630)]
    if len(e)==0 or not (x.t==720).any(): continue
    e0=e.iloc[0];N=e0.N;y=x[(x.t>=e0.t)&(x.t<720)];hit=y.h>=e0.o+N;px=x[x.t==720].o.iloc[0]
    if hit.any(): b=y[hit].iloc[0];px=max(e0.o+N,b.o)
    R.append((dd,ch.iloc[k-1],up.iloc[k-1],(e0.o-px)/N,hit.any()))
r=pd.DataFrame(R,columns=['d','ch','up','g','sl']);r['n']=r.g-.0172
def show(nm,q):
    o=[]
    for a,b in(('2021-10-01','2024-01-01'),('2024-01-01','2026-01-01'),('2021-10-01','2026-01-01'),('2018-01-01','2021-10-01')):
        x=r[q&(r.d>=a)&(r.d<b)];n=len(x);o.append(f'{n}回 前{x.g.mean()*100:.1f} 後{x.n.mean()*100:.1f} ÷{x.n.mean()/x.n.std()*n**.5:.2f} 最小{2*x.n.std()/n**.5*100:.1f}')
    print(nm,' | '.join(o))
dn=r.ch<=-.015;ur=r.ch>=.015;print('1回の平均(値幅Nの%)。前・後=費用前・後。A | B | A+B | 2018〜2021-09','日数',len(r),'株の値なし',int(ch.isna().sum()),'損切り',int(r.sl.sum()))
show('①急落・金が上',dn&r.up);show('②急落・金が下',dn&~r.up);show('③急騰',ur);show('④ほかの日',~dn&~ur)
w=(r.d>='2021-10-01');a,b=r.n[w&dn&r.up],r.n[w&~dn&~ur];print('①-④ の差',round((a.mean()-b.mean())*100,1),'÷誤差',round((a.mean()-b.mean())/(a.var()/len(a)+b.var()/len(b))**.5,2))

"""Market structure by half-year, volatility-normalised. No strategy results. usage: python structure.py OLD MID NEW"""
import sys,pandas as pd,numpy as np
O,Mi,N=sys.argv[1:4];d=pd.concat([pd.read_pickle(x+'/m1.pkl') for x in (O,Mi,N)],ignore_index=True);assert d.ts.is_monotonic_increasing and d.ts.is_unique
t=d.ts;day=t.dt.normalize();g=d.groupby(day);D=pd.DataFrame(dict(o=g.o.first(),h=g.h.max(),l=g.l.min(),c=g.c.last(),n=g.size()));D['atr']=(D.h-D.l).rolling(10,min_periods=5).mean().shift()
print('days',len(D),'short days',(D.n<1200).sum(),'first/last',D.index[0].date(),D.index[-1].date(),'2022-23 first bar',t[t.dt.year==2022].dt.strftime('%H:%M').groupby(day).first().value_counts().head(2).to_dict())
D['r']=np.log(D.c).diff();D['z']=D.r/(D.atr/D.c.shift());D['body']=(D.c-D.o).abs()/(D.h-D.l);D['sbody']=(D.c-D.o)/D.atr;D['relr']=(D.h-D.l)/D.atr
x=d.set_index('ts').c.resample('15min').last().dropna();rr=np.log(x).diff();rr[pd.Series(x.index,index=x.index).diff()>pd.Timedelta('16min')]=np.nan
a=D.atr/D.c.shift();rn=rr/a.reindex(rr.index.normalize()).to_numpy()
def vr(q,k):
    q=q.dropna().to_numpy();s=np.convolve(q-q.mean(),np.ones(k),'valid');return s.var()/(k*q.var())
P=lambda i:[f'{a.year}H{1+(a.month>6)}' for a in i]
D['p']=P(D.index);rows=[]
for p,q in D.groupby('p'):
    m=rn[np.array(P(rn.index))==p];hr=m.index.hour+m.index.minute/60;v=(m**2);w=lambda a,b:v[(hr>=a)&(hr<b)].sum()/v.sum()
    rows.append(dict(p=p,price=q.c.mean(),atr=q.atr.mean(),atr_pct=(q.atr/q.c).mean()*100,cost_atr_pct=40/q.atr.mean(),ret_pct=100*(q.c.iloc[-1]/q.o.iloc[0]-1),up=(q.r>0).mean(),drift_z=q.z.mean(),ac1=q.z.autocorr(1),body=q.body.mean(),relr_sd=q.relr.std(),kurt15=m.kurt(),VR15m_1h=vr(m,4),VR15m_4h=vr(m,16),VRday5=vr(q.z,5),volAsia=w(1,9),volLon=w(9,15),volUS=w(15,24)))
r=pd.DataFrame(rows).set_index('p');pd.set_option('display.width',240);print(r.round(3).to_string())

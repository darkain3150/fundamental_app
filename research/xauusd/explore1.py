import pandas as pd,numpy as np
S=__import__('os').environ['XAU_WORK'].rstrip('/')+'/'
d=pd.read_parquet(S+'XAUUSD_u.pq').set_index('srv'); d=d[:'2024-12-31']
h=d.resample('1h').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna()
r=(h.c/h.o-1)*1e4; y=r.index.year; H=r.index.hour
t=pd.DataFrame({(yy,k):getattr(r[y==yy].groupby(H[y==yy]),k)() for yy in (2023,2024) for k in ('mean','std','count')})
o=pd.DataFrame({yy:t[(yy,'mean')] for yy in (2023,2024)}); 
for yy in (2023,2024): o['t%d'%yy]=t[(yy,'mean')]/t[(yy,'std')]*np.sqrt(t[(yy,'count')])
print('hourly bps (server hour), cost ~ %.1f bps'%(0.4/2100*1e4)); print(o.round(2).T.to_string())
# autocorr at horizons / trend: sign of past k-hour return -> next m-hours, vol normalised
c=h.c; lr=np.log(c).diff(); vol=lr.ewm(span=120).std()
print('corr past k h vs next m h, (t via non-overlap approx)')
for k in (1,2,4,8,24,72,120,240,480):
    row=[]
    for m in (1,4,8,24,72,120):
        p=(np.log(c).diff(k)/vol/np.sqrt(k)); f=(np.log(c).shift(-m)-np.log(c))/vol/np.sqrt(m); q=pd.concat([p,f],axis=1).dropna(); cc=q.corr().iloc[0,1]; row.append('%.3f(%.1f)'%(cc,cc*np.sqrt(len(q)/m)))
    print(k,row)
D=d.resample('1D').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna(); rd=np.log(D.c).diff(); w=rd.groupby(D.index.dayofweek).agg(['mean','std','count']); w['t']=w['mean']/w['std']*np.sqrt(w['count']); print((w).round(4)); print('daily drift ann',rd.mean()*252,'vol',rd.std()*252**.5)

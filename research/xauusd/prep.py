import pandas as pd,numpy as np
S=__import__('os').environ['XAU_WORK'].rstrip('/')+'/'
for s in ['XAUUSD','XAGUSD','USDJPY']:
    d=pd.read_parquet(S+s+'.pq').sort_index(kind='stable')
    k=d.index.duplicated(keep=False)
    if k.any(): print(s,'dups',d[k].head(6).to_string()); print('identical', d[k].reset_index().duplicated(keep='first').sum()); d=d[~d.index.duplicated()]
    ny=(d.index-pd.Timedelta(hours=7)).tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT')
    print(s,'NaT',ny.isna().sum()); d=d[~ny.isna()]; ny=ny[~ny.isna()]
    d.insert(0,'utc',ny.tz_convert('UTC').tz_localize(None)); d.index.name='srv'; d.reset_index().to_parquet(S+s+'_u.pq'); print(d.utc.is_monotonic_increasing,len(d))
# release check: abnormal range minute at 8:30ET by month, winter/summer/US-EU mismatch weeks
d=pd.read_parquet(S+'XAUUSD_u.pq'); d['r']=(d.h-d.l)/d.c*1e4
for nm,a,b in [('mar24 mismatch','2024-03-11','2024-03-29'),('oct24 mismatch','2024-10-28','2024-11-01'),('jan24','2024-01-02','2024-01-31'),('jul24','2024-07-01','2024-07-31')]:
    x=d[(d.srv>=a)&(d.srv<=b+' 23:59')]; g=x.groupby(x.srv.dt.strftime('%H:%M')).r.mean(); print(nm,g.nlargest(4).round(1).to_dict())

"""External views as permissions for the short-term logics. Value of the last official day strictly before the trading day (publication lags already inside ext.py)."""
from bk import *;import lf27
O={}
for f,d in lf27.H.items():
    for n,s in d.items():
        s=s.where(lf27.L.notna());a=s.sub(s.mean(axis=1),axis=0);a=a.div(a.std(axis=1)+1e-12,axis=0).fillna(0);k=np.searchsorted(a.index,pd.DatetimeIndex(lv.ud),side='left')-1;O[n]=(f,a.to_numpy()[k])
pd.to_pickle(O,S+'/sig4x.pkl');print(YEAR,len(O),RD.shape,MK,'yearly gap USDJPY',RD[:,PAIRS.index('USDJPY')].mean().round(4),'AUDJPY',RD[:,PAIRS.index('AUDJPY')].mean().round(4))

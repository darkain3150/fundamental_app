import numpy as np,pandas as pd
from panel import PAIRS,CC
import costs as C
class Mkt:
    def __init__(s,path,sp_mult=1.,extra=0.,end=None,panel=None):
        z=panel or dict(np.load(path));t=pd.DatetimeIndex(z['t']);k=slice(None) if end is None else t<np.datetime64(end)
        s.t=t[k];s.o,s.h,s.l,s.c=[np.ascontiguousarray(z[x][k]) for x in 'ohlc'];s.real=z['real'][k];s.P=PAIRS;T=s.t;n=len(T)
        s.pip=np.array([C.pip(p) for p in PAIRS]);s.sp=(np.array([C.SPREAD[p] for p in PAIRS])*sp_mult+extra)*s.pip;s.sl=C.SLIP*s.pip
        s.b1=np.array([CC.index(p[:3]) for p in PAIRS]);s.b2=np.array([CC.index(p[3:]) for p in PAIRS]);s.jc=np.array([-1 if p[3:]=='JPY' else PAIRS.index(p[3:]+'JPY') for p in PAIRS])
        hr=T.floor('h');new=np.r_[True,hr[1:]!=hr[:-1]];s.hs=np.flatnonzero(new);hi=np.cumsum(new)-1;s.hb=np.where(new,hi-1,-1);s.hb[0]=-1;s.HT=hr[new]
        d=T.normalize();ud=pd.DatetimeIndex(d.unique());off=np.array([pd.Timestamp(x.date()).tz_localize('America/New_York').utcoffset().total_seconds()/3600+7 for x in ud]);oi=pd.Series(off,ud).reindex(d).to_numpy()
        s.day=((T-pd.to_timedelta(oi,unit='h')).normalize().asi8)//(T[:1].normalize().asi8*0+pd.Timedelta('1D').value//(1 if T.unit=='ns' else 1000 if T.unit=='us' else 10**6 if T.unit=='ms' else 10**9))
        nd=np.r_[False,d[1:]!=d[:-1]];pw=np.r_[0,T.dayofweek[:-1]];s.nite=np.where(nd,np.where(pw==2,3,1),0)     # Wednesday close books 3 nights
        s.fri=np.asarray((T.dayofweek==4)&(T.hour>=22));s.bad=np.asarray((T.hour==23)|(T.hour<1)|((T.dayofweek==4)&(T.hour>=20)))
        s.mon=T.strftime('%Y-%m').to_numpy();s.ms,b=np.unique(s.mon,return_index=True);s.b=np.append(b,n)
        s.sw={y:np.array([[C.swap(p,y,D) for p in PAIRS] for D in (1,-1)]) for y in (2024,2025,2026)}
        st=s.hs;en=np.append(st[1:],n)-1;s.H=dict(o=s.o[st],h=np.maximum.reduceat(s.h,st),l=np.minimum.reduceat(s.l,st),c=s.c[en])
        g=pd.DataFrame(s.h).groupby(d).max()-pd.DataFrame(s.l).groupby(d).min();a=g.rolling(10,min_periods=5).mean().shift();s.AT=a.reindex(s.HT.normalize()+pd.Timedelta(0)).to_numpy()
        # AT[H] is used at the open after H1 bar H: same calendar day's value (prior days only)

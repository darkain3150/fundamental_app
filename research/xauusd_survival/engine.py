"""M1 engine. Data = Bid. Spread 0.30, slippage 0.05 per fill. SL is checked before TP in a bar (worst case)."""
import numpy as np,pandas as pd
from numba import njit
SP,SL_=0.30,0.05
def load(R,a,b):
    d=pd.read_pickle(R+'/m1.pkl');return d[(d.ts>=a)&(d.ts<b)].reset_index(drop=True)
@njit(cache=True)
def sim(o,h,l,c,ei,ed,etype,epx,esl,etp,exp,xt,trail,be):
    """orders sorted by bar index ei (first bar at which the order is live). etype 0 market,1 stop
    esl/etp/trail/be = $ distances (0=off); exp=last bar for pending fill; xt=forced exit bar (at open).
    one position at a time. returns fill bar, exit bar, dir, pnl($/oz), sl dist, entry, order id"""
    n=len(ei);N=len(o);out=np.zeros((n,7));k=0;busy=-1
    F=np.full(n,1<<60);P=np.zeros(n)
    for j in range(n):                      # pass 1: when would each order fill on its own?
        i=ei[j];D=ed[j]
        if i>=N: continue
        if etype[j]==0: F[j]=i;P[j]=o[i]+(SP+SL_ if D>0 else -SL_)
        elif etype[j]==2:                       # limit: must trade through the level, no slippage
            for q in range(i,min(exp[j]+1,N)):
                if D>0 and l[q]+SP<epx[j]: F[j]=q;P[j]=min(epx[j],o[q]+SP);break
                if D<0 and h[q]>epx[j]: F[j]=q;P[j]=max(epx[j],o[q]);break
        else:
            for q in range(i,min(exp[j]+1,N)):
                if D>0 and h[q]+SP>=epx[j]: F[j]=q;P[j]=max(epx[j],o[q]+SP)+SL_;break
                if D<0 and l[q]<=epx[j]: F[j]=q;P[j]=min(epx[j],o[q])-SL_;break
    for j in np.argsort(F,kind='mergesort'): # pass 2: strictly chronological by fill -> no lookahead between OCO legs
        f=F[j]
        if f>=N: break
        if f<=busy: continue
        D=ed[j];p=P[j]
        s=p-D*esl[j];t=p+D*etp[j] if etp[j]>0 else 0.;best=p;ex=-1;x=0.
        for q in range(f,min(xt[j],N-1)+1):
            off=0. if D>0 else SP
            if q>f or etype[j]==0:
                if q>=xt[j]: ex=q;x=o[q]+off-D*SL_;break
                if D*(o[q]+off-s)<=0: ex=q;x=o[q]+off-D*SL_;break
            adv=(l[q] if D>0 else h[q]+SP)
            if D*(adv-s)<=0: ex=q;x=s-D*SL_;break
            fav=(h[q] if D>0 else l[q]+SP)
            if t>0 and D*(fav-t)>=0 and (q>f or etype[j]==0): ex=q;x=t;break
            if D*(fav-best)>0: best=fav
            if trail[j]>0 and D*(best-D*trail[j]-s)>0: s=best-D*trail[j]
            if be[j]>0 and D*(best-p)>=be[j] and D*(p-s)>0: s=p
        if ex<0: ex=min(xt[j],N-1);x=c[ex]+(0. if D>0 else SP)-D*SL_
        out[k,0]=f;out[k,1]=ex;out[k,2]=D;out[k,3]=D*(x-p);out[k,4]=esl[j];out[k,5]=p;out[k,6]=j;k+=1;busy=ex
    return out[:k]
class Mkt:
    def __init__(s,d):
        s.d=d;s.o,s.h,s.l,s.c=[d[x].to_numpy(float) for x in 'ohlc'];s.ts=d.ts
        s.mod=(d.ts.dt.hour*60+d.ts.dt.minute).to_numpy();s.day=d.ts.dt.normalize()
        s.dk=s.day.factorize()[0];s.nd=s.dk.max()+1;s.days=pd.DatetimeIndex(s.day.unique())
        s.month=s.ts.dt.strftime('%Y-%m').to_numpy()
        s.key=s.dk.astype(np.int64)*1440+s.mod
        g=d.groupby(s.dk);s.D=pd.DataFrame(dict(o=g.o.first(),h=g.h.max(),l=g.l.min(),c=g.c.last(),n=g.size()))
        s.D['atr']=(s.D.h-s.D.l).rolling(10,min_periods=5).mean().shift()   # prior days only
        s.atr=s.D.atr.to_numpy()
    def at(s,dk,m): return np.searchsorted(s.key,dk*1440+m)  # first bar at/after
    def rng(s,m0,m1):
        m=(s.mod>=m0)&(s.mod<m1);g=s.d[m].groupby(s.dk[m]);
        return pd.DataFrame(dict(h=g.h.max(),l=g.l.min(),o=g.o.first(),c=g.c.last(),n=g.size())).reindex(range(s.nd))
    def run(s,df):
        """df cols: i,D,type,px,sl,tp,exp,xt,trail,be"""
        df=df.dropna(subset=['i','sl']).sort_values('i',kind='stable');df=df[df.sl>0]
        a=[df[x].to_numpy() if x in df else np.zeros(len(df)) for x in ('i','D','type','px','sl','tp','exp','xt','trail','be')]
        for q in (0,2,6,7):a[q]=a[q].astype(np.int64)
        for q in (1,3,4,5,8,9):a[q]=a[q].astype(float)
        r=sim(s.o,s.h,s.l,s.c,*a);t=pd.DataFrame(r,columns=['f','x','D','pnl','sl','p','j'])
        t['R']=t.pnl/t.sl;t['ts']=s.ts.to_numpy()[t.f.astype(int)];return t
def stat(t,cut=None):
    if len(t)<20:return dict(n=len(t))
    R=t.R;m=t.groupby(t.ts.dt.strftime('%Y-%m')).R.sum();y=t.ts.dt.year
    o=dict(n=len(t),avgR=R.mean(),t=R.mean()/R.std()*len(R)**.5,PF=R[R>0].sum()/-R[R<0].sum(),wr=(R>0).mean(),mpos=(m>0).mean(),mmin=m.min(),msr=m.mean()/m.std())
    h=t.ts.dt.year*10+(t.ts.dt.month>6)
    for k,g in R.groupby(h): o[f'h{k}']=g.mean()
    return o

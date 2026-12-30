"""Who/when/where hypotheses on M5 bars: events -> net outcome. Clocks use real time zones."""
import numpy as np,pandas as pd
from numba import njit,prange
from base import *
M=mkt();N=len(M.t);PQ=28;ny=(M.t-pd.Timedelta(hours=7)).tz_localize('America/New_York',ambiguous=True,nonexistent='shift_forward');lo_=ny.tz_convert('Europe/London');tk=ny.tz_convert('Asia/Tokyo')
mm=lambda x:np.asarray(x.hour*60+x.minute);LM,NM,TM=mm(lo_),mm(ny),mm(tk);SM=mm(M.t)
dn=M.t.normalize();ud,di=np.unique(np.asarray(dn),return_inverse=True);ND=len(ud);dow=np.asarray(M.t.dayofweek);D0=np.searchsorted(di,np.arange(ND));D1=np.append(D0[1:],N);ddow=dow[D0]
hidx=np.cumsum(M.hb>=0)-1;AT5=M.AT[np.clip(np.searchsorted(M.hs,np.arange(N),side='right')-1,0,len(M.HT)-1)];AD=AT5[D0]
wkid=np.asarray(dn-pd.to_timedelta(dow,unit='D'));mon=np.asarray(M.t.month);bad=M.bad;eod=np.zeros(N,np.int64)
for d in range(ND):eod[D0[d]:D1[d]]=D0[d]+np.searchsorted(SM[D0[d]:D1[d]],22*60+30)
frE=np.full(N,N-2)                       # last bar index allowed: Friday 22:00 of the same week
f=np.flatnonzero(M.fri);j=np.searchsorted(f,np.arange(N));frE=np.where(j<len(f),f[np.minimum(j,len(f)-1)],N-2)
def hl(mask):
    "per-day high/low of bars in mask, and close/open"
    H=np.full((ND,28),np.nan);L=H.copy();O=H.copy();C_=H.copy()
    for d in range(ND):
        k=np.flatnonzero(mask[D0[d]:D1[d]])+D0[d]
        if len(k):H[d],L[d],O[d],C_[d]=M.h[k].max(0),M.l[k].min(0),M.o[k[0]],M.c[k[-1]]
    return H,L,O,C_
def first(mask):
    r=D1.copy()
    for d in range(ND):
        k=np.flatnonzero(mask[D0[d]:D1[d]]);r[d]=D0[d]+k[0] if len(k) else D1[d]
    return r
@njit(cache=True)
def scan(h,l,c,at,HI,LO,s0,s1,out):
    "type 0 break (first M5 close beyond) 1 sweep (pierced, closes back inside within 1h) 2 retest after >=.1ATR break"
    n=0
    for d in range(len(s0)):
        for p in range(c.shape[1]):
            for side in (1,-1):
                L=HI[d,p] if side>0 else LO[d,p];a=at[d,p]
                if np.isnan(L) or np.isnan(a) or s0[d]>=s1[d] or s0[d]<1:continue
                if side*(c[s0[d]-1,p]-L)>0:continue
                br=-1;pq=-1;sw=False;ext=0.;rt=False
                for q in range(s0[d],s1[d]-1):
                    x=h[q,p] if side>0 else l[q,p];y=l[q,p] if side>0 else h[q,p];ex=side*(x-L)
                    if ex>0:
                        if pq<0:pq=q
                        if ex>ext:ext=ex
                    if pq>=0 and not sw and side*(c[q,p]-L)<0 and q-pq<=12:
                        sw=True;out[n,0]=q+1;out[n,1]=p;out[n,2]=-side;out[n,3]=1;out[n,4]=ext/a;out[n,5]=d;n+=1
                    if br<0 and side*(c[q,p]-L)>0:
                        br=q;out[n,0]=q+1;out[n,1]=p;out[n,2]=side;out[n,3]=0;out[n,4]=ext/a;out[n,5]=d;n+=1
                    if br>=0 and not rt and ext>.1*a and side*(y-L)<=.02*a and q>br:
                        rt=True;out[n,0]=q+1;out[n,1]=p;out[n,2]=side;out[n,3]=2;out[n,4]=ext/a;out[n,5]=d;n+=1
    return out[:n]
@njit(parallel=True,cache=True)
def outc(q,p,D,o,h,l,c,at,sp,sl,nite,E,stop,tp,co):
    "E: last bar index; returns net price result and R. stop in ATR"
    n=len(q);x=np.full(n,np.nan)
    for i in prange(n):
        b=q[i];k=p[i];d=D[i];a=at[b,k]
        if np.isnan(a) or E[i]<=b:continue
        e=o[b,k]+(sp[k] if d>0 else 0)*co+d*sl[k];st=e-d*stop*a;tg=e+d*tp*stop*a;w=0.;r=np.nan;off=0. if d>0 else sp[k]*co
        for j in range(b,E[i]+1):
            if j>b and nite[j]>0:w+=nite[j]*.04/365*e
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off
            if d*(( lw if d>0 else hi)-st)<=0:r=d*((min(O,st) if d>0 else max(O,st))-d*sl[k]-e);break
            if tp>0 and d*((hi if d>0 else lw)-tg)>=0:r=d*(tg-e);break
            if j==E[i]:r=d*(O-d*sl[k]-e)
        x[i]=r-w
    return x
def out(q,p,D,stop,tp,hold,co=1.):
    "hold: bars, or 0=end of day 22:30 server"
    q=q.astype(np.int64);E=np.minimum(eod[q] if hold==0 else np.minimum(q+hold,N-2),np.where(frE[q]>q,frE[q],q));return outc(q,p.astype(np.int64),D.astype(np.int64),M.o,M.h,M.l,M.c,AT5,M.sp,M.sl,M.nite.astype(np.int64),E.astype(np.int64),stop,tp,co)
def stat(R,w):
    a=pd.Series(R).groupby(w).sum().to_numpy();return a.sum()/np.sqrt((a**2).sum()+1e-12)

"""Causal chart features on closed bars. Every row carries nx = first M1 index AFTER the bar closed."""
import numpy as np,pandas as pd
from numba import njit
@njit(cache=True)
def pivots(h,l,n):
    """fractal swings, usable only n bars later. returns last two swing highs/lows, bar no. of latest, and last-leg info"""
    N=len(h);o=np.full((N,8),np.nan);a=b=c=d=np.nan;ia=ic=-1;last=0
    for i in range(N):
        j=i-n
        if j>=n:
            hi=True;lo=True
            for k in range(j-n,i+1):
                if h[k]>h[j]: hi=False
                if l[k]<l[j]: lo=False
            if hi: 
                if last==1 and h[j]>=a: a=h[j];ia=j
                elif last!=1: b=a;a=h[j];ia=j;last=1
            elif lo:
                if last==-1 and l[j]<=c: c=l[j];ic=j
                elif last!=-1: d=c;c=l[j];ic=j;last=-1
        o[i,0]=a;o[i,1]=b;o[i,2]=c;o[i,3]=d;o[i,4]=ia;o[i,5]=ic;o[i,6]=last;o[i,7]=i
    return o
@njit(cache=True)
def psar(h,l,st=.02,mx=.2):
    N=len(h);s=np.zeros(N);di=np.zeros(N);d=1;ep=h[0];sar=l[0];af=st
    for i in range(1,N):
        sar+=af*(ep-sar)
        if d==1:
            sar=min(sar,l[i-1],l[max(i-2,0)])
            if l[i]<sar: d=-1;sar=ep;ep=l[i];af=st
            elif h[i]>ep: ep=h[i];af=min(af+st,mx)
        else:
            sar=max(sar,h[i-1],h[max(i-2,0)])
            if h[i]>sar: d=1;sar=ep;ep=h[i];af=st
            elif l[i]<ep: ep=l[i];af=min(af+st,mx)
        s[i]=sar;di[i]=d
    return s,di
def frame(M,tf,n=3):
    d=M.d.set_index('ts');g=d.resample(f'{tf}min');b=g.agg({'o':'first','h':'max','l':'min','c':'last','v':'sum'}).dropna();b=b[b.v>0]
    b['nx']=np.searchsorted(M.ts.to_numpy(),(b.index+pd.Timedelta(minutes=tf)).to_numpy());pc=b.c.shift()
    tr=pd.concat([b.h-b.l,(b.h-pc).abs(),(b.l-pc).abs()],axis=1).max(axis=1);A=b['atr']=tr.ewm(alpha=1/14,min_periods=14).mean()
    e={k:b.c.ewm(span=k,min_periods=k).mean() for k in (10,20,50,100)}
    for k in (20,50):
        b[f'angle{k}']=(e[k]-e[k].shift(5))/A/5                      # MA angle (ATR per bar)
        b[f'dev{k}']=(b.c-e[k])/A;b[f'ema{k}']=e[k]                   # deviation
    b['accel']=b.angle20-b.angle20.shift(5)
    b['ribbon']=(pd.concat([e[10],e[20],e[50]],axis=1).max(axis=1)-pd.concat([e[10],e[20],e[50]],axis=1).min(axis=1)).div(A).rolling(20).mean()   # MA overlap
    b['devabs']=b.dev20.abs().rolling(20).mean()
    b['er']=(b.c-b.c.shift(20)).abs()/b.c.diff().abs().rolling(20).sum()  # efficiency
    hh,ll=b.h.rolling(20).max(),b.l.rolling(20).min();b['chop']=np.log10(tr.rolling(20).sum()/(hh-ll))/np.log10(20)
    b['width']=(hh-ll)/A;b['pos']=(b.c-ll)/(hh-ll)*2-1                 # box width, position in box
    b['squeeze']=A/A.rolling(100).mean();b['mom']=(b.c-b.c.shift(10))/A
    P=pivots(b.h.to_numpy(),b.l.to_numpy(),n)
    for i,k in enumerate(('sh','sh2','sl','sl2','ih','il','last')):b[k]=P[:,i]
    b['struct']=np.where((b.sh>b.sh2)&(b.sl>b.sl2),1,np.where((b.sh<b.sh2)&(b.sl<b.sl2),-1,0))
    leg=(b.sh-b.sl);le=(b.ih-b.il).abs().clip(lower=1);sg=np.where(b.ih>b.il,1,-1)    # last completed leg: + up / - down
    b['legdir']=sg;b['leglen']=leg/A;b['legbars']=le;b['legspeed']=sg*leg/A/le       # distance, length, speed
    b['retr']=np.where(sg>0,(b.sh-b.c)/leg,(b.c-b.sl)/leg)              # retracement of last leg (0=extreme,1=origin,<0 extension)
    f=np.array([-.618,-.272,.382,.5,.618,.786]);r=b.retr.to_numpy()[:,None];b['fibdist']=np.abs((r-f)).min(1)*b.leglen
    s,di=psar(b.h.to_numpy(),b.l.to_numpy());b['sar']=s;b['sardir']=di;b['sardist']=(b.c-s)/A
    b['wick']=((np.minimum(b.o,b.c)-b.l)-(b.h-np.maximum(b.o,b.c)))/A     # + = lower wick
    tod=b.index.hour*60+b.index.minute;b['rvol']=b.v/b.v.groupby(tod).transform(lambda x:x.shift().rolling(20,min_periods=5).mean())   # volume vs same time of day
    sv=np.sign(b.c-b.o)*b.v;b['vdelta']=sv.rolling(20).sum()/b.v.rolling(20).sum();b['effort']=(b.c-b.o)/A/b.rvol.clip(.2,5)
    day=b.index.normalize();tp=(b.h+b.l+b.c)/3;b['vwap']=(tp*b.v).groupby(day).cumsum()/b.v.groupby(day).cumsum();b['vwapdev']=(b.c-b.vwap)/A
    b['climax']=np.where(b.rvol>2,(b.c-b.o)/A,0.)
    vb=(b.v*b.c).rolling(100).sum()/b.v.rolling(100).sum();b['vpocdev']=(b.c-vb)/A
    return b
DIR=['angle20','angle50','accel','dev20','dev50','pos','mom','struct','legspeed','legdir','sardir','sardist','wick','vdelta','effort','vwapdev','climax','vpocdev']
REG=['ribbon','devabs','er','chop','width','squeeze','leglen','legbars','retr','fibdist','rvol']

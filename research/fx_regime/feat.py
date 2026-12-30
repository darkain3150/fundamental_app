"""Pair-level state (all oriented by trade direction d=+-1) and net outcome in R. H1 closed bars; entry at that close."""
import warnings,numpy as np,pandas as pd
from numba import njit
from base import *
warnings.filterwarnings('ignore')
@njit(cache=True)
def outcome(o,h,l,c,at,co,sp,stop,H,fri):
    n,P=c.shape;R=np.full((2,n,P),np.nan)
    for p in range(P):
        for i in range(n-1):
            if np.isnan(at[i,p]):continue
            for s in range(2):
                D=1-2*s;e=c[i,p];st=e-D*stop*at[i,p];x=np.nan
                for j in range(i+1,min(n,i+H+1)):
                    adv=l[j,p] if D>0 else h[j,p]+sp[p]
                    if D*(adv-st)<=0:x=(min(st,o[j,p]) if D>0 else max(st,o[j,p]));break
                    if fri[j]:x=c[j,p];break
                    if j==i+H:x=c[j,p]
                if not np.isnan(x):R[s,i,p]=(D*(x-e)-co[p])/(stop*at[i,p])
    return R
def build(M):
    H=M.H;c=H['c'];lc=np.log(c);v=cur(lc);n=len(v);A=M.AT;PD=pd.DataFrame;F={};E={}   # F odd (flip sign with d), E even
    r=np.diff(v,axis=0,prepend=v[:1]);vol=PD(r).rolling(480,min_periods=96).std().to_numpy()
    lag=lambda x,L:np.vstack([np.full((L,)+x.shape[1:],np.nan),x[:-L]])
    for L in (4,8,24,48,72,120,240,480):
        z=(v-lag(v,L))/(vol*L**.5);F[f'gap{L}']=z[:,B1]-z[:,B2];rk=PD(z).rank(axis=1).to_numpy();F[f'rank{L}']=rk[:,B1]-rk[:,B2]
        if L in(24,72,240):E[f'disp{L}']=np.repeat(np.nanstd(z,1)[:,None],28,1);sm=(v-lag(v,L))/PD(np.abs(r)).rolling(L).sum().to_numpy();F[f'smooth{L}']=sm[:,B1]-sm[:,B2]
    X,k=index(M.HT);dv=X.diff().rolling(60).std()
    for L in (3,5,10,20,60):q=((X-X.shift(L))/(dv*L**.5)).to_numpy()[k];F[f'idx{L}']=q[:,B1]-q[:,B2]
    pos=((X-X.rolling(60).min())/(X.rolling(60).max()-X.rolling(60).min())-.5).to_numpy()[k];F['idxpos60']=pos[:,B1]-pos[:,B2]
    ma=(X-X.rolling(20).mean()).div(dv).to_numpy()[k];F['idxma20']=ma[:,B1]-ma[:,B2]
    em=[PD(c).ewm(span=s,adjust=False).mean().to_numpy() for s in (8,13,21,34,55,89,144,200)];F['ribbon_h1']=sum(np.sign(em[i]-em[i+1]) for i in range(5));F['ribbon_h4']=sum(np.sign(em[i]-em[i+1]) for i in range(4,7))
    E['ribbon_width']=(np.max(em[:6],0)-np.min(em[:6],0))/A
    for i,s in ((2,21),(4,55),(7,200)):F[f'dist_ma{s}']=(c-em[i])/A
    for q in (14,56,336):
        d=PD(c).diff();u=d.clip(lower=0).ewm(alpha=1/q,adjust=False).mean();w=(-d.clip(upper=0)).ewm(alpha=1/q,adjust=False).mean();F[f'rsi{q}']=(100*u/(u+w)-50).to_numpy()
    for w in (24,120,480):
        hi=PD(H['h']).shift().rolling(w,min_periods=w//2).max().to_numpy();lo=PD(H['l']).shift().rolling(w,min_periods=w//2).min().to_numpy();F[f'level{w}']=((c-hi)+(c-lo))/A/2;E[f'range{w}']=(hi-lo)/A/(w/24)**.5
        ih=PD(H['h']).rolling(w,min_periods=w//2).max().to_numpy()
    # old horizontal level (20d extreme as of 2 days ago) broken and now retested
    hi=PD(H['h']).shift(48).rolling(360,min_periods=120).max().to_numpy();lo=PD(H['l']).shift(48).rolling(360,min_periods=120).min().to_numpy()
    F['retest']=np.where((np.abs(c-hi)<.25*A)&(PD(H['h']).rolling(48).max().to_numpy()>hi+.3*A),1.,0)-np.where((np.abs(c-lo)<.25*A)&(PD(H['l']).rolling(48).min().to_numpy()<lo-.3*A),1.,0)
    for w in (48,120,240):     # regression channel: slope, position inside it, straightness
        x=np.arange(n)[:,None].astype(float);C_=PD(c);sx=PD(np.repeat(x,28,1));mx,mc=sx.rolling(w).mean(),C_.rolling(w).mean();cov=(sx*C_).rolling(w).mean()-mx*mc;vx=(w*w-1)/12;b=cov/vx;res=(C_-(mc+b*(sx-mx)));sd=np.sqrt((C_.rolling(w).var(ddof=0)-b*b*vx).clip(lower=1e-12))
        F[f'chan_slope{w}']=(b*w**.5*5).to_numpy()/A;F[f'chan_pos{w}']=(res/sd).to_numpy();F[f'chan_r{w}']=(np.sign(b)*b*b*vx/C_.rolling(w).var(ddof=0)).to_numpy()
    # Fibonacci: retracement of the last 5-day leg. +: up-leg whose high is newer than its low
    w=120;HH,LL=PD(H['h']).rolling(w).max().to_numpy(),PD(H['l']).rolling(w).min().to_numpy();ah,al=PD(H['h']).rolling(w).apply(np.argmax,raw=True).to_numpy(),PD(H['l']).rolling(w).apply(np.argmin,raw=True).to_numpy();up=ah>al;leg=(HH-LL);ret=np.where(up,(HH-c)/leg,(c-LL)/leg);zone=(ret>=.382)&(ret<=.618);F['fib_zone']=np.where(zone,np.where(up,1.,-1.),0.);F['fib_dir']=np.where(up,1.,-1.);E['fib_ret']=ret
    tr=(PD(H['h'])-PD(H['l']));E['compress']=(tr.rolling(12).mean()/tr.rolling(240,min_periods=100).mean()).to_numpy();F['micro_break']=np.where(c>PD(H['h']).shift().rolling(8).max().to_numpy(),1.,0)-np.where(c<PD(H['l']).shift().rolling(8).min().to_numpy(),1.,0)
    F['ribbon_x_compress']=F['ribbon_h1']*(E['compress']<.8);E['hour']=np.repeat(np.asarray(M.HT.hour)[:,None].astype(float),28,1)
    return F,E
def table(M,stop=1.,Hh=72,step=4):
    F,E=build(M);co=(M.sp+2*M.sl);fr=np.asarray((M.HT.dayofweek==4)&(M.HT.hour>=21));Y=outcome(M.H['o'],M.H['h'],M.H['l'],M.H['c'],M.AT,co,M.sp,stop,Hh,fr if Hh<=120 else np.zeros_like(fr));hr=np.asarray(M.HT.hour)
    ok=np.isin(hr,range(1,22,step))&(np.arange(len(hr))>=120);i=np.flatnonzero(ok);T=[]
    for s,D in ((0,1),(1,-1)):
        d={k:(D*x[i]).ravel() for k,x in F.items()};d.update({k:x[i].ravel() for k,x in E.items()});d=pd.DataFrame(d,dtype=np.float32);d['y']=Y[s][i].ravel();d['i']=np.repeat(i,28);d['p']=np.tile(np.arange(28),len(i));d['d']=D;T.append(d)
    T=pd.concat(T,ignore_index=True);T=T[T.y.notna()];ts=M.HT[T.i];T['m']=ts.month;T['w']=(ts.normalize()-pd.to_timedelta(ts.dayofweek,unit='D')).asi8;return T,list(F),list(E)

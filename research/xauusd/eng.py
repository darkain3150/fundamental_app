import numpy as np,pandas as pd
from numba import njit
S=__import__('os').environ['XAU_WORK'].rstrip('/')+'/'
SPR=0.3;SL=0.05
@njit(cache=True)
def run(o,h,l,c,ei,ed,sl,tp,tr,xi,allow_overlap):
    # entry at open of bar ei; bid data. returns exit idx, pnl $/oz, mae
    n=len(ei);X=np.full(n,-1);P=np.zeros(n);M=np.zeros(n);last=-1
    for k in range(n):
        i=ei[k];d=ed[k]
        if i>=len(o)-1 or (i<=last and not allow_overlap): continue
        e=o[i]+(0.3+0.05 if d>0 else -0.05); st=e-d*sl[k]; tg=e+d*tp[k] if tp[k]>0 else np.nan; best=e; done=False;mae=0.
        j=i
        while j<len(o):
            if d>0:
                if j>=xi[k]: px=o[j]-0.05;done=True
                elif l[j]<=st: px=min(o[j],st)-0.05;done=True
                elif tp[k]>0 and h[j]>=tg: px=tg;done=True
                if not done:
                    mae=min(mae,l[j]-e)
                    if h[j]>best: best=h[j]
                    if tr[k]>0 and best-tr[k]>st: st=best-tr[k]
            else:
                if j>=xi[k]: px=o[j]+0.35;done=True
                elif h[j]+0.3>=st: px=max(o[j]+0.3,st)+0.05;done=True
                elif tp[k]>0 and l[j]+0.3<=tg: px=tg;done=True
                if not done:
                    mae=min(mae,e-h[j]-0.3)
                    if l[j]+0.3<best: best=l[j]+0.3
                    if tr[k]>0 and best+tr[k]<st: st=best+tr[k]
            if done: break
            j+=1
        if not done: j=len(o)-1; px=c[j] if d>0 else c[j]+0.3
        X[k]=j;P[k]=d*(px-e);M[k]=mae;last=j
    return X,P,M
class Data:
    def __init__(s,end,start=None):
        d=pd.read_parquet(S+'XAUUSD_u.pq'); d=d[d.srv<=end]
        if start: d=d[d.srv>=start]
        d=d.reset_index(drop=True); s.d=d; s.o,s.h,s.l,s.c=[d[k].values.astype(float) for k in 'ohlc']; s.t=d.srv.values
        D=d.groupby(d.srv.dt.normalize()).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'))
        tr=np.maximum(D.h,D.c.shift())-np.minimum(D.l,D.c.shift()); D['atr']=tr.rolling(20,min_periods=10).mean().shift(); s.D=D
        s.day=d.srv.dt.normalize().values; s.m=(d.srv.dt.hour*60+d.srv.dt.minute).values
    def at(s,ts): return np.searchsorted(s.t,np.array(ts,dtype='datetime64[ns]').astype(s.t.dtype))
    def bt(s,ei,ed,sl,tp=0,tr=0,xi=None,ov=False):
        n=len(ei); f=lambda x: np.broadcast_to(np.asarray(x,float),n).copy()
        X,P,M=run(s.o,s.h,s.l,s.c,np.asarray(ei,np.int64),np.asarray(ed,np.int64),f(sl),f(tp),f(tr),np.asarray(xi,np.int64) if xi is not None else np.full(n,10**9),ov)
        k=X>=0; return pd.DataFrame(dict(ei=np.asarray(ei)[k],x=X[k],t=s.t[np.asarray(ei)[k]],xt=s.t[X[k]],d=np.asarray(ed)[k],pnl=P[k],sl=f(sl)[k],mae=M[k])).assign(R=lambda q:q.pnl/q.sl)
def st(q,nm=''):
    if len(q)<20: print(nm,'n',len(q)); return
    s=nm+' n%d R%.3f t%.2f win%.0f'%(len(q),q.R.mean(),q.R.mean()/q.R.std()*len(q)**.5,100*(q.pnl>0).mean())
    for y,g in q.groupby(pd.DatetimeIndex(q.t).year): s+=' | %d R%.3f t%.1f'%(y,g.R.mean(),g.R.mean()/g.R.std()*len(g)**.5)
    for dd,g in q.groupby('d'): s+=' | %s %.3f(%d)'%('B' if dd>0 else 'S',g.R.mean(),len(g))
    print(s)

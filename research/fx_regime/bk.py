"""Books: independent concepts, each with its own where / when / how-in / how-out. Common measuring: net R per trade in stop units, monthly sums, daily marked P&L for correlation."""
from lib3 import *
from base import NMO,YEAR
lc=cur(np.log(M.c));lo8=cur(np.log(M.o));sg8=pd.DataFrame(np.diff(lc,axis=0,prepend=lc[:1])).rolling(2720,min_periods=272).std().to_numpy();PIP=np.where(np.median(M.c,0)>20,.01,.0001);costA=(M.sp+2*M.sl)/np.nanmedian(AT5,0);NT=M.nite.astype(np.int64)
def swaps():
    "XR=1: true interest gap of the pair (external 3-month rates, known at the time) and 1.5%/yr broker markup. Otherwise 4%/yr paid on both sides."
    if os.environ.get('XR')!='1':return np.zeros((ND,28)),.04
    import ext;_,o=ext.load();r=o['r3'].reindex(columns=CC).ffill();x=r.to_numpy()[np.maximum(np.searchsorted(r.index,pd.DatetimeIndex(lv.ud),side='right')-1,0)]/100;return np.ascontiguousarray(x[:,B1]-x[:,B2]),.015
import os
RD,MK=swaps()
@njit(cache=True)
def sim(o,h,l,at,nite,sm,q,p,d,e,stop,mx,tp,trail,act,struct,clock,be,sp,sl,di,nd,RD,mk):
    "all distances in day ranges; clock = server minute of a forced exit; returns exit bar, net result in ATR, daily marked P&L (ATR units)"
    n=len(q);J=np.zeros(n,np.int64);R=np.zeros(n);P=np.zeros(nd);N=len(o)
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];st=e[i]-D*stop[i]*a;tg=e[i]+D*tp[i]*a;off=0. if D>0 else sp[k];mf=0.;out=False;pv=0.;L=min(N-2,b+mx[i])
        for j in range(b,N-1):
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off;w=0.
            if j>b and nite[j]>0:w=nite[j]*(mk-D*RD[di[j],k])/365*e[i]/a;R[i]-=w;P[di[j]]-=w
            x=np.nan
            if out or j>=L or (clock[i]>=0 and j>b and sm[j]>=clock[i] and sm[j]<clock[i]+15):x=O-D*sl[k]
            elif D*((lw if D>0 else hi)-st)<=0:x=(min(O,st) if D>0 else max(O,st))-D*sl[k]
            elif tp[i]>0 and D*((hi if D>0 else lw)-tg)>=0:x=(max(O,tg) if D>0 else min(O,tg))
            if not np.isnan(x):
                g=D*(x-e[i])/a;P[di[j]]+=g-pv;R[i]+=g;J[i]=j;break
            if j==N-2 or di[j+1]!=di[j]:g=D*(o[j+1,k]+off-e[i])/a;P[di[j]]+=g-pv;pv=g
            mf=max(mf,D*((hi if D>0 else lw)-e[i])/a)
            if trail[i]>0 and mf>act[i]:
                z=e[i]+D*(mf-trail[i])*a
                if D*(z-st)>0:st=z
            if be[i]>0 and mf>be[i] and D*(e[i]-st)>0:st=e[i]
            if struct[i]>0 and mf>act[i] and j-b>=struct[i]:
                w=1e18 if D>0 else -1e18
                for y in range(j-struct[i],j):w=min(w,l[y,k]) if D>0 else max(w,h[y,k])
                if D*(o[j+1,k]-w)<0:out=True
    return J,R,P
class Book:
    def __init__(s,name,q,p,d,stop=1.,mx=816,tp=0.,trail=0.,act=0.,struct=0,clock=-1,be=0.,e=None):
        late=e is not None      # filled inside the bar: a netted book may hold it only from the next open
        q,p=np.asarray(q,int),np.asarray(p,int);d=np.asarray(d,int);f=lambda x,t=float:np.broadcast_to(np.asarray(x,t),len(q))
        k=(q<N-3)&(q>0)&(d!=0);k&=~np.isnan(AT5[np.minimum(q,N-1),p]);A=[f(x) for x in(stop,tp,trail,act,be)];B=[f(x,np.int64) for x in(mx,struct,clock)];e=M.o[np.minimum(q,N-1),p]+np.where(d>0,M.sp[p],0)+d*M.sl[p] if e is None else np.asarray(e)
        o=np.argsort(q[k],kind='stable');s.name=name;s.late=int(late);s.q,s.p,s.d,s.e=q[k][o],p[k][o],d[k][o],e[k][o];stop,tp,trail,act,be=[np.ascontiguousarray(x[k][o]) for x in A];mx,struct,clock=[np.ascontiguousarray(x[k][o]) for x in B];s.stop=stop
        s.J,r,s.P=sim(M.o,M.h,M.l,AT5,NT,SM,s.q,s.p,s.d,s.e,stop,mx,tp,trail,act,struct,clock,be,M.sp,M.sl,di,ND,RD,MK);s.R=r;s.pips=r*AT5[s.q,s.p]/PIP[s.p]
    def row(s):
        w=np.unique(lv.wkid[s.q],return_inverse=True)[1] if len(s.q) else np.zeros(0,int)
        if len(s.q)<15:return [s.name,len(s.q)/9]+[np.nan]*17
        b=np.bincount(w,s.R);m=np.array([s.P[lv.mon[D0]==i].sum() for i in range(1,NMO+1)]);jp=np.array(['JPY' in x for x in PAIRS])[s.p];return [s.name,len(s.q)/9,s.R.mean(),b.sum()/np.sqrt((b**2).sum()),(s.R>0).mean()*100,s.pips[s.R>0].mean(),s.pips[s.R<=0].mean(),s.R[~jp].mean() if (~jp).any() else np.nan,(s.J-s.q).mean()/12]+list(m/(s.P.std()*4.6+1e-9))+[(m>0).sum()]
COL=['book','n','R','t','win','W','L','nonJ','hrs']+[str(i) for i in range(1,NMO+1)]+['pos']
def table(B,sort=True):
    r=pd.DataFrame([b.row() for b in B],columns=COL);pd.set_option('display.width',240);r=r.sort_values('t',ascending=False) if sort else r;return r
at_clock=lambda c,days=(0,1,2,3,4):np.array([D0[g]+np.searchsorted(SM[D0[g]:D1[g]],c) for g in range(ND) if ddow[g] in days and D0[g]+np.searchsorted(SM[D0[g]:D1[g]],c)<D1[g]])
def pick(s,q,k=3,mincost=.12,per=2,thr=0.):
    "currency score at decision bar -> up to k pairs, widest score gap first, one currency at most `per` times"
    Q,P,D=[],[],[]
    for i,b in enumerate(q):
        x=s[i]
        if np.isnan(x).any() or x.std()<1e-12:continue
        x=(x-x.mean())/x.std();g=x[B1]-x[B2];o=np.argsort(-np.abs(g)+100*(costA>mincost));u=np.zeros(8);c=0
        for p in o[:14]:
            if u[B1[p]]<per and u[B2[p]]<per and abs(g[p])>=thr:Q.append(b);P.append(p);D.append(1 if g[p]>0 else -1);u[B1[p]]+=1;u[B2[p]]+=1;c+=1
            if c==k:break
    return np.array(Q,int),np.array(P,int),np.array(D,int)
def ret8(q,L):q=np.asarray(q);r=np.full((len(q),8),np.nan);k=q-1-L>=0;r[k]=(lc[q[k]-1]-lc[q[k]-1-L])/sg8[q[k]-1];return r
def ev(name,tf='b',mins=dict(a=15,b=60,c=240),_c={}):
    if tf not in _c:_c[tf]=Bars(mins[tf])
    b=_c[tf];s=np.nan_to_num(np.asarray(REG[name][1](b),float));i,p=np.nonzero(s[:-1]);q=b.e[i]+1;k=(q<N-3);k&=~lv.bad[np.minimum(q,N-1)];return q[k],p[k],np.sign(s[i,p])[k].astype(int)
cheap=lambda p,x=.12:costA[p]<x
def once(q,p,d,gap=272):
    "no new entry in the same pair and direction within gap bars"
    o=np.argsort(q,kind='stable');last={};k=np.zeros(len(q),bool)
    for i in o:
        z=(p[i],d[i])
        if q[i]-last.get(z,-10**9)>=gap:k[i]=True;last[z]=q[i]
    return q[k],p[k],d[k]

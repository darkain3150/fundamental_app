"""Structure-based strategies: multi-leg groups with variable exits (swing / SAR / chandelier trailing, regime exit,
fib partial TP), pyramiding, multi-day holding (flat before weekend). Long + short groups may coexist (hedge)."""
import numpy as np,pandas as pd
from numba import njit
import engine as E,features as F
SP,SL=E.SP,E.SL_
@njit(cache=True)
def group(o,h,l,c,night,sD,sS,sT,w1,trL,trS,xs,fc,ch,nadd,step,be):
    """sD/sS/sT at M1 open index: dir, stop $, partial-TP $. trL/trS trailing prices, xs exit flag (+1 exit longs,-1 shorts),
    ch chandelier $, step pyramid $ step, be break-even $. rows: f,x,D,pnl,stopdist0,p,w,gid ; ST = common stop per bar"""
    N=len(o);cap=200000;R=np.zeros((cap,8));ST=np.full(N,np.nan);k=0;gid=0
    D=0;st=0.;n=0;le=0.;s0=0.;best=0.;p0=0.;add=False
    Lp=np.zeros(8);Lt=np.zeros(8);Lw=np.zeros(8);Lf=np.zeros(8,np.int64);Lr=np.zeros(8)
    for q in range(N-1):
        off=0. if D>0 else SP
        if D!=0 and fc[q]|(xs[q]==D)|(D*(o[q]+off-st)<=0):                 # exits at open: weekend, regime, gap
            for i in range(n):
                x=o[q]+off-D*SL;R[k]=np.array([Lf[i],q,D,D*(x-Lp[i]),Lr[i],Lp[i],Lw[i],gid]);k+=1
            D=0;n=0
        if D==0 and sD[q]!=0 and not fc[q] and k<cap-20:
            D=int(sD[q]);off=0. if D>0 else SP;p0=o[q]+(SP+SL if D>0 else -SL);s0=sS[q];st=p0-D*s0;best=p0;le=p0;gid+=1;n=0;add=False
            if w1>0 and sT[q]>0: Lp[n]=p0;Lt[n]=p0+D*sT[q];Lw[n]=w1;Lf[n]=q;Lr[n]=s0;n+=1
            if w1<1 or sT[q]<=0: Lp[n]=p0;Lt[n]=0.;Lw[n]=1-(w1 if sT[q]>0 else 0.);Lf[n]=q;Lr[n]=s0;n+=1
        elif D!=0 and add and n<8:
            p=o[q]+(SP+SL if D>0 else -SL);ns=p-D*s0                         # pyramid: tighten the common stop to newest entry - s0
            if D*(ns-st)>0: st=ns
            Lp[n]=p;Lt[n]=0.;Lw[n]=1.;Lf[n]=q;Lr[n]=D*(p-st);n+=1;le=p
        add=False
        if D==0: continue
        ST[q]=st;adv=l[q] if D>0 else h[q]+SP;fav=h[q] if D>0 else l[q]+SP
        if D*(adv-st)<=0:
            for i in range(n): R[k]=np.array([Lf[i],q,D,D*(st-D*SL-Lp[i]),Lr[i],Lp[i],Lw[i],gid]);k+=1
            D=0;n=0;continue
        i=0
        while i<n:
            if Lt[i]>0 and D*(fav-Lt[i])>=0:
                R[k]=np.array([Lf[i],q,D,D*(Lt[i]-Lp[i]),Lr[i],Lp[i],Lw[i],gid]);k+=1
                for j in range(i,n-1): Lp[j]=Lp[j+1];Lt[j]=Lt[j+1];Lw[j]=Lw[j+1];Lf[j]=Lf[j+1];Lr[j]=Lr[j+1]
                n-=1
            else: i+=1
        if n==0: D=0;continue
        if D*(fav-best)>0: best=fav
        t=trL[q] if D>0 else trS[q]+SP;now=c[q]+(0. if D>0 else SP)
        if not np.isnan(t) and D*(t-st)>0 and D*(now-t)>0: st=t
        if ch>0 and D*(best-D*ch*s0-st)>0: st=best-D*ch*s0
        if be>0 and D*(best-p0)>=be*s0 and D*(p0-st)>0: st=p0
        if step>0 and D*(now-le)>=step*s0 and Lf[0]>=0:
            z=0
            for i in range(n): z+=Lf[i]!=Lf[0]
            if z<nadd: add=True
    R=R[:k];
    for i in range(k):
        if R[i,2]>0: R[i,3]-=R[i,5]*.00015*(night[int(R[i,1])]-night[int(R[i,0])])   # assumed long swap 0.015%/night
    return R,ST
class Ctx:
    def __init__(s,M,T):
        s.M=M;s.T=T;N=len(M.o);s.N=N;s.b=b=F.frame(M,15);X=F.frame(M,T)
        for k in ('ribbon','devabs','er','chop'):X[k+'_lo']=(X[k]<X[k].rolling(400,min_periods=100).median()).astype(float)
        j=np.searchsorted(X.nx.to_numpy(),b.nx.to_numpy(),side='right')-1;s.X=X.iloc[np.maximum(j,0)].copy();s.X.index=b.index;s.X=s.X.astype(float);s.X.loc[j<0]=np.nan
        s.ok=(j>=100)&(b.nx.to_numpy()<N-1);nx=np.minimum(b.nx.to_numpy(),N-1);s.nx=nx;s.ad=M.atr[M.dk[nx]]
        dow=M.ts.dt.dayofweek.to_numpy();s.fc=(dow==4)&(M.mod>=1410);m=M.mod[nx];s.ok&=(m>=75)&(m<1380)&~((dow[nx]==4)&(m>=1200))&~np.isnan(s.ad)
        s.night=M.dk.copy()
    def m1(s,v,fill=np.nan):   # value known at bar close -> usable from nx on (engine applies it from the following bar)
        a=np.full(s.N,np.nan);a[s.nx]=np.asarray(v,float);return pd.Series(a).ffill().to_numpy()
    def trend(s,det):
        X=s.X
        if det=='struct':v=X.struct
        elif det=='angle':v=np.sign(X.angle50)*((np.sign(X.angle50)==np.sign(X.angle20))&(X.ribbon_lo==False))
        elif det=='leg':v=X.legdir*(X.er_lo==False)
        elif det=='sar':v=X.sardir
        return np.nan_to_num(np.asarray(v,float))
    def range_(s,det):
        X=s.X
        if det=='ma':v=(X.ribbon_lo==True)&(X.devabs_lo==True)&(X.angle20.abs()<.1)
        elif det=='price':v=(X.er_lo==True)&(X.chop_lo==False)
        else:v=X.struct==0
        return np.asarray(v,bool)
    def run(s,D,sl,tp,w1=0.,trail='none',ch=0.,xreg=None,nadd=0,step=.3,be=0.):
        n=s.N;sD=np.zeros(n);sS=np.zeros(n);sT=np.zeros(n);k=s.ok&(D!=0)&~np.isnan(sl)&(sl>0);i=s.nx[k]
        sD[i]=D[k];sS[i]=np.clip(sl,.1*s.ad,1.5*s.ad)[k];sT[i]=np.nan_to_num(tp)[k];na=np.full(n,np.nan);X=s.X
        if trail=='swing':tl,ts=s.m1(X.sl),s.m1(X.sh)
        elif trail=='sar':tl=s.m1(np.where(X.sardir>0,X.sar,0.));ts=s.m1(np.where(X.sardir<0,X.sar,1e9))
        else:tl=ts=na
        xs=np.zeros(n)
        if xreg is not None:xs[s.nx]=xreg
        return group(s.M.o,s.M.h,s.M.l,s.M.c,s.night,sD,sS,sT,w1,tl,ts,xs,s.fc,ch,nadd,step,be)   # ch/step/be in units of initial risk

def families(C):
    """yields (family, params, D, sl, tp, kwargs). All conditions use closed bars only."""
    b,X,ad=C.b,C.X,C.ad;c=b.c.to_numpy();pc=np.r_[np.nan,c[:-1]];sf=b.sardir.to_numpy();flip=np.where(sf!=np.r_[sf[0],sf[:-1]],sf,0)
    sh,sl=X.sh.to_numpy(),X.sl.to_numpy();leg=sh-sl;wk=b.wick.to_numpy();rv=b.rvol.to_numpy();bull=np.sign(c-b.o.to_numpy())
    retr=np.where(X.legdir>0,(sh-c)/leg,(c-sl)/leg)
    for det in ('struct','angle','leg','sar'):
        t=C.trend(det);xr=np.where(t==1,-1,np.where(t==-1,1,0))                 # opposite regime closes the group
        trig=dict(brk=np.where((t>0)&(c>sh)&(pc<=sh),1,np.where((t<0)&(c<sl)&(pc>=sl),-1,0)),
                  fib=np.where((t!=0)&(flip==t)&(X.legdir==t)&(retr>.3)&(retr<.8),t,0))       # pullback into 38-78% zone, 15m SAR turns back
        for tg,D in trig.items():
            stop=np.where(D>0,c-sl,sh-c)+.05*ad if tg=='fib' else .4*ad
            res=np.where(D>0,sh+.272*leg-c,c-(sl-.272*leg))                          # 1.272 extension = resistance band
            for tr,ch in (('swing',0),('sar',0),('none',2.)):
                for na in (0,3):
                    for w1 in (0.,.5):yield 'T1-'+tg,(det,tr,na,w1),D,stop,np.where(res>.1*ad,res,0),dict(w1=w1,trail=tr,ch=ch,xreg=xr,nadd=na,step=.7)
        d20=X.dev20.to_numpy();dist=(X.ema20-c).abs().to_numpy()
        for ex in (1.5,2.5):                                                        # counter-trend scalp inside a trend
            for cf in ('sar','climax'):
                g=(flip==-t) if cf=='sar' else ((rv>1.8)&(wk*-t>.3))
                D=np.where((t!=0)&(d20*t>ex)&g,-t,0)
                for tpf in (.5,1.):yield 'T2-counter',(det,ex,cf,tpf),D,.25*ad,dist*tpf,dict(w1=1.,ch=0,be=1.)
    hi=np.fmax(X.sh,X.sh2).to_numpy();lo=np.fmin(X.sl,X.sl2).to_numpy();w=hi-lo;pos=(c-lo)/w
    for det in ('ma','price','struct'):
        r=C.range_(det)&(w>.4*ad)&(w<3*ad)
        for cf in ('sar','wick'):
            up=(flip==1) if cf=='sar' else (wk>.4);dn=(flip==-1) if cf=='sar' else (wk<-.4)
            D=np.where(r&(pos<.25)&(pos>-.1)&up,1,np.where(r&(pos>.75)&(pos<1.1)&dn,-1,0));stop=np.where(D>0,c-lo,hi-c)+.15*ad
            for tpf in (.5,.85):yield 'R1-fade',(det,cf,tpf),D,stop,w*tpf*np.where(D!=0,1,0),dict(w1=1.)
            for w1 in (0.,.5):                                                      # position built at the edge, runner held for the far-side break
                for tr in ('swing','none'):yield 'R2-preposition',(det,cf,w1,tr),D,stop,w*.5,dict(w1=w1,trail=tr,ch=0 if tr=='swing' else 3.,be=1.,nadd=0)
        rb=pd.Series(r).rolling(8,min_periods=1).max().to_numpy()>0
        for vol in (0,1.2):
            D=np.where(rb&(c>hi)&(pc<=hi)&(rv>vol),1,np.where(rb&(c<lo)&(pc>=lo)&(rv>vol),-1,0))
            for tr,ch in (('swing',0),('sar',0),('none',2.)):
                for na in (0,3):yield 'B1-break',(det,vol,tr,na),D,.4*ad,0*ad,dict(trail=tr,ch=ch,nadd=na,step=.7)
def gstat(R,M):
    if len(R)==0:return None
    d=pd.DataFrame(R,columns='f x D pnl sl p w g'.split());z=d.groupby('g');s0=z.sl.first();q=pd.DataFrame(dict(R=(d.pnl*d.w).groupby(d.g).sum()/s0,D=z.D.first(),f=z.f.first(),x=z.x.max(),legs=z.size()))
    m=M.month[q.f.astype(int)];mr=q.R.groupby(m).sum().reindex(np.unique(M.month),fill_value=0.);return q,mr
def context(M,t,C60,C240):
    """state of the chart at each fill (last closed bars only), signed by trade direction"""
    f=t.f.astype(int).to_numpy();D=t.D.to_numpy();o={}
    for n,C in (('h1',C60),('h4',C240)):
        j=np.maximum(np.searchsorted(C.nx,f,side='right')-1,0);X=C.X.iloc[j];ad=M.atr[M.dk[f]]
        leg=(X.sh-X.sl).to_numpy();lo=X.sl.to_numpy();p=t.p.to_numpy()
        o[n+'_legdir']=X.legdir.to_numpy()*D;o[n+'_speed']=X.legspeed.to_numpy()*D;o[n+'_angle']=X.angle20.to_numpy()*D;o[n+'_dev']=X.dev20.to_numpy()*D
        o[n+'_sar']=X.sardir.to_numpy()*D;o[n+'_ribbon']=X.ribbon.to_numpy();o[n+'_er']=X.er.to_numpy();o[n+'_squeeze']=X['squeeze'].to_numpy();o[n+'_vdelta']=X.vdelta.to_numpy()*D
        lev=np.stack([lo+leg*z for z in (-.618,-.272,0,.382,.5,.618,1,1.272,1.618)],1);d=(lev-p[:,None])*D[:,None];d[d<=0]=np.nan
        o[n+'_resist']=np.nanmin(np.c_[d,np.full(len(p),1e6)],1)/ad                 # room to the next fib/swing level ahead
    j=np.maximum(np.searchsorted(C60.nx,f,side='right')-1,0);b=C60.b.iloc[j];o['rvol15']=b.rvol.to_numpy();o['effort15']=b.effort.to_numpy()*D;o['vwapdev']=b.vwapdev.to_numpy()*D
    return pd.DataFrame(o)

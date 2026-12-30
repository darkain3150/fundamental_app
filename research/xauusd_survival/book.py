"""Account engine for overlapping multi-leg groups: hedges, pyramids, overnight holding. Daily base = EQUITY (incl. open P/L)
at 09:00 JST. Risk is measured to the CURRENT trailing stop, so locked-in profit frees room; long+short risk is summed (gross)."""
import numpy as np,pandas as pd
from numba import njit
import engine as E,logic as G,logic_v2 as V,swing as W
YEN=15000.;SP,SL=E.SP,E.SL_
@njit(cache=True)
def acct(o,h,l,c,ud,Lg,ls,ST,mult,bal,E0,k,k2,rmax,tgt,i0,i1,dl,fl,cap,buf,log=np.zeros((0,2))):
    """log[j]=(lots, realised $ per oz) of executed legs. Lg rows sorted by entry bar: f,x,D,pnl,dist,p,w,gid ; ls strategy id ; ST[s,q] stop"""
    ns=len(mult);A=np.zeros(80,np.int64);lot=np.zeros(80);na=0;unit=np.zeros(ns);ug=np.full(ns,-1.);j=np.searchsorted(Lg[:,0],i0)
    ds=bal;cd=-1;mineq=bal;wd=0.;gross=0.;mxr=0.;lock=False;n=0;hedge=0;m0=bal
    for q in range(i0,i1):
        last=q==i1-1
        eq=bal;need=0.;rk=0.
        for a in range(na):
            t=Lg[A[a]];s=ls[A[a]];off=0. if t[2]>0 else SP;pr=o[q]+off;eq+=t[2]*(pr-t[5])*lot[a]*YEN
            st=ST[s,q] if not np.isnan(ST[s,q]) else ST[s,q-1]
            need+=max(0.,t[2]*(pr-st))*lot[a]*YEN;rk+=max(0.,t[2]*(t[5]-st))*lot[a]*YEN
        flat=False
        if ud[q]!=cd:
            cd=ud[q];ds=eq
            if na>0 and eq-buf*need<max(ds*(1-dl),E0*fl): flat=True            # stops too far for the new day line -> flatten
        if tgt>0 and not lock and eq-na*0.>=m0*(1+tgt)+SL*0: flat=True;lock=True
        if flat:
            for a in range(na):
                t=Lg[A[a]];z=t[2]*(o[q]+(0. if t[2]>0 else SP)-t[2]*SL-t[5]);bal+=z*lot[a]*YEN
                if len(log): log[A[a],0]=lot[a];log[A[a],1]=z
            na=0;eq=bal;need=0.;rk=0.
        while j<len(Lg) and Lg[j,0]==q:
            t=Lg[j];s=ls[j];J=j;j+=1
            if lock or last or mult[s]<=0: continue
            if t[7]!=ug[s]:
                ug[s]=t[7];R=mult[s]*min(k*max(0.,eq-E0*fl)+k2*max(0.,eq-E0),rmax*eq);unit[s]=R/(t[4]*YEN);new=True
            else: new=False
            if unit[s]<=0: continue
            room=min((eq-buf*need-max(ds*(1-dl),E0*fl))/buf,E0*cap-rk)
            L=unit[s]*t[6]
            if L*t[4]*YEN>room: L=max(0.,room)/(t[4]*YEN)
            L=min(np.floor(L*100+1e-9)/100,30.)
            if L<.01 or na>=80: continue
            A[na]=J;lot[na]=L;na+=1;need+=L*t[4]*YEN;rk+=L*t[4]*YEN;n+=1;mxr=max(mxr,rk)
        w=bal;b2=0;s2=0
        for a in range(na):
            t=Lg[A[a]];s=ls[A[a]];D=t[2];b2+=D>0;s2+=D<0
            z=D*((l[q] if D>0 else h[q]+SP)-t[5])
            if t[1]==q: z=min(t[3],max(z,D*(ST[s,q]-t[5])-SL) if not np.isnan(ST[s,q]) else t[3])
            w+=z*lot[a]*YEN
        hedge+=b2>0 and s2>0
        if na>0: mineq=min(mineq,w);wd=min(wd,w/ds-1)
        a=0
        while a<na:
            t=Lg[A[a]]
            if t[1]<=q or last:
                z=t[3] if t[1]<=q else t[2]*(c[q]+(0. if t[2]>0 else SP)-t[2]*SL-t[5]);bal+=z*lot[a]*YEN
                if len(log): log[A[a],0]=lot[a];log[A[a],1]=z
                A[a]=A[na-1];lot[a]=lot[na-1];na-=1
            else: a+=1
    return bal,mineq,wd,mxr,n,hedge
class Book:
    def __init__(s,M):
        s.M=M;s.rows=[];s.sid=[];s.ST=[];s.names=[];rs=G.reset_minute(M.days)
        s.ud=(M.dk*2+(M.mod>=rs[M.dk])).astype(np.int64);s.ud=np.where(M.mod>=rs[M.dk],M.dk+1,M.dk)
        s.ms,b=np.unique(M.month,return_index=True);s.b=np.append(b,len(M.o))
    def add(s,name,R,ST): s.sid+= [len(s.names)]*len(R);s.rows.append(R);s.ST.append(ST);s.names.append(name)
    def add_day(s,name,t):
        a=t[['f','x','D','pnl','sl','p']].to_numpy();ST=np.full(len(s.M.o),np.nan)
        for r in a: ST[int(r[0]):int(r[1])+1]=r[5]-r[2]*r[4]
        s.add(name,np.c_[a,np.ones(len(a)),np.arange(len(a))],ST)
    def done(s):
        L=np.vstack(s.rows);i=np.argsort(L[:,0],kind='stable');s.L=L[i];s.ls=np.array(s.sid)[i];s.STm=np.vstack(s.ST);return s
    def path(s,mult,k=.07,k2=.15,rmax=.0105,tgt=0.,i0=0,i1=None,dl=.035,fl=.93,cap=.021,buf=1.15):
        M=s.M;bal=E0=1e7;out=[];mu=np.array([float(mult.get(n,0)) for n in s.names]);s.log=np.zeros((len(s.L),2))
        for i in range(i0,i1 or len(s.ms)):
            e,mn,wd,mr,n,hg=acct(M.o,M.h,M.l,M.c,s.ud,s.L,s.ls,s.STm,mu,bal,E0,k,k2,rmax,tgt,s.b[i],s.b[i+1],dl,fl,cap,buf,s.log)
            out.append((s.ms[i],bal/E0,e/bal-1,mn/E0,wd,n,mr/E0,hg));bal=min(e,E0)
        return pd.DataFrame(out,columns=['m','start','ret','min_eq','worst_day','n','open_risk','hedged_min'])

    def trades(s,months,by=False):
        """executed trades of the LAST path() call. pips = $0.1, net of spread/slippage(/swap). One entry (leg) = one trade."""
        k=s.log[:,0]>0;d=pd.DataFrame(dict(s=[s.names[i] for i in s.ls[k]],lot=s.log[k,0],pips=s.log[k,1]*10,risk=s.L[k,4]*10,hrs=(s.L[k,1]-s.L[k,0])/60))
        f=lambda q:pd.Series({'trades':len(q),'trades/month':len(q)/months,'avg_pips':q.pips.mean(),'lotw_pips':(q.pips*q.lot).sum()/q.lot.sum(),'win%':100*(q.pips>0).mean(),'avg_win':q.pips[q.pips>0].mean(),'avg_loss':q.pips[q.pips<=0].mean(),'avg_SL':q.risk.mean(),'pips/month':q.pips.sum()/months,'yen/trade':(q.pips*q.lot).mean()*1500,'avg_lot':q.lot.mean(),'hrs_med':q.hrs.median()})
        return pd.concat({n:f(q) for n,q in d.groupby('s')},axis=1).T if by else f(d)

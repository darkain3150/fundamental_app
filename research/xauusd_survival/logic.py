"""XAUUSD survival-first logic: signals + account simulator (fixed Fintokei-style limits)."""
import numpy as np,pandas as pd
from numba import njit
import engine as E
YEN=15000.      # JPY per $1 move per 1.00 lot  (0.01 lot, $0.1 -> 15 JPY)
EXIT=23*60+30;LAST_ENTRY=21*60
def reset_minute(days):
    """09:00 JST = UTC 00:00 in server time (NY close = 24:00): 02:00 in US winter, 03:00 in US summer."""
    off=[pd.Timestamp(d.date()).tz_localize('America/New_York').utcoffset().total_seconds()/3600 for d in days]
    return np.array([int(o+7)*60 for o in off])   # -5h -> 02:00, -4h -> 03:00
def signals(M,a=(.5,2.),b=(.3,2.)):
    """A: previous-day high/low breakout.  B: 01:00-10:00 range breakout.  Both only in direction of daily vote."""
    dk=np.arange(M.nd);pc=M.D.c.shift();v=sum(np.sign(pc-pc.rolling(k).mean()).fillna(0) for k in (3,5,10,20,50))
    vote=np.sign(v).to_numpy();rs=reset_minute(M.days)+5
    lastbar=pd.Series(np.arange(len(M.o))).groupby(M.dk).last().to_numpy()   # early close comes from the broker calendar
    xt=np.minimum(M.at(dk,EXIT),lastbar);out=[]
    g=M.rng(60,600)
    for (sl_,tp),H,L,st in ((a,M.D.h.shift(),M.D.l.shift(),rs),(b,g.h,g.l,np.full(M.nd,600))):
        sl=M.atr*sl_;X=[];i=M.at(dk,st);o=M.o[np.minimum(i,len(M.o)-1)]
        for D,px in ((1,H.to_numpy()+E.SP),(-1,L.to_numpy())):
            ok=(vote==D)&~np.isnan(M.atr)&~np.isnan(px)&(i<xt)&((o+E.SP<px) if D>0 else (o>px))
            X.append(pd.DataFrame(dict(i=i,D=D,type=1,px=px,sl=sl,tp=tp*sl,exp=np.minimum(M.at(dk,LAST_ENTRY)-1,xt-1),xt=xt))[ok])
        out.append(M.run(pd.concat(X)))
    return out
@njit(cache=True)
def account(h,l,o,day,mon,T,ns,risk,tgt,dstop,dkill,E0,i0,i1,capR):
    """T rows: f,x,D,pnl,sl,p per strategy s (T[s]). Equity marked each minute at worst bar price for all open trades.
    returns per-day arrays: start eq, end eq, worst eq/day-start, worst eq ; breach flags"""
    nd=day[i1-1]+1;S=np.full((nd,4),np.nan);bal=E0;ptr=np.zeros(ns,np.int64);op=np.zeros(ns,np.bool_);lots=np.zeros(ns)
    cd=-1;cm=-1;ds=ms=E0;lock=False;stop=False;mxlev=0.;ntr=0;bd=bo=0
    for s in range(ns):
        while T[s,ptr[s],0]<i0: ptr[s]+=1
    for q in range(i0,i1):
        if day[q]!=cd:
            cd=day[q];ds=bal;stop=False;S[cd,0]=bal;S[cd,2]=1.;S[cd,3]=bal
            if mon[q]!=cm: cm=mon[q];ms=bal;lock=False
        for s in range(ns):
            if T[s,ptr[s],0]==q:
                r=0.
                for z in range(ns):
                    if op[z]: r+=lots[z]*T[z,ptr[z],4]*YEN
                if lock or stop: ptr[s]+=1;continue
                # room to daily / overall limits, halved: even a 2x-SL loss on every open trade stays above both lines
                room=min(bal-ds*.955,bal-E0*.905)/2-r
                R=min(min(risk*bal,E0*capR-r),room)
                L=np.floor(R/(T[s,ptr[s],4]*YEN)*100)/100;L=min(L,30.)
                if L<.01: ptr[s]+=1;continue
                lots[s]=L;op[s]=True;ntr+=1;mxlev=max(mxlev,L*T[s,ptr[s],5]*YEN/bal)
        eq=bal;anyo=False
        for s in range(ns):
            if op[s]:
                t=T[s,ptr[s]];anyo=True;D=t[2]
                w=(l[q]-t[5]) if D>0 else (t[5]-h[q]-.3)
                if t[1]==q: w=max(w,min(t[3],-t[4]-.05))   # SL caps the loss on the exit bar, gap loss = realised pnl
                w=min(w,t[3]) if t[1]==q else w
                eq+=w*lots[s]*YEN
        if anyo:
            S[cd,2]=min(S[cd,2],eq/ds);S[cd,3]=min(S[cd,3],eq)
            if eq<ds*.95: bd+=1
            if eq<E0*.90: bo+=1
        for s in range(ns):
            if op[s] and T[s,ptr[s],1]==q: bal+=T[s,ptr[s],3]*lots[s]*YEN;op[s]=False;ptr[s]+=1
        # open-equity controls evaluated on this bar, executed at next bar open
        if q+1<i1 and day[q+1]==cd:
            e2=bal
            for s in range(ns):
                if op[s]:
                    t=T[s,ptr[s]];e2+=((o[q+1]-t[5]-.05) if t[2]>0 else (t[5]-o[q+1]-.35))*lots[s]*YEN
            hit=e2>=ms*(1+tgt);kill=e2<=ds*(1-dkill)
            if hit or kill:
                for s in range(ns):
                    if op[s]: op[s]=False;ptr[s]+=1
                bal=e2
                if hit: lock=True
                stop=True
        if bal<=ds*(1-dstop): stop=True
        S[cd,1]=bal
    return S,bd,bo,mxlev,ntr
def pack(ts):
    T=np.full((len(ts),max(map(len,ts))+1,6),1e18)
    for s,t in enumerate(ts):T[s,:len(t)]=t[['f','x','D','pnl','sl','p']].to_numpy()
    return T
def run(M,ts,risk=.01,tgt=.10,dstop=.02,dkill=.03,E0=1e7,start=None,end=None,capR=.03):
    mon=pd.factorize(M.month)[0];i0=0 if start is None else int(np.argmax(M.month>=start));i1=len(M.o) if end is None else int((M.month<=end).sum())
    S,bd,bo,lev,n=account(M.h,M.l,M.o,M.dk,mon,pack(ts),len(ts),risk,tgt,dstop,dkill,E0,i0,i1,capR)
    s=pd.DataFrame(S,columns=['s','e','wd','we'],index=M.days[:len(S)]).dropna(subset=['s']);g=s.groupby(s.index.strftime('%Y-%m'))
    m=pd.DataFrame(dict(start=g.s.first(),end=g.e.last(),worst_day=g.wd.min()-1,min_eq=g.we.min()));m['ret']=m.end/m.start-1
    return m,s,dict(risk=risk,months=len(m),hit=(m.ret>=tgt-1e-4).sum(),pos=(m.ret>0).sum(),mean=m.ret.mean(),worst_m=m.ret.min(),worst_day=s.wd.min()-1,min_eq=s.we.min(),end=s.e.iloc[-1],maxdd=(s.we/s.e.cummax().shift().fillna(E0)-1).min(),breach_d=bd,breach_o=bo,maxlev=lev,n=n)

"""v2: N strategies + cushion-based sizing. Limits at 70% of the rules: day -3.5%, overall -7%, open risk 2.1% of initial."""
import numpy as np,pandas as pd
from numba import njit
import engine as E,logic as G
YEN=G.YEN
@njit(cache=True)
def account(h,l,day,mon,T,ns,k,rmax,dl,floor,buf,E0,i0,i1,capR,bal0=0.,k2=0.,tgt=0.,o=np.zeros(1)):
    nd=day[i1-1]+1;S=np.full((nd,4),np.nan);bal=bal0 if bal0>0 else E0;ptr=np.zeros(ns,np.int64);op=np.zeros(ns,np.bool_);lots=np.zeros(ns)
    cd=-1;ds=bal;ntr=0;lev=0.;mr=0.;lock=False
    for s in range(ns):
        while T[s,ptr[s],0]<i0: ptr[s]+=1
    for q in range(i0,i1):
        if day[q]!=cd: cd=day[q];ds=bal;S[cd,0]=bal;S[cd,2]=1.;S[cd,3]=bal
        for s in range(ns):
            if T[s,ptr[s],0]==q:
                if lock: ptr[s]+=1;continue
                r=0.;nt=0.
                for z in range(ns):
                    if op[z]: r+=lots[z]*T[z,ptr[z],4]*YEN;nt+=lots[z]*T[z,ptr[z],5]*YEN
                # realised balance minus every open stop (x buf for gaps) must stay above both internal lines
                room=min(bal-ds*(1-dl),bal-E0*floor)/buf-r
                R=min(min(k*(bal-E0*floor)+k2*max(0.,bal-E0),rmax*bal),min(room,E0*capR-r))
                L=min(np.floor(R/(T[s,ptr[s],4]*YEN)*100)/100,30.)
                if L<.01: ptr[s]+=1;continue
                lots[s]=L;op[s]=True;ntr+=1;mr=max(mr,r+L*T[s,ptr[s],4]*YEN);lev=max(lev,(nt+L*T[s,ptr[s],5]*YEN)/bal)
        eq=bal;anyo=False
        for s in range(ns):
            if op[s]:
                t=T[s,ptr[s]];anyo=True
                w=(l[q]-t[5]) if t[2]>0 else (t[5]-h[q]-E.SP)
                if t[1]==q: w=min(max(w,min(t[3],-t[4]-E.SL_)),t[3])
                eq+=w*lots[s]*YEN
        if anyo: S[cd,2]=min(S[cd,2],eq/ds);S[cd,3]=min(S[cd,3],eq)
        for s in range(ns):
            if op[s] and T[s,ptr[s],1]==q: bal+=T[s,ptr[s],3]*lots[s]*YEN;op[s]=False;ptr[s]+=1
        if tgt>0 and not lock:                 # month target: close everything at next open once net equity reaches it
            e2=bal
            if q+1<i1 and day[q+1]==cd:
                for s in range(ns):
                    if op[s]:
                        t=T[s,ptr[s]];e2+=((o[q+1]-t[5]-E.SL_) if t[2]>0 else (t[5]-o[q+1]-E.SP-E.SL_))*lots[s]*YEN
            if e2>=tgt:
                lock=True;bal=e2
                for s in range(ns):
                    if op[s]: op[s]=False;ptr[s]+=1
        S[cd,1]=bal
    return S,lev,ntr,mr
def run(M,ts,k=.1,rmax=.015,dl=.035,floor=.93,buf=1.15,E0=1e7,start=None,end=None,capR=.021):
    i0=0 if start is None else int(np.argmax(M.month>=start));i1=len(M.o) if end is None else int((M.month<=end).sum())
    S,lev,n,mr=account(M.h,M.l,M.dk,pd.factorize(M.month)[0],G.pack(ts),len(ts),k,rmax,dl,floor,buf,E0,i0,i1,capR)
    s=pd.DataFrame(S,columns=['s','e','wd','we'],index=M.days[:len(S)]).dropna(subset=['s']);g=s.groupby(s.index.strftime('%Y-%m'))
    m=pd.DataFrame(dict(start=g.s.first(),end=g.e.last(),worst_day=g.wd.min()-1,min_eq=g.we.min()));m['ret']=m.end/m.start-1
    return m,s,dict(k=k,rmax=rmax,months=len(m),mean=m.ret.mean(),mean_init=(m.end-m.start).mean()/E0,med=m.ret.median(),pos=(m.ret>0).sum(),worst_m=m.ret.min(),worst_day=s.wd.min()-1,min_eq=s.we.min()/E0,end=s.e.iloc[-1]/E0,peakdd=(s.we/s.e.cummax().shift().fillna(E0)-1).min(),open_risk=mr/E0,lev=lev,n=n)
def vote_of(M):
    pc=M.D.c.shift();return np.sign(sum(np.sign(pc-pc.rolling(k).mean()).fillna(0) for k in (3,5,10,20,50))).to_numpy()
def signals(M):
    """dict A..E, each max one trade/day in the direction of the daily vote, flat before server 23:30."""
    A,B=G.signals(M);dk=np.arange(M.nd);v=vote_of(M);rs=G.reset_minute(M.days)+5
    last=pd.Series(np.arange(len(M.o))).groupby(M.dk).last().to_numpy();xt=np.minimum(M.at(dk,G.EXIT),last);out=dict(A=A,B=B)
    # C: 01:00-03:05 range breakout; E: 01:00-15:30 range breakout
    for nm,b,sl,tp in (('C',185,.3,2),('E',930,.3,1)):
        g=M.rng(60,b);i=M.at(dk,b);o=M.o[np.minimum(i,len(M.o)-1)];X=[]
        for D,px in ((1,g.h.to_numpy()+E.SP),(-1,g.l.to_numpy())):
            ok=(i<xt)&~np.isnan(M.atr)&~np.isnan(px)&((o+E.SP<px) if D>0 else (o>px))&(v==D)
            X.append(pd.DataFrame(dict(i=i,D=D,type=1,px=px,sl=sl*M.atr,tp=tp*sl*M.atr,exp=np.minimum(M.at(dk,G.LAST_ENTRY)-1,xt-1),xt=xt))[ok])
        out[nm]=M.run(pd.concat(X))
    # D: first closed 15-min bar in 15:30-20:00 that is >0.3 ATR beyond the day open in vote direction -> market
    b=M.d.set_index('ts').resample('15min').c.last().dropna();nx=np.searchsorted(M.ts.to_numpy(),(b.index+pd.Timedelta(minutes=15)).to_numpy())
    q=nx<len(M.o);b=b[q];nx=nx[q];dd=M.dk[nx];mod=M.mod[nx];at=M.atr[dd];vv=v[dd]
    dev=(b.to_numpy()-M.D.o.to_numpy()[dd])/at*vv
    m=(b.index.normalize()==M.days[dd])&(mod>=930)&(mod<1200)&(vv!=0)&(dev>.3)&(nx<xt[dd])
    z=pd.DataFrame(dict(i=nx,D=vv,type=0,px=0.,sl=.2*at,tp=.4*at,exp=0,xt=xt[dd],dd=dd))[m].groupby('dd').head(1)
    out['D']=M.run(z);return out

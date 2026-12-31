from eng import *
from sig import signals
JPY=15000.0; INIT=1e7
@njit(cache=True)
def sim(o,h,l,c,uday,umin,month1,ei,ed,sl,tr,xi,strat,risk,maxpos,dlim,tlim,capfrac,taper,reset_on,swap,lock,mult,mlow=0.,rp=0.,rf=0.):
    MP=60; pd_=np.zeros(MP);pe=np.zeros(MP);ps=np.zeros(MP);pt=np.zeros(MP);pb=np.zeros(MP);pl=np.zeros(MP);px_=np.zeros(MP,np.int64);pk=np.zeros(MP,np.int64);pi=np.zeros(MP,np.int64);on=np.zeros(MP,np.bool_);r0=np.zeros(MP)
    INIT=1e7;bal=INIT;J=15000.;ne=len(ei);k=0
    T=[]; n=len(o); day_eq=INIT;prev_day_eq=INIT;halt=False;dead=False;mst=INIT;mlock=False;mpk=INIT
    deq=np.zeros(n); minday=0.;mintot=1e18;peak=INIT;mdd=0.;maxopen=0;maxrisk=0.;maxlots=0.;ndis=0;resets=[];nhalt=0;maxnot=0.;worstday=np.zeros(n)
    withdrawn=0.
    while k<ne and ei[k]<=0:k+=1
    for i in range(1,n):
        newday=uday[i]!=uday[i-1]
        if newday:
            eq=bal
            for p in range(MP):
                if on[p]:
                    if swap!=0. : bal-=swap*J*pl[p]; eq-=swap*J*pl[p]
                    mk=o[i] if pd_[p]>0 else o[i]+0.3
                    eq+=pd_[p]*(mk-pe[p])*J*pl[p]
            if reset_on and month1[i] and eq>=INIT*1.10:
                w=eq-INIT; bal-=w;withdrawn+=w;eq=INIT;peak=INIT;resets.append((i,w))
            prev_day_eq=min(day_eq,eq) if (len(resets)>0 and resets[-1][0]==i) else day_eq;day_eq=eq;halt=False
            if month1[i]: mst=eq;mlock=False;mpk=eq
        # exits
        for p in range(MP):
            if not on[p]: continue
            d=pd_[p];done=False
            if d>0:
                if i>=px_[p]: x=o[i]-.05;done=True
                elif l[i]<=ps[p]: x=min(o[i],ps[p])-.05;done=True
            else:
                if i>=px_[p]: x=o[i]+.35;done=True
                elif h[i]+.3>=ps[p]: x=max(o[i]+.3,ps[p])+.05;done=True
            if done:
                pnl=d*(x-pe[p])*J*pl[p];bal+=pnl;on[p]=False;T.append((pi[p],i,d,pk[p],pl[p],d*(x-pe[p]),pnl,r0[p]))
        # entries
        while k<ne and ei[k]<=i:
            if ei[k]==i and not halt and not mlock and umin[i]>3:
                s=strat[k];cnt=0;lt=0.;rk=0.;eqn=bal
                for p in range(MP):
                    if on[p]:
                        if pk[p]==s:cnt+=1
                        lt+=pl[p]; rk+=max(0.,pd_[p]*(pe[p]-ps[p])+.05)*J*pl[p]; eqn+=pd_[p]*((o[i] if pd_[p]>0 else o[i]+.3)-pe[p])*J*pl[p]
                if cnt<maxpos[s] and risk[s]>0:
                    e=o[i]+(.35 if ed[k]>0 else -.05); per=(sl[k]+.05)*J
                    room=min(eqn-INIT*(1-tlim),eqn-day_eq*(1-dlim))
                    b=risk[s]*INIT*mult[k]
                    if taper>0: b*=min(1.,max(0.,(eqn-INIT*(1-tlim))/(taper*INIT)))
                    b=min(b,capfrac*INIT-rk,room-rk)
                    lots=np.floor(b/per*100)/100 if b>0 else 0.
                    lots=min(lots,30.)
                    if lots>=.01:
                        for p in range(MP):
                            if not on[p]:
                                on[p]=True;pd_[p]=ed[k];pe[p]=e;ps[p]=e-ed[k]*sl[k];pt[p]=tr[k];pb[p]=e;pl[p]=lots;px_[p]=xi[k];pk[p]=s;pi[p]=i;r0[p]=lots*per
                                rk+=lots*per;break
                        maxrisk=max(maxrisk,rk)
            k+=1
        # same-bar stop, trail, mark worst
        wq=bal;no=0;lt=0.
        for p in range(MP):
            if not on[p]: continue
            d=pd_[p]
            if pi[p]==i and ((d>0 and l[i]<=ps[p]) or (d<0 and h[i]+.3>=ps[p])):
                x=ps[p]-d*.05;pnl=d*(x-pe[p])*J*pl[p];bal+=pnl;wq+=pnl;on[p]=False;T.append((pi[p],i,d,pk[p],pl[p],d*(x-pe[p]),pnl,r0[p]));continue
            no+=1;lt+=pl[p]
            wq+=d*((l[i] if d>0 else h[i]+.3)-pe[p])*J*pl[p]
        maxopen=max(maxopen,no);maxlots=max(maxlots,lt);maxnot=max(maxnot,lt*J/150*c[i]*0+lt)
        base=day_eq if umin[i]>3 else max(day_eq,prev_day_eq)
        if wq<base*.95 or wq<INIT*.9: ndis+=1
        minday=min(minday,wq/day_eq-1);mintot=min(mintot,wq)
        if no>0 and (wq<=day_eq*(1-dlim) or wq<=INIT*(1-tlim)):
            nhalt+=1;halt=True
            for p in range(MP):
                if on[p]:
                    d=pd_[p];x=(l[i] if d>0 else h[i]+.3)-d*.05;pnl=d*(x-pe[p])*J*pl[p];bal+=pnl;on[p]=False;T.append((pi[p],i,d,pk[p],pl[p],d*(x-pe[p]),pnl,r0[p]))
        eq=bal
        for p in range(MP):
            if on[p]:
                d=pd_[p]
                if d>0:
                    pb[p]=max(pb[p],h[i]); 
                    if pt[p]>0: ps[p]=max(ps[p],pb[p]-pt[p])
                else:
                    pb[p]=min(pb[p],l[i]+.3)
                    if pt[p]>0: ps[p]=min(ps[p],pb[p]+pt[p])
                eq+=d*((c[i] if d>0 else c[i]+.3)-pe[p])*J*pl[p]
        mpk=max(mpk,eq);g_=mpk/mst-1
        if not mlock and i+1<n and ((mlow>0 and eq<=mst*(1-mlow)) or (rp>0 and g_>=rp and eq/mst-1<=(rf if rf>0 else g_/2))):
            mlock=True
            for p in range(MP):
                if on[p]: px_[p]=i+1
        if lock>0 and not mlock and eq>=mst*(1+lock) and i+1<n:
            mlock=True
            for p in range(MP):
                if on[p]: px_[p]=i+1
        peak=max(peak,eq);mdd=max(mdd,(peak-min(wq,eq))/peak);deq[i]=eq+withdrawn;worstday[i]=wq
    return T,deq,worstday,minday,mintot,mdd,maxopen,maxrisk,maxlots,ndis,nhalt,resets
NM=['C1','C2L','C3','C4','C2']
def go(A,e,risk,maxpos=(1,1,1,1,1),dlim=.03,tlim=.06,cap=.03,taper=0.,reset=True,swap=0.,lock=0.,mult=None,mlow=0.,rp=0.,rf=0.):
    e=e[e.s.isin([n for n in NM if risk[NM.index(n)]>0])]
    if not hasattr(A,'ud'):
        u=A.d.utc; A.ud=u.values.astype('datetime64[D]').astype(np.int64);A.um=(u.dt.hour*60+u.dt.minute).values
        mo=u.dt.year.values*12+u.dt.month.values; f=np.zeros(len(u),bool);f[1:]=mo[1:]!=mo[:-1];A.m1=f;A.mo=mo
    T,q,w,md,mt,mdd,mo_,mr,ml,nd,nh,rs=sim(A.o,A.h,A.l,A.c,A.ud,A.um,A.m1,e.ei.values.astype(np.int64),e.d.values.astype(float),e.sl.values.astype(float),e.tr.values.astype(float),e.xi.values.astype(np.int64),e.s.map(NM.index).values.astype(np.int64),np.array(risk,float),np.array(maxpos,np.int64),dlim,tlim,cap,taper,reset,swap,lock,np.ones(len(e)) if mult is None else mult[e.index].values.astype(float),mlow,rp,rf)
    T=pd.DataFrame(T,columns=['i','x','d','s','lots','usd','pnl','risk']); 
    # monthly return: equity at first bar of UTC month vs previous (withdrawals added back), relative to that month's starting equity
    ix=np.r_[1,np.flatnonzero(A.m1),len(q)-1]; Q=q.copy();Q[0]=INIT
    starts=[]; res=dict((i,x) for i,x in rs); wd=0; m=[]
    lab=[]
    for a,b in zip(ix[:-1],ix[1:]):
        s=INIT if a==1 else Q[a-1]-wd
        if a in res: wd+=res[a]; s=s-res[a]
        en=Q[b-1]-wd if b!=len(q)-1 else Q[-1]-wd
        m.append(en/s-1);lab.append(f'{(A.mo[a]-1)//12}-{(A.mo[a]-1)%12+1:02d}')
    return dict(T=T,q=q,m=pd.Series(m,lab),minday=md,mintot=mt/INIT-1,mdd=mdd,maxopen=mo_,maxrisk=mr/INIT,maxlots=ml,ndis=nd,w=w,nhalt=nh,resets=len(rs),wd=sum(x for _,x in rs))
def line(r,n=''):
    m=r['m'];t=r['T'];print(f"{n:34s} tr{len(t):4d} mean{m.mean()*100:5.2f}% med{m.median()*100:5.2f} min{m.min()*100:6.2f} >=2%:{(m>=.02).sum()}/{len(m)} neg{(m<0).sum()} | PF{t.pnl[t.pnl>0].sum()/-t.pnl[t.pnl<0].sum():.2f} DD{r['mdd']*100:.1f} worstday{r['minday']*100:.2f} low{r['mintot']*100:.2f} maxrisk{r['maxrisk']*100:.2f} halts{r['nhalt']} DQ{r['ndis']} resets{r['resets']}")

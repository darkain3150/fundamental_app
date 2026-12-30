"""Account layer. Trades of all books compete for one account that restarts every month. Conclusions are read from (a) the 9 calendar months and (b) every possible 21-day start."""
from bk import *
@njit(cache=True)
def acc(o,h,l,sp,sl,at,di,q,p,d,e,J,R,stop,rk,b0,b1,cap,target,floor,mode,maxc,ccy1,ccy2):
    """returns final return, worst day, lowest equity, highest equity, trades, bar of target. mode 0 constant risk, 1 risk grows with distance to target / shrinks near it, never above the cap"""
    n=len(q);S=60;sl_=np.full(S,-1);u=np.zeros(S);eq=1.;wd=0.;lo=1.;d0=1.;cd=-1;halt=False;done=-1;nt=0;ptr=np.searchsorted(q,b0);hi=1.;cnt=np.zeros(8)
    for b in range(b0,b1):
        for s in range(S):
            i=sl_[s]
            if i>=0 and J[i]<=b:
                eq+=u[s]*R[i]/stop[i];sl_[s]=-1;cnt[ccy1[p[i]]]-=d[i];cnt[ccy2[p[i]]]+=d[i]
        fl=0.;wl=0.;op=0.
        for s in range(S):
            i=sl_[s]
            if i>=0:
                k=p[i];of=0. if d[i]>0 else sp[k];a=at[q[i],k]*stop[i];fl+=u[s]*(d[i]*(o[b,k]+of-e[i])-sl[k])/a;wl+=u[s]*d[i]*((l[b,k] if d[i]>0 else h[b,k])+of-e[i])/a;op+=u[s]
        E=eq+fl
        if di[b]!=cd:cd=di[b];d0=E;halt=False
        wd=min(wd,(eq+wl)-d0);lo=min(lo,eq+wl);hi=max(hi,E)
        flat=False
        if target>0 and E>=1+target:flat=True;done=b
        if E-d0<-.033 or E<floor:flat=True;halt=True
        if flat:
            for s in range(S):
                i=sl_[s]
                if i>=0:
                    sl_[s]=-1;cnt[ccy1[p[i]]]-=d[i];cnt[ccy2[p[i]]]+=d[i]
            eq=E;op=0.
            if done>=0:return eq-1,wd,lo,hi,nt,done
        while ptr<n and q[ptr]<=b:
            i=ptr;ptr+=1
            if q[i]<b or halt or E<floor+.008 or E-d0<-.022:continue
            r=rk[i]
            if mode==1:r=r*min(1.6,max(.5,(1+target-E)/target))
            if op+r>cap:r=cap-op
            if r<.0015 or J[i]<=b:continue
            x=cnt[ccy1[p[i]]]+d[i];y=cnt[ccy2[p[i]]]-d[i]
            if abs(x)>maxc or abs(y)>maxc:continue
            dup=False
            for s in range(S):
                if sl_[s]>=0 and p[sl_[s]]==p[i] and d[sl_[s]]==d[i]:dup=True
            if dup:continue
            for s in range(S):
                if sl_[s]<0:sl_[s]=i;u[s]=r;op+=r;nt+=1;cnt[ccy1[p[i]]]+=d[i];cnt[ccy2[p[i]]]-=d[i];break
    fl=0.
    for s in range(S):
        i=sl_[s]
        if i>=0:k=p[i];of=0. if d[i]>0 else sp[k];fl+=u[s]*(d[i]*(o[min(b1,len(o)-1),k]+of-e[i])-sl[k])/(at[q[i],k]*stop[i])
    return eq+fl-1,wd,lo,hi,nt,-1
MB=[np.flatnonzero(lv.mon==m)[0] for m in range(1,NMO+1)]+[N-1];WD=np.flatnonzero(ddow<5)
def merge(B,w):
    q=np.concatenate([b.q for b in B]);f=lambda a:np.concatenate([getattr(b,a) for b in B]);rk=np.concatenate([np.full(len(b.q),x) for b,x in zip(B,w)]);o=np.argsort(q,kind='stable');return dict(q=q[o],p=f('p')[o],d=f('d')[o],e=f('e')[o],J=f('J')[o],R=f('R')[o],stop=f('stop')[o],rk=rk[o])
def play(T,target=0.,cap=.021,floor=.932,mode=0,maxc=4,starts=None,scale=1.):
    a=(M.o,M.h,M.l,M.sp,M.sl,AT5,di,T['q'],T['p'],T['d'],T['e'],T['J'],T['R'],T['stop'],T['rk']*scale);g=lambda x,y:acc(*a,int(x),int(y),cap,target,floor,mode,maxc,B1,B2);return np.array([g(x,y) for x,y in (starts or list(zip(MB[:-1],MB[1:])))])
ROLL=[(D0[WD[i]],D0[WD[i+21]] if i+21<len(WD) else N-1) for i in range(0,len(WD)-20,2)]
def show(nm,T,**k):
    m=play(T,**k);r=play(T,starts=ROLL,**k);print(f"{nm:46s} {m[:,0].mean()*100:+5.2f}% {np.round(m[:,0]*100,1)} >=4: {(m[:,0]>=.0399).sum()} | any start: mean {r[:,0].mean()*100:+5.2f}% >=4 {(r[:,0]>=.0399).mean()*100:3.0f}% <-5 {(r[:,0]<-.05).mean()*100:3.0f}% | day {min(m[:,1].min(),r[:,1].min())*100:.2f} low {min(m[:,2].min(),r[:,2].min())*100:.1f} n {m[:,4].mean():.0f}",flush=True);return m,r

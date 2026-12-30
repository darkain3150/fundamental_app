"""Round 4: concepts taken from public trading-system forums (ideas only; no claimed result is trusted). Each has its own where/when/how-in/how-out."""
from pool import *
B=[];MB_=M
@njit(cache=True)
def pend(o,h,l,sp,sl,bad,q,p,d,x,kind,exp):
    "resting orders at bid-chart level x. kind 1 stop, 0 limit (must trade 0.2 pip-equivalent through). returns fill bar (-1 none), fill price"
    n=len(q);J=np.full(n,-1);E=np.zeros(n)
    for i in range(n):
        k=p[i];D=d[i];a=sp[k] if D>0 else 0.
        for j in range(q[i],min(len(o)-3,exp[i])):
            if bad[j]:continue
            if kind==1:
                if D*((h[j,k] if D>0 else l[j,k])-x[i])>=0:J[i]=j;E[i]=(max(o[j,k],x[i]) if D>0 else min(o[j,k],x[i]))+a+D*sl[k];break
            else:
                y=l[j,k]+a if D>0 else h[j,k]
                if D*(y-x[i])<=-sl[k]:J[i]=j;E[i]=min(x[i],o[j,k]+a) if D>0 else max(x[i],o[j,k]);break
    return J,E
def order(name,q,p,d,x,kind,exp,stopx=None,tpx=None,oco=None,**k):
    q,p,d=[np.asarray(v,np.int64) for v in(q,p,d)];x=np.asarray(x,float);J,E=pend(M.o,M.h,M.l,M.sp,M.sl,np.asarray(M.bad),q,p,d,x,kind,np.asarray(exp,np.int64));g=J>=0
    if oco is not None:                                    # first fill of each group only
        o=np.argsort(np.where(g,J,10**9),kind='stable');seen=set();kk=np.zeros(len(q),bool)
        for i in o:
            if g[i] and oco[i] not in seen:seen.add(oco[i]);kk[i]=True
        g=kk
    a=AT5[np.maximum(J,0),p]
    if stopx is not None:k['stop']=np.clip(np.abs(E-np.asarray(stopx))/a,.08,3)[g]
    if tpx is not None:k['tp']=np.clip(d*(np.asarray(tpx)-E)/a,.05,6)[g]
    for z in('mx','clock'):
        if z in k and np.ndim(k[z]):k[z]=np.asarray(k[z])[g]
    B.append(Book(name,J[g],p[g],d[g],e=E[g],**k))
CH=np.flatnonzero(costA<.12);wks=np.unique(lv.wkid);WI=np.searchsorted(wks,lv.wkid);W0=np.searchsorted(WI,np.arange(len(wks)));W1=np.append(W0[1:],N)
wr=[(M.h[a:b].max(0),M.l[a:b].min(0),M.o[a],M.c[b-1]) for a,b in zip(W0,W1)]
# E weekly range method: wait for the middle of last week's range; bigger range than the week before -> fade its direction, smaller -> go with it
r=[]
for i in range(2,len(wks)):
    H1,L1,O1,C1=wr[i-1];H0,L0,_,_=wr[i-2]
    for p in CH:
        dr=np.sign(C1[p]-O1[p]);big=(H1[p]-L1[p])>(H0[p]-L0[p]);d=int(-dr if big else dr);mid=(H1[p]+L1[p])/2
        if d*(M.o[W0[i],p]-mid)>0:r.append((W0[i],p,d,mid,W1[i]-60,L1[p] if d>0 else H1[p],H1[p] if d>0 else L1[p]))
r=list(zip(*r));order('week: middle of last range, target its end',r[0],r[1],r[2],r[3],0,r[4],r[5],r[6],mx=1360)
# F weekly opening range: first 24h, stop orders both sides, one try a week
r=[];mt=[]
for i in range(len(wks)):
    a=W0[i];m=a+272
    if W1[i]-a<1000:continue
    hi,lo=M.h[a:m].max(0),M.l[a:m].min(0);m2=a+544;h2,l2=M.h[a:m2].max(0),M.l[a:m2].min(0)
    for p in CH:
        for d in(1,-1):
            r.append((m,p,d,hi[p] if d>0 else lo[p],W1[i]-200,lo[p] if d>0 else hi[p],i*100+p));mt.append((m2,p,d,(l2[p]+.15*(h2[p]-l2[p])) if d>0 else (h2[p]-.15*(h2[p]-l2[p])),W1[i]-200,l2[p]-.15*(h2[p]-l2[p]) if d>0 else h2[p]+.15*(h2[p]-l2[p]),(h2[p]+l2[p])/2,i*100+p))
r=list(zip(*r));order('week: opening range break, one try',*r[:4],1,r[4],r[5],oco=r[6],mx=1100);mt=list(zip(*mt));order('week: Mon-Tue extreme holds, back to middle',*mt[:4],0,mt[4],mt[5],mt[6],oco=mt[7],mx=800)
# C inside hour in the direction of the day/week open, London morning, stop entry, other side of the bar as stop
b=Bars(60);ib=(b.h<sh(b.h))&(b.l>sh(b.l));dO=M.o[D0][b.d];wO=M.o[W0][WI[b.e]]
for nm,O in(('day',dO),('week',wO)):
    r=[]
    for i,p in zip(*np.nonzero(ib&((b.LM>=360)&(b.LM<900))[:,None])):
        if costA[p]<.08 and b.e[i]+1<N-5:
            for d in(1,-1):
                x=b.h[i,p] if d>0 else b.l[i,p]
                if d*(x-O[i,p])>0:r.append((b.e[i]+1,p,d,x,b.e[i]+37,b.l[i,p] if d>0 else b.h[i,p]))
    r=list(zip(*r));order(f'inside hour, side of the {nm} open',*r[:4],1,r[4],r[5],clock=22*60,trail=.5,act=.4)
# K hunt, displacement, run: yesterday's extreme pierced and strongly reclaimed; rest at half of the reclaiming move
PH=np.vstack([np.full((1,28),np.nan),np.maximum.reduceat(M.h,D0)[:-1]]);PL=np.vstack([np.full((1,28),np.nan),np.minimum.reduceat(M.l,D0)[:-1]]);r=[];hs=pd.DataFrame(M.h).rolling(24).max().to_numpy();ls=pd.DataFrame(M.l).rolling(24).min().to_numpy()
for p in CH:
    for d in(1,-1):
        lvl=(PL if d>0 else PH)[di,p];ex=(ls if d>0 else hs)[:,p];z=(d*(ex-lvl)<0)&(d*(M.c[:,p]-lvl)>.12*AT5[:,p])&(d*(M.c[:,p]-ex)>.25*AT5[:,p]);i=np.flatnonzero(z&~np.roll(z,1));seen=set()
        for j in i:
            if di[j] not in seen and j<N-60 and not M.bad[j]:seen.add(di[j]);r.append((j+1,p,d,(M.c[j,p]+ex[j])/2,j+49,ex[j]-d*.03*AT5[j,p]))
r=list(zip(*r));order('hunt, reclaim, enter at half, run',*r[:4],0,r[4],r[5],trail=.8,act=.6,mx=816)
# J three pushes then loss of the last swing
b1=Bars(60);P_=piv_(b1.h,b1.l,3);
def three(b):
    H=b.h;s=np.zeros((b.n,28),int)
    for p in CH:
        ph=[];pl=[]
        for i in range(8,b.n):
            j=i-3
            if H[j,p]==H[j-3:i+1,p].max():ph.append((j,H[j,p]));
            if b.l[j,p]==b.l[j-3:i+1,p].min():pl.append((j,b.l[j,p]))
            if len(ph)>2 and len(pl)>1 and ph[-1][1]>ph[-2][1]>ph[-3][1] and i-ph[-3][0]<60 and b.c[i,p]<pl[-1][1]<=b.c[i-1,p]:s[i,p]=-1
            if len(pl)>2 and len(ph)>1 and pl[-1][1]<pl[-2][1]<pl[-3][1] and i-pl[-3][0]<60 and b.c[i,p]>ph[-1][1]>=b.c[i-1,p]:s[i,p]=1
    return s
s3=three(b1);i,p=np.nonzero(s3[:-1]);q=b1.e[i]+1;g=~lv.bad[np.minimum(q,N-1)]&(q<N-5);B.append(Book('three pushes, last swing lost',q[g],p[g],s3[i,p][g],stop=.6,tp=1.,mx=816))
# I three averages of three time frames agree (onset), exit when the middle one is lost ~ trail
u=lambda b,n=60:np.sign(b.c-sma(b.c,n));b4,b5=Bars(240),Bars(5);e5=np.arange(N);k4=np.maximum(np.searchsorted(b4.e,e5,side='right')-1,0);k1=np.maximum(np.searchsorted(b1.e,e5,side='right')-1,0);t=np.nan_to_num(u(b4)[k4])+np.nan_to_num(u(b1)[k1])+np.nan_to_num(np.sign(M.c-sma(M.c,60)));s=np.where(np.abs(t)==3,np.sign(t),0);s=np.where(s!=np.roll(s,1,0),s,0);i,p=np.nonzero(s[:-1]);g=~lv.bad[i+1]&(costA[p]<.12);q,p,d=once(i[g]+1,p[g],s[i,p][g].astype(int),272);B.append(Book('three averages agree',q,p,d,stop=.5,trail=1.,act=.5,mx=816))
# B oscillator cross on smoothed candles with hook exit (4h); exit = hook simulated bar by bar below
rs_=rsi(b4.c,13);gr,rd=sma(rs_,2),sma(rs_,7);x=X(gr,rd);ha=np.sign((b4.o+b4.h+b4.l+b4.c)/4-pd.DataFrame((b4.o+b4.c)/2).ewm(alpha=.5).mean().shift().to_numpy());sg_=np.where(x==ha,x,0)
def manual(name,q,p,d,xb,stop):
    "exit at a given bar unless the disaster stop is hit first"
    b=Book(name,q,p,d,stop=stop,mx=np.maximum(np.asarray(xb)-np.asarray(q),2));return b
Q,Pp,D,Xb=[],[],[],[]
for i,p in zip(*np.nonzero(np.nan_to_num(sg_[:-1]))):
    d=sg_[i,p];
    if costA[p]>.12:continue
    j=i+1
    while j<b4.n-1 and d*(gr[j,p]-gr[j-1,p])>0:j+=1
    if b4.e[i]+1<N-5 and not lv.bad[b4.e[i]+1]:Q.append(b4.e[i]+1);Pp.append(p);D.append(d);Xb.append(b4.e[j]+1)
B.append(manual('oscillator cross, leave on hook',Q,Pp,D,Xb,1.))
# A strength gap opens (one up, one down, both accelerating) ; leave when either strength line hooks
for L,nm,st in((96,'8h lines',.7),(272,'1d lines',1.)):
    v=lc-pd.DataFrame(lc).ewm(span=L).mean().to_numpy();v=v/sg8/L**.5;sl=v-np.roll(v,12,0);Q,Pp,D,Xb=[],[],[],[]
    for q in at_clock(600).tolist()+at_clock(960).tolist():
        if q<3000 or q>N-900:continue
        x=v[q-1];y=sl[q-1];up=np.where(y>0,x,-9);dn=np.where(y<0,x,9);a=up.argmax();c_=dn.argmin();p=np.flatnonzero(((B1==a)&(B2==c_))|((B1==c_)&(B2==a)))
        if len(p) and up[a]>.4 and dn[c_]<-.4 and costA[p[0]]<.2:
            j=q
            while j<q+800 and v[j,a]-v[j-24,a]>-.1 and v[j,c_]-v[j-24,c_]<.1:j+=1
            Q.append(q);Pp.append(p[0]);D.append(1 if B1[p[0]]==a else -1);Xb.append(j+1)
    B.append(manual(f'strength gap opens, leave on hook ({nm})',Q,Pp,D,Xb,st));B.append(manual(f'control: opposite side ({nm})',Q,Pp,-np.array(D),Xb,st))
# G one currency against all others; one stop and one target for the whole group
def basket(name,sc,q0,T,St,mx=1360,sg=1,ex=0):
    Q,Pp,D,Jx=[],[],[],[]
    for s,q in zip(sc,q0):
        if np.isnan(s).any() or q>N-mx-5 or q<3000:continue
        a=np.abs(s).argmax();sd_=sg*np.sign(s[a]);ps=np.flatnonzero(((B1==a)|(B2==a))&(costA<.2));d=np.where(B1[ps]==a,sd_,-sd_).astype(int);w=(M.c[q:q+mx][:,ps]-M.o[q,ps])*d/AT5[q,ps];g=w.mean(1)-costA[ps].mean();h=np.flatnonzero((g>=T)|(g<=-St));j=q+(h[0]+1 if len(h) else mx-1);Q+=[q]*len(ps);Pp+=list(ps);D+=list(d);Jx+=[j]*len(ps)
    B.append(manual(name,Q,Pp,D,Jx,2.5))
qd=at_clock(125);qd=qd[qd>5500];
for L,nm in((272,'1d'),(1360,'5d'),(5440,'20d')):
    s=ret8(qd,L)
    for sg in(1,-1):basket(f'basket: strongest currency {nm} {"follow" if sg>0 else "fade"}',s,qd,.5,.5,sg=sg)
# H coin entry with a 3 x day range trail
rg=np.random.default_rng(0);q=np.repeat(at_clock(600),4);B.append(Book('coin entry, 3x trail (persistence test)',q,rg.choice(CH,len(q)),rg.choice([-1,1],len(q)),stop=3.,trail=3.,mx=8000))
if __name__=='__main__':
    t=table(B);t['h1']=[np.nanmean(b.R[lv.mon[b.q]<=5]) if len(b.q) else np.nan for b in sorted(B,key=lambda b:0)] and [dict((b.name,np.nanmean(b.R[lv.mon[b.q]<=5])) for b in B)[n] for n in t.book];t['h2']=[dict((b.name,np.nanmean(b.R[lv.mon[b.q]>5])) for b in B)[n] for n in t.book];t['Rstop']=[dict((b.name,np.mean(b.R/b.stop)) for b in B)[n] for n in t.book];print(t.round(2).to_string(index=False))

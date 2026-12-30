"""JOIN: the four layers are connected only here, and only here money is the yardstick. Every layer can be switched to its neutral stand-in. Views and moments are chosen on the other 8 months (10 days purged)."""
import labs0,sys
from sets import *
from constitution import H
import LF
MO=range(1,10)
def fund():
    c=LF.ctxF();S_={n:LF.xs(np.where(np.isfinite(x:=np.asarray(v['f'](c),float)*np.ones((c.nD,8))),x,0.)) for n,v in H['fundamental'].items()};f=np.vstack([c.V[5:]-c.V[:-5],np.full((5,8),np.nan)])/c.sig;I={}
    for n,s in S_.items():
        ok=(s.std(1)>1e-15)&~np.isnan(f).any(1);x=np.full(c.nD,np.nan);x[ok]=LF.ic(s[ok],f[ok]);I[n]=x
    return c,S_,I
def tstat(x,h=5):
    x=x[~np.isnan(x)];n=len(x)
    if n<30:return 0
    e=x-x.mean();v=(e*e).sum()
    for l in range(1,h):v+=2*(1-l/h)*(e[l:]*e[:-l]).sum()
    return x.sum()/np.sqrt(max(v,.3*(e*e).sum()))
def score(c,S_,I,roll=0):
    "composite view of each currency; for month m only views that worked in the other months"
    out=np.zeros((c.nD,8));mo=np.asarray(c.day.month);rk_=lambda s:(LF.ord_(s)-3.5)*(s.std(1,keepdims=True)>1e-15);used={}
    if roll:
        S_={n:np.roll(s,roll,0) for n,s in S_.items()};f=np.vstack([c.V[5:]-c.V[:-5],np.full((5,8),np.nan)])/c.sig;I={}
        for n,s in S_.items():ok=(s.std(1)>1e-15)&~np.isnan(f).any(1);x=np.full(c.nD,np.nan);x[ok]=LF.ic(s[ok],f[ok]);I[n]=x
    for m in MO:
        i=np.flatnonzero(mo==m);tr=np.ones(c.nD,bool);tr[max(0,i[0]-10):i[-1]+11]=False;t={n:tstat(np.where(tr,x,np.nan)) for n,x in I.items()};best={}
        for n in sorted(t,key=t.get,reverse=True):
            fr=H['fundamental'][n]['frame']
            if t[n]>1.3 and sum(H['fundamental'][b]['frame']==fr for b in best)<2:best[n]=t[n]
        used[m]=list(best);
        if best:out[i]=np.mean([rk_(S_[n]) for n in best],0)[i]
    return out,used
def moments(tw):
    W=np.unique(lv.wkid);wm=np.array([pd.Timestamp(w).month if pd.Timestamp(w).year==2026 else 1 for w in W]);ev=[];used={}
    for m in MO:
        w=np.unique(np.searchsorted(W,lv.wkid[lv.mon==m]));tr=np.ones(len(W),bool);tr[w]=False;L_=[]
        for k,(y,g,q,p,d) in tw.items():
            a=y[tr];t=a.sum()/np.sqrt((a**2).sum()+1e-12)
            if g.sum()/9<300 and g.sum()/9>15:L_.append((abs(t),np.sign(t),k))
        L_.sort(key=lambda x:-x[0]);fam={};pick=[]
        for t,s,k in L_:
            f=REG[k[0]][0]
            if fam.get(f,0)<2 and len(pick)<12:fam[f]=fam.get(f,0)+1;pick.append((s,k))
        used[m]=[('+' if s>0 else '-')+k[0]+k[1] for s,k in pick]
        for s,k in pick:q,p,d=tw[k][2:];g=lv.mon[q]==m;ev.append(np.c_[q[g],p[g],d[g]*s])
    return np.vstack(ev).astype(int),used
@njit(cache=True)
def life(o,h,l,at,nite,q,p,d,e,ex,stop,mx,sp,sl,fri):
    "ex 0: time only  1: four-hour low broken while in profit  2: also half a range fixed trail(control)  returns exit bar, exit price"
    n=len(q);J=np.zeros(n,np.int64);X=np.zeros(n);SW=np.zeros(n)
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];st=e[i]-D*stop*a;off=0. if D>0 else sp[k];mf=0.;out=0;sw=0.
        for j in range(b,min(len(o)-1,b+mx)+1):
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off
            if j>b and nite[j]>0:sw+=nite[j]*.04/365*e[i]
            if out or j==min(len(o)-1,b+mx) or (fri and j>b and nite[j]>1):J[i]=j;X[i]=O-D*sl[k];break
            if D*((lw if D>0 else hi)-st)<=0:J[i]=j;X[i]=(min(O,st) if D>0 else max(O,st))-D*sl[k];break
            mf=max(mf,D*((hi if D>0 else lw)-e[i])/a)
            if ex>=1 and mf>.3 and j-b>=48:
                w=1e18 if D>0 else -1e18
                for z in range(j-48,j):w=min(w,l[z,k]) if D>0 else max(w,h[z,k])
                c_=o[j+1,k]
                if D*(c_-w)<0:out=1
        SW[i]=sw
    return J,X,SW
@njit(cache=True)
def account(q,p,d,e,J,X,SW,a,o,h,l,sp,qv,day,mon,order,risk,cap,stop,maxpp):
    "month restarts at 1.0. Day line on equity from the day's opening balance/equity, new trades stop at -2.5% and everything is closed at -3.3%"
    n=len(q);N=len(o);eq=1.;ms=np.zeros(10);mind=0.;mine=1.;slot=np.full(40,-1);u=np.zeros(40);took=np.zeros(n);R=np.zeros(n);ptr=0;d0=1.;cur_d=-1;cm=0;mr=0.;halt=False
    for b in range(N-1):
        if mon[b]!=cm:
            if cm>0:
                fl=0.
                for s in range(40):
                    i=slot[s]
                    if i>=0:fl+=u[s]*d[i]*((o[b,p[i]]+(0. if d[i]>0 else sp[p[i]]))-e[i])/qv[b,p[i]]
                ms[cm]=eq+fl-1
            sh_=ms[cm] if cm>0 else 0.;eq=eq-sh_ if cm>0 else 1.;cm=mon[b]
        for s in range(40):
            i=slot[s]
            if i>=0 and J[i]==b:eq+=u[s]*(d[i]*(X[i]-e[i])-SW[i])/qv[b,p[i]];R[i]=d[i]*(X[i]-e[i])-SW[i];slot[s]=-1
        fl=0.;wl=0.;op=0.
        for s in range(40):
            i=slot[s]
            if i>=0:
                k=p[i];of=0. if d[i]>0 else sp[k];fl+=u[s]*d[i]*(o[b,k]+of-e[i])/qv[b,k];wl+=u[s]*d[i]*((l[b,k] if d[i]>0 else h[b,k])+of-e[i])/qv[b,k];op+=risk
        if day[b]!=cur_d:cur_d=day[b];d0=eq+fl;halt=False
        dd=(eq+wl)/d0-1;mind=min(mind,dd);mine=min(mine,eq+wl)
        if (eq+fl)/d0-1<-.033 or eq+fl<.932:
            for s in range(40):
                i=slot[s]
                if i>=0:k=p[i];x=o[b+1,k]+(0. if d[i]>0 else sp[k]);eq+=u[s]*d[i]*(x-e[i])/qv[b,k];R[i]=d[i]*(x-e[i])-SW[i];slot[s]=-1
            halt=True
        while ptr<n and q[order[ptr]]<=b:
            i=order[ptr];ptr+=1
            if q[i]<b or halt or eq+fl<.94 or (eq+fl)/d0-1<-.025 or op+risk>cap+1e-9:continue
            same=0
            for s in range(40):
                if slot[s]>=0 and p[slot[s]]==p[i]:same+=1
            cc=0
            if same>=maxpp:continue
            for s in range(40):
                if slot[s]<0:slot[s]=i;u[s]=risk/(stop*a[i])*qv[b,p[i]];op+=risk;took[i]=1;break
    ms[cm]=eq-1;return ms[1:],mind,mine,took,R
QV=None
def quotev():
    "value of 1 quote-currency unit is normalised out: risk is defined as a fraction of equity, so P/L in stop units suffices"
    return np.ones_like(M.o)
def run(F,Tn,Xc,Ex,score_,c,ev,risk=.0035,stop=1.,mx=816,seed=0,fri=0,topq=.75,det=False):
    rng=np.random.default_rng(seed);
    if Tn:q,p,d=ev.T
    else:q=rng.integers(700,N-3,len(ev));p=rng.integers(0,28,len(ev));d=rng.choice([-1,1],len(ev));k=~lv.bad[q];q,p,d=q[k],p[k],d[k]
    if F:
        j=np.searchsorted(c.q,q,side='right')-1;k=j>=0;q,p,d,j=q[k],p[k],d[k],j[k];g=score_[j,B1[p]]-score_[j,B2[p]];G=np.abs(score_[:,B1]-score_[:,B2]);th=np.quantile(G,topq,axis=1)[j];k=(np.abs(g)>=th)&(g!=0)
        if Tn:k&=np.sign(g)==d
        else:d=np.where(g!=0,np.sign(g),d).astype(int)
        q,p,d=q[k],p[k],d[k]
    z=Z1();m=q*5;e0=z['o'][m,p]
    if Xc:                                                        # wait up to 30 min for a one-minute close under the 20-minute mean (over, for sells)
        w=np.full(len(q),30)
        for t in range(29,-1,-1):
            i=np.minimum(m+t,len(z['o'])-32);w=np.where(d*(z['c'][i,p]-z['ma'][i,p])<-z['s'][i,p],t+1,w)
        m=np.minimum(m+w,len(z['o'])-1);e0=z['o'][m,p];q=np.minimum((m+4)//5,N-3)
    k=(~lv.bad[q])&(~np.isnan(AT5[q,p]));q,p,d,e0=q[k],p[k],d[k],e0[k];e=e0+np.where(d>0,M.sp[p],0)+d*M.sl[p];J,X,SW=life(M.o,M.h,M.l,AT5,M.nite.astype(np.int64),q,p,d,e,Ex,stop,mx,M.sp,M.sl,fri);o=np.lexsort((rng.random(len(q)),q));a=AT5[q,p]
    ms,md,me,tk_,R=account(q,p,d,e,J,X,SW,a,M.o,M.h,M.l,M.sp,quotev(),di,lv.mon,o,risk,.021,stop,1);k=tk_>0;pip=np.where(np.median(M.c,0)>20,.01,.0001)[p];pp=R[k]/pip[k];r=dict(m=ms.mean()*100,ms=ms*100,n=k.sum()/9,W=pp[pp>0].mean(),L=pp[pp<=0].mean(),win=(pp>0).mean()*100,day=md*100,eq=me*1000,R=(R[k]/a[k]).mean(),hrs=(J-q)[k].mean()/12);return (r,q[k],p[k],d[k],R[k]/a[k]) if det else r
_z={}
def Z1():
    if not _z:
        z=np.load(S+'/fx/m1_c.npz');_z.update(o=z['o'],c=z['c']);_z['ma']=pd.DataFrame(_z['c']).rolling(20,min_periods=1).mean().to_numpy();_z['s']=pd.DataFrame(np.diff(_z['c'],axis=0,prepend=_z['c'][:1])).rolling(60,min_periods=10).std().fillna(1).to_numpy()
    return _z
def load():
    c,S_,I=fund();sc,uf=score(c,S_,I);tw={}
    for i in range(4):tw.update(pd.read_pickle(f'{S}/tw_{i}.pkl'))
    ev,ut=moments(tw);return c,S_,I,sc,uf,ev,ut
fmt=lambda r:f"{r['m']:+6.2f}%/mo {np.round(r['ms'],1)} n {r['n']:.0f} win {r['win']:.1f} pips {r['W']:+.1f}/{r['L']:+.1f} R {r['R']:+.3f} hold {r['hrs']:.0f}h day {r['day']:.2f} eq {r['eq']:.0f}"
def avg(L_):return {k:np.mean([x[k] for x in L_],0) if k not in('day','eq') else np.min([x[k] for x in L_]) for k in L_[0]}
if __name__=='__main__':
    c,S_,I,sc,uf,ev,ut=load()
    if sys.argv[1]=='fac':
        print('views',{m:len(v) for m,v in uf.items()},uf[5]);print('moments',ut[5],len(ev));print('F T X E  (1 = layer on, 0 = neutral stand-in), average of 6 orders')
        for F in(0,1):
            for T in(0,1):
                for X_ in(0,1):
                    for E in(0,1):print(F,T,X_,E,fmt(avg([run(F,T,X_,E,sc,c,ev,seed=s) for s in range(6)])),flush=True)
    if sys.argv[1]=='null':
        r=[]
        for k in np.linspace(20,170,24).astype(int):
            s2,_=score(c,S_,I,int(k));r.append([np.mean([run(1,T,0,1,s2,c,ev,seed=s)['m'] for s in range(3)]) for T in(0,1)])
        r=np.array(r);print('placebo views (whole selection repeated): T0 mean %.2f max %.2f sd %.2f | T1 mean %.2f max %.2f sd %.2f'%(r[:,0].mean(),r[:,0].max(),r[:,0].std(),r[:,1].mean(),r[:,1].max(),r[:,1].std()))

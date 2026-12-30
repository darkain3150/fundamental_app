"""12 reasons to be in a trade x 24 ways of finding out that the reason is over. Every reason carries its own two levels: where it is proved WRONG and where it is FULFILLED.
MATCH (written before any result was seen) says which ways out speak about that reason. No monthly target anywhere. Numbers in [] = the user's idea list; 'own' = not on it.
Control: same pair, same clock, same way out, another day and a coin-flip side. Results in average day ranges, after spread, slippage and true swap."""
import sys;from bk import *;import lf27
b=Bars(60);A=b.A;dt=day(b);cl_=b.c;T0=np.nan
def lev(q,p,d,wrong,goal):return [np.asarray(x) for x in(q,p,d)]+[np.asarray(wrong,float),np.asarray(goal,float)]
def sig(s,wrong,goal,gap=272):
    "H1 signal matrix (+1/-1) and level matrices -> trades at next open, once a day per pair and side"
    i,p=np.nonzero(np.nan_to_num(s[:-1]));q=b.e[i]+1;k=(q<N-300)&~lv.bad[np.minimum(q,N-1)]&(costA[p]<.12);i,p,q=i[k],p[k],q[k];d=np.sign(s[i,p]).astype(int);o=np.argsort(q,kind='stable');last={};z=[]
    for x in o:
        y=(p[x],d[x])
        if q[x]-last.get(y,-10**9)>=gap:z.append(x);last[y]=q[x]
    return lev(q[z],p[z],d[z],wrong[i[z],p[z]],goal[i[z],p[z]])
w=np.where;H1,L1=dt['H1'],dt['L1'];E={}
up,dn=(cl_>H1)&(sh(cl_,1)<=H1),(cl_<L1)&(sh(cl_,1)>=L1);s=w(up,1,w(dn,-1,0));E['yesterday range breaks']=sig(s,w(s>0,H1,L1),w(s>0,H1+(H1-L1),L1-(H1-L1)))
hh,ll=hod(b);fu,fd=(hh>H1+.05*A)&(cl_<H1)&(sh(cl_,1)>=H1),(ll<L1-.05*A)&(cl_>L1)&(sh(cl_,1)<=L1);s=w(fd,1,w(fu,-1,0));E['break of yesterday fails']=sig(s,w(s>0,ll,hh),(H1+L1)/2)
a=AS(b);r=win(b,b.LM,480,780,w((cl_>a[0])&(sh(cl_,1)<=a[0]),1,w((cl_<a[1])&(sh(cl_,1)>=a[1]),-1,0)));E['asia range breaks in london']=sig(r,w(r>0,a[0],a[1]),w(r>0,2*a[0]-a[1],2*a[1]-a[0]))
g4=cl_-sh(cl_,4);s=w(np.abs(g4)>.7*A,np.sign(g4),0);E['shock goes on']=sig(s,cl_-g4/2,cl_+g4);E['shock overshoots']=sig(-s,w(s>0,b.h,b.l)+s*.1*A,cl_-g4/2)
c1=dt['C1'];first=(b.dow==0)&(np.r_[True,b.d[1:]!=b.d[:-1]]);gp=b.c-c1;s=w(first[:,None]&(np.abs(gp)>.12*A),-np.sign(gp),0);E['weekend gap closes']=sig(s,cl_+gp,c1)
tr=c1-sh(cl_,240);day1=cl_-sh(cl_,24);s=w((np.sign(tr)==-np.sign(day1))&(np.abs(tr)>2*A)&(np.abs(day1)>.5*A)&(np.sign(cl_-b.o)==np.sign(tr))&(np.sign(sh(cl_-b.o,1))==-np.sign(tr)),np.sign(tr),0)
l24,h24=D_(b.l).rolling(24).min().to_numpy(),D_(b.h).rolling(24).max().to_numpy();l48,h48=D_(b.l).rolling(48).min().to_numpy(),D_(b.h).rolling(48).max().to_numpy();E['trend resumes after pullback']=sig(s,w(s>0,l24,h24),w(s>0,h48,l48))
fx=cl_-sh(cl_,2);s=at_(b,b.LM,960,w(np.abs(fx)>.25*A,-np.sign(fx),0));E['fix flow is given back']=sig(s,cl_+.5*fx,cl_-fx)
v8=cur(np.log(cl_));m4=v8-sh(v8,4);z8=m4/(D_(m4).rolling(480,min_periods=100).std().to_numpy());gg=z8[:,B1]-z8[:,B2];top=np.abs(gg)>=np.sort(np.abs(np.nan_to_num(gg)),1)[:,-1:];s=w(top&(np.abs(gg)>3.5),np.sign(gg),0);E['one currency moves everywhere']=sig(s,cl_-g4/2,cl_+g4)
rg=h24-l24;nar=rg<D_(rg).rolling(480,min_periods=120).quantile(.15).to_numpy();ph,pl=sh(h24,1),sh(l24,1);s=w(sh(nar*1.,1)>0,w(cl_>ph,1,w(cl_<pl,-1,0)),0);E['quiet market wakes up']=sig(s,(ph+pl)/2,w(s>0,ph+2*(ph-pl),pl-2*(ph-pl)))
g=np.arange(8,ND-1);qd=np.array([D0[i]+np.searchsorted(SM[D0[i]:D1[i]],125) for i in g]);ks=np.searchsorted(lf27.L.index,pd.DatetimeIndex(lv.ud),side='left')-1;fr=lambda x:lf27.z0(x.where(lf27.L.notna())).fillna(0).to_numpy()[ks][g]
hb=np.searchsorted(b.e,qd)-1;l5,h5=D_(b.l).rolling(120,min_periods=48).min().to_numpy(),D_(b.h).rolling(120,min_periods=48).max().to_numpy();m20=D_(cl_).rolling(480,min_periods=120).mean().to_numpy()
for n,x,gl in(('month stretch unwinds',lf27.z(-lf27.m(20))+lf27.z(lf27.R3)+lf27.z(-lf27.resid(20)).fillna(0),1),('trend backed by yields',lf27.m(60).where(np.sign(lf27.z0(lf27.m(60)))==np.sign(lf27.z0(lf27.dy(lf27.yy,60))),0),0)):
    q,p,d=pick(fr(x),qd);i=hb[np.searchsorted(qd,q)];k=q<N-300;q,p,d,i=q[k],p[k],d[k],i[k];E[n]=lev(q,p,d,w(d>0,l5[i,p],h5[i,p]),m20[i,p] if gl else cl_[i,p]+d*3*A[i,p])
# hourly state seen at the M5 bar that closes the hour
EN=np.zeros(N,bool);EN[b.e]=True;X=lambda x:np.nan_to_num(np.asarray(x,float)[np.searchsorted(b.e,np.arange(N),side='right')-1])
ma=X(D_(cl_).rolling(20,min_periods=5).mean().to_numpy());sl3,sh3=X(sh(D_(b.l).rolling(3).min().to_numpy(),1)),X(sh(D_(b.h).rolling(3).max().to_numpy(),1))
def runs(s):
    r=np.zeros(s.shape)
    for t in range(1,len(s)):r[t]=np.where(s[t]==0,0,np.where(np.sign(r[t-1])==s[t],r[t-1]+s[t],s[t]))
    return r
rc=X(runs(np.sign(cl_-sh(cl_,1))));rh=X(runs(w(b.h>sh(b.h,1),1,0)));rl=X(runs(w(b.l<sh(b.l,1),1,0)));vr=X(b.v/np.where(b.vn>0,b.vn,np.nan));ho=X(b.o);hx=X(b.h);lx=X(b.l);br=X(gg);C_=M.c
EX=['hold 1 day [36,13]','hold 5 days','1:1 fixed [4,37]','wrong level touched [3,9]','wrong level, hour closes beyond [15,18]','goal or wrong level touched [14]','goal, or hour closes beyond wrong level [14,15]','wrong level + breakeven at 1R [10,21,30]','half at 1R, breakeven, swing trail [7,16,17,27]','swing structure broken [8,31]','range trail from best price [19,24,25,45]','accelerating trail [43,44]','trail widens with profit [41]','average crossed [40]','4 hours in a row against [31]','7 new extremes in a row: take it [31]','soft level: wait for push to fade, hard level behind [2]','profit steps, no stop [20]','breakeven whenever it comes back [22]','no progress in 12 hours (own)','currency itself turned in all pairs (own)','pushed back on heavy volume (own)','further against than chance explains (own)','no progress, or hour closes beyond wrong level (own)']
@njit(cache=True)
def go(kind,q,p,d,wr,gl,o,h,l,c,at,nite,sp,slp,di,RD,mk,EN,ma,sl3,sh3,rc,rh,rl,vr,ho,hx,lx,br):
    n=len(q);R=np.zeros(n);J=np.zeros(n,np.int64);N=len(o)
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];off=0. if D>0 else sp[k];e=o[b,k]+(sp[k] if D>0 else 0.)+D*slp[k]
        W=wr[i];r1=D*(e-W)
        if not r1>.05*a:W=e-D*.25*a if kind!=16 else e-D*.25*a;r1=.25*a
        if r1>3*a:W=e-D*3*a;r1=3*a
        G=gl[i];
        if not D*(G-e)>.05*a:G=e+D*.25*a
        st=e-D*3*a;tg=e+D*1e9;mx=2720;w=1.;acc=0.;best=e;out=False;af=.02;soft=0
        if kind==0:mx=272
        elif kind==1:mx=1360
        elif kind==2:st=e-D*.5*a;tg=e+D*.5*a
        elif kind in(3,7,8):st=W
        elif kind==5:st=W;tg=G
        elif kind==6:tg=G
        elif kind==10:st=e-D*a
        elif kind==11:st=e-D*a
        elif kind==12:st=e-D*.5*a
        half=False
        for j in range(b,N-1):
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off
            if j>b and nite[j]>0:acc-=w*nite[j]*(mk-D*RD[di[j],k])/365*e/a
            x=np.nan
            if out or j-b>=mx or j==N-2:x=O-D*slp[k]
            elif D*((lw if D>0 else hi)-st)<=0:x=(min(O,st) if D>0 else max(O,st))-D*slp[k]
            elif D*((hi if D>0 else lw)-tg)>=0:x=(max(O,tg) if D>0 else min(O,tg))
            if not np.isnan(x):acc+=w*D*(x-e)/a;J[i]=j;break
            best=max(best,hi) if D>0 else min(best,lw);mf=D*(best-e);cc=c[j,k]+off;pl=D*(cc-e)
            if kind==7 and mf>r1 and D*(e-st)>0:st=e
            elif kind==8 and not half and mf>r1:acc+=.5*r1/a;w=.5;half=True;st=e
            elif kind==10:
                z=best-D*a
                if D*(z-st)>0:st=z
            elif kind==12:
                z=best-D*(.5*a+.35*mf)
                if D*(z-st)>0:st=z
            elif kind==17:
                s=np.floor(mf/(.25*a))
                if s>=1:
                    z=e+D*(s-1)*.25*a+D*.02*a
                    if D*(z-st)>0:st=z
            elif kind==18:
                if pl<-.5*a:soft=1
                if soft==1:tg=e
            if EN[j]:
                t=j-b
                if kind in(4,6) and D*(cc-W)<0:out=True
                elif kind==8 and half or kind==9:
                    if t>=12 and D*(c[j,k]-(sl3[j,k] if D>0 else sh3[j,k]))<0:out=True
                elif kind==11:
                    af=min(.2,af+.02) if D*((hx[j,k] if D>0 else lx[j,k])+off-best)>=-1e-12 else af;z=st+af*(best-st)
                    if D*(z-st)>0:st=z
                elif kind==13 and t>=12 and D*(c[j,k]-ma[j,k])<0:out=True
                elif kind==14 and D*rc[j,k]<=-4:out=True
                elif kind==15 and (rh[j,k] if D>0 else rl[j,k])>=7 and pl>0:out=True
                elif kind==16:
                    if D*(cc-W)<0:
                        if soft>0 and D*(c[j,k]-ho[j,k])<0:out=True
                        soft+=1;z=W-D*.5*a
                        if D*(z-st)>0:st=z
                    else:soft=0
                elif kind==18 and pl>.5*a:out=True
                elif kind in(19,23) and (t>=144 and mf<.25*a or kind==23 and D*(cc-W)<0):out=True
                elif kind==20 and t>=48 and D*br[j,k]<-1.5:out=True
                elif kind==21 and D*(c[j,k]-ho[j,k])<-.15*a and vr[j,k]>1.5:out=True
                elif kind==22 and t>=12 and pl<-.35*a*np.sqrt(t/272)*1.3-.1*a:out=True
        R[i]=acc
    return R,J
def run(k,t,full=False):
    q,p,d,wr,gl=t;r=go(k,q,p,d.astype(np.int64),wr,gl,M.o,M.h,M.l,C_,AT5,NT,M.sp,M.sl,di,RD,MK,EN,ma,sl3,sh3,rc,rh,rl,vr,ho,hx,lx,br);return r if full else r[0]
def fake(t,rng):
    "same pair and clock, other day, coin-flip side, levels at the same distance in day ranges"
    q,p,d,wr,gl=t;j=D0[rng.integers(8,ND-3,len(q))]+SM[q]//5;off=q-D0[di[q]];j=np.minimum(D0[rng.integers(8,ND-3,len(q))]+off,N-301);s=rng.choice([-1,1],len(q));k=~np.isnan(AT5[j,p]);a0,a1=AT5[q,p],AT5[j,p];f=lambda x:M.o[j,p]+s*d*(x-M.o[q,p])/a0*a1;return j[k],p[k],s[k],f(wr)[k],f(gl)[k]
if __name__=='__main__':
    res={};rng=np.random.default_rng(5)
    for n,t in E.items():
        k=~np.isnan(AT5[t[0],t[1]])&~np.isnan(t[3]);t=[x[k] for x in t];F_=[fake(t,rng) for _ in range(4)];wk=lv.wkid[t[0]]
        for j,x in enumerate(EX):r=run(j,t);res[n,x]=(r,wk,r*AT5[t[0],t[1]]/PIP[t[1]],np.concatenate([run(j,f) for f in F_]))
        print(YEAR,n,len(t[0])//NMO,'per month',flush=True)
    pd.to_pickle(res,S+'/thesis.pkl')

from lib2 import *
import lv
from base import NMO
from lv import M,N,ny,lo_,tk,LM,NM,TM,SM,di,ddow,dow,D0,D1,ND,AT5,B1,B2,CC,PAIRS,cur,index,S
VOL=np.load(S+('/fx/vol26_c.npy' if lv.CLEAN else '/fx/vol26.npy'))
class Bars:
    def __init__(s,mins):
        s.mins=mins;k=np.asarray(M.t.floor(f'{mins}min').asi8);st=np.flatnonzero(np.r_[True,np.diff(k)!=0]);en=np.append(st[1:],N);s.st,s.e=st,en-1;s.n=len(st)
        s.o,s.c=M.o[st],M.c[s.e];s.h=np.maximum.reduceat(M.h,st);s.l=np.minimum.reduceat(M.l,st);s.v=np.add.reduceat(VOL,st);s._c={}
        s.d=di[st];s.dow=dow[st];s.LM,s.NM,s.TM,s.SM=[(x[s.e]+5)%1440 for x in(LM,NM,TM,SM)]      # clock at the bar close
        slot=SM[st];s.vn=np.full(s.v.shape,np.nan)
        for q in np.unique(slot):i=np.flatnonzero(slot==q);s.vn[i]=D_(s.v[i]).shift().rolling(20,min_periods=8).median().to_numpy()
        s.v=np.where(np.isnan(s.vn),0,s.v);s.atr=atr(s,14);s.A=AT5[s.e]                                      # A: average daily range of the prior 10 days
    def memo(s,k,f):
        if k not in s._c:s._c[k]=f()
        return s._c[k]
# day tables (server day), shifted by one trading day = known in advance
def _day(b):
    H=np.maximum.reduceat(M.h,D0);W=np.minimum.reduceat(M.l,D0);O=M.o[D0];C_=M.c[D1-1];g=np.flatnonzero(ddow<5);T={}
    for k,x in dict(O=O,H=H,L=W,C=C_,V=np.add.reduceat(VOL,D0)).items():
        for j in(1,2,3,5):
            y=np.full((ND,28),np.nan);y[g[j:]]=x[g[:-j]];T[f'{k}{j}']=y[b.d]
    T['O0']=O[b.d];wk=lv.wkid[D0];u,wi=np.unique(wk,return_inverse=True)
    for k,f in dict(H=lambda q:H[q].max(0),L=lambda q:W[q].min(0),C=lambda q:C_[q[-1]],O=lambda q:O[q[0]]).items():
        w=np.array([f(np.flatnonzero(wi==i)) for i in range(len(u))]);T['W'+k]=np.vstack([np.full((1,28),np.nan),w[:-1]])[wi][b.d]
        if k=='O':T['WO0']=w[wi][b.d]
    mo=lv.mon[D0];f0=np.array([np.flatnonzero(mo==q)[0] for q in range(1,NMO+1)]);T['MO0']=O[f0[mo-1]][b.d];return T
day=lambda b:b.memo('day',lambda:_day(b))
def sofar(b,x,f):return D_(x).groupby(b.d).transform('cummax' if f=='max' else 'cummin').to_numpy()
hod=lambda b:b.memo('hod',lambda:(sofar(b,b.h,'max'),sofar(b,b.l,'min')))
def at_(b,clock,t0,sig,span=None):
    "take the signal only at the first bar closing at/after t0 (local clock) each day"
    k=(clock>=t0)&(clock<t0+max(b.mins,span or 0));r=np.zeros((b.n,28));seen=set()
    for i in np.flatnonzero(k):
        if b.d[i] not in seen:seen.add(b.d[i]);r[i]=np.nan_to_num(sig[i])
    return r
def win(b,clock,a,z,sig):k=(clock>=a)&(clock<z);return np.where(k[:,None],sig,0)
def oncep(b,sig):
    "first signal per pair and day"
    s=np.nan_to_num(sig);c=D_((s!=0)*1).groupby(b.d).cumsum().to_numpy();return np.where((s!=0)&(c==1),s,0)
def sess(b,clock,a,z):
    "high, low, open, close of a window of the same day, valid only after it closed"
    def f():
        k=(clock>a)&(clock<=z);out=[np.full((ND,28),np.nan) for _ in range(4)];last=np.full(ND,10**9)
        for d in np.unique(b.d):
            i=np.flatnonzero(k&(b.d==d))
            if len(i):out[0][d],out[1][d],out[2][d],out[3][d]=b.h[i].max(0),b.l[i].min(0),b.o[i[0]],b.c[i[-1]];last[d]=i[-1]
        ok=(np.arange(b.n)>last[b.d])[:,None];return [np.where(ok,x[b.d],np.nan) for x in out]
    return b.memo(('sess',a,z,id(clock)),f)
I_='ab'
# ---------- 9 session & calendar
F='SESSION'
AS=lambda b:sess(b,b.TM,540,960);LO=lambda b:sess(b,b.LM,480,780);
add(F,'asia range break in london',lambda b:oncep(b,win(b,b.LM,480,780,L(b.c>AS(b)[0],b.c<AS(b)[1]))),I_);add(F,'asia sweep and reclaim in london',lambda b:oncep(b,win(b,b.LM,480,720,L((b.l<AS(b)[1])&(b.c>AS(b)[1]),(b.h>AS(b)[0])&(b.c<AS(b)[0])))),I_);add(F,'london sweep and reclaim in ny',lambda b:oncep(b,win(b,b.NM,510,720,L((b.l<LO(b)[1])&(b.c>LO(b)[1]),(b.h>LO(b)[0])&(b.c<LO(b)[0])))),I_)
add(F,'asia trend into london',lambda b:at_(b,b.LM,495,np.where(np.abs(AS(b)[3]-AS(b)[2])>.25*b.A,np.sign(AS(b)[3]-AS(b)[2]),0)),I_);add(F,'london trend into ny',lambda b:at_(b,b.NM,570,np.where(np.abs(LO(b)[3]-LO(b)[2])>.3*b.A,np.sign(LO(b)[3]-LO(b)[2]),0)),I_)
add(F,'asia tight range break',lambda b:(lambda a:oncep(b,win(b,b.LM,480,780,np.where((a[0]-a[1])<.3*b.A,L(b.c>a[0],b.c<a[1]),0))))(AS(b)),I_)
for nm,ck,t0 in(('tokyo','TM',540),('london','LM',480),('ny','NM',480)):
    add(F,f'{nm} first hour direction',lambda b,ck=ck,t0=t0:(lambda s:at_(b,getattr(b,ck),t0+61,np.sign(s[3]-s[2])*(np.abs(s[3]-s[2])>.1*b.A),30))(sess(b,getattr(b,ck),t0,t0+60)),I_)
add(F,'day trend at ny afternoon',lambda b:at_(b,b.NM,840,np.where(np.abs(b.c-day(b)['O0'])>.5*b.A,np.sign(b.c-day(b)['O0']),0)),I_);add(F,'us close to tokyo carry over',lambda b:at_(b,b.TM,540,np.sign(day(b)['C1']-sh(b.c,int(1440/b.mins)))*1.),I_)
add(F,'same hour yesterday',lambda b:(lambda k:np.where(np.abs(sh(b.c-b.o,k-1))>1.2*b.atr,np.sign(sh(b.c-b.o,k-1)),0))(int(1440/b.mins)),I_)
def seas(b,keys,mn,t):
    r=np.nan_to_num((b.c-b.o)/b.A);o=np.zeros(r.shape);k=keys
    for q in np.unique(k):
        i=np.flatnonzero(k==q)
        if len(i)<mn+1:continue
        x=D_(r[i]);mu=x.shift(1).expanding(mn).mean();s=x.shift(1).expanding(mn).std()/np.sqrt(np.arange(len(i))[:,None]);z_=(mu/s).to_numpy();j=i-1;g=j>=0;o[j[g]]=np.where(np.abs(z_[g])>t,np.sign(z_[g]),0)
    return o
add(F,'hour of day drift (causal)',lambda b:seas(b,b.SM,30,2.5),I_);add(F,'hour x weekday drift (causal)',lambda b:seas(b,b.SM*10+b.dow,10,2.5),I_)
add(F,'monday range break',lambda b:(lambda T:win_dow(b,(1,2),L(b.c>T['H1'],b.c<T['L1']),1))(day(b)),I_)
def win_dow(b,ds,sig,only=None):k=np.isin(b.dow,(ds[0],) if only else ds);return oncep(b,np.where(k[:,None],sig,0))
first_=lambda b,sig,h=125:at_(b,b.SM,h,sig,30)
add(F,'monday reversal of last week',lambda b:first_(b,np.where((b.dow==0)[:,None],-np.sign(day(b)['WC']-day(b)['WO'])*(np.abs(day(b)['WC']-day(b)['WO'])>b.A),0)),I_);add(F,'friday against the week',lambda b:first_(b,np.where((b.dow==4)[:,None]&(np.abs(day(b)['C1']-day(b)['WO0'])>b.A),-np.sign(day(b)['C1']-day(b)['WO0']),0)),I_)
add(F,'wednesday turn',lambda b:first_(b,np.where((b.dow==2)[:,None]&(np.abs(day(b)['C1']-day(b)['WO0'])>.7*b.A),-np.sign(day(b)['C1']-day(b)['WO0']),0)),I_);add(F,'last week trend continues',lambda b:first_(b,np.where((b.dow==1)[:,None],np.sign(day(b)['WC']-day(b)['WO'])*(np.abs(day(b)['WC']-day(b)['WO'])>1.5*b.A),0)),I_)
dom=lambda b:np.asarray(M.t.day)[b.st];add(F,'turn of month against month trend',lambda b:first_(b,np.where(((dom(b)>=28)&(b.dow<5))[:,None]&(np.abs(day(b)['C1']-day(b)['MO0'])>2*b.A),-np.sign(day(b)['C1']-day(b)['MO0']),0)),I_);add(F,'month trend after mid month',lambda b:first_(b,np.where(((dom(b)>=11)&(dom(b)<=20))[:,None]&(np.abs(day(b)['C1']-day(b)['MO0'])>2*b.A),np.sign(day(b)['C1']-day(b)['MO0']),0)),I_)
add(F,'three sessions agree',lambda b:(lambda a,l:at_(b,b.NM,660,L((a[3]>a[2])&(l[3]>l[2])&(b.c>l[3]),(a[3]<a[2])&(l[3]<l[2])&(b.c<l[3]))))(AS(b),LO(b)),I_);add(F,'asia and london disagree',lambda b:(lambda a,l:at_(b,b.NM,570,np.where(np.sign(a[3]-a[2])*np.sign(l[3]-l[2])<0,np.sign(l[3]-l[2]),0)))(AS(b),LO(b)),I_)
# ---------- 10 levels, pivots, profile
F='LEVEL'
T=day
add(F,'daily open cross',lambda b:oncep(b,win(b,b.LM,480,960,X(b.c,T(b)['O0']))),I_);add(F,'weekly open cross',lambda b:X(b.c,T(b)['WO0'])*(b.dow>0)[:,None],I_);add(F,'monthly open cross',lambda b:X(b.c,T(b)['MO0']),I_)
add(F,'prev close magnet',lambda b:first_(b,np.where(np.abs(b.c-T(b)['C1'])>.2*b.A,-np.sign(b.c-T(b)['C1']),0),200),I_);add(F,'prev day mid cross',lambda b:oncep(b,X(b.c,(T(b)['H1']+T(b)['L1'])/2)),I_)
adr=lambda b:(hod(b)[0]-hod(b)[1])/b.A;add(F,'adr full fade',lambda b:oncep(b,L((adr(b)>1)&(b.c<hod(b)[1]+.1*b.A),(adr(b)>1)&(b.c>hod(b)[0]-.1*b.A))),I_);add(F,'adr half unused follow',lambda b:at_(b,b.LM,600,np.where(adr(b)<.45,np.sign(b.c-(hod(b)[0]+hod(b)[1])/2),0)),I_)
def piv(b,kind='p',w=False):
    t=T(b);H,W,C_,O=(t['WH'],t['WL'],t['WC'],t['WO0']) if w else (t['H1'],t['L1'],t['C1'],t['O0']);r=H-W;P=(H+W+C_)/3
    if kind=='p':return P,2*P-W,2*P-H,P+r,P-r
    if kind=='cam':return P,C_+r*1.1/4,C_-r*1.1/4,C_+r*1.1/2,C_-r*1.1/2
    if kind=='fib':return P,P+.618*r,P-.618*r,P+r,P-r
    if kind=='wood':P=(H+W+2*O)/4;return P,2*P-W,2*P-H,P+r,P-r
    if kind=='dm':x=np.where(C_<t['O1'],H+2*W+C_,np.where(C_>t['O1'],2*H+W+C_,H+W+2*C_));return x/4,x/2-W,x/2-H,H,W
add(F,'pivot p cross',lambda b:oncep(b,X(b.c,piv(b)[0])),I_)
for nm,kd,i,j in(('classic r1/s1','p',1,2),('classic r2/s2','p',3,4),('camarilla h3','cam',1,2),('fib pivot 618','fib',1,2),('woodie r1','wood',1,2),('demark','dm',1,2)):
    add(F,f'{nm} touch reject',lambda b,kd=kd,i=i,j=j:(lambda q:oncep(b,L((b.l<=q[j])&(b.c>q[j])&(sh(b.l)>q[j]),(b.h>=q[i])&(b.c<q[i])&(sh(b.h)<q[i]))))(piv(b,kd)),I_)
add(F,'camarilla h4 break',lambda b:(lambda q:oncep(b,L(b.c>q[3],b.c<q[4])))(piv(b,'cam')),I_);add(F,'weekly pivot bounce',lambda b:(lambda q:oncep(b,L((sh(b.c)>q[0])&(b.l<=q[0])&(b.c>q[0]),(sh(b.c)<q[0])&(b.h>=q[0])&(b.c<q[0]))))(piv(b,'p',True)),I_)
add(F,'narrow central pivot range day',lambda b:(lambda t:(lambda P,B:oncep(b,np.where(np.abs(P-B)*2<.06*b.A,L(b.c>t['H1'],b.c<t['L1']),0)))((t['H1']+t['L1']+t['C1'])/3,(t['H1']+t['L1'])/2))(T(b)),I_)
add(F,'williams volatility breakout',lambda b:(lambda t:oncep(b,L(b.c>t['O0']+.6*(t['H1']-t['L1']),b.c<t['O0']-.6*(t['H1']-t['L1']))))(T(b)),I_);add(F,'crabel stretch',lambda b:(lambda t:(lambda s:oncep(b,L(b.c>t['O0']+s,b.c<t['O0']-s)))(sum(np.fmin(t[f'H{j}']-t[f'O{j}'],t[f'O{j}']-t[f'L{j}']) for j in(1,2,3,5))/4*1.5))(T(b)),I_)
add(F,'dual thrust',lambda b:(lambda t:(lambda r:oncep(b,L(b.c>t['O0']+.5*r,b.c<t['O0']-.5*r)))(np.fmax(np.fmax(np.fmax(t['H1'],t['H2']),t['H3'])-np.fmin(np.fmin(t['C1'],t['C2']),t['C3']),np.fmax(np.fmax(t['C1'],t['C2']),t['C3'])-np.fmin(np.fmin(t['L1'],t['L2']),t['L3']))))(T(b)),I_)
add(F,'r-breaker reversal',lambda b:(lambda t:(lambda H,W,c:(lambda su,sd_,eu,ed:oncep(b,L((hod(b)[1]<sd_)&(X(b.c,ed)>0),(hod(b)[0]>su)&(X(b.c,eu)<0))))(H+.35*(c-W),W-.35*(H-c),1.07/2*(H+c)-.07*W,1.07/2*(W+c)-.07*H))(t['H1'],t['L1'],t['C1']))(T(b)),I_)
add(F,'taylor three day cycle buy',lambda b:(lambda t:oncep(b,L((t['C1']<t['C2'])&(t['C2']<t['C3'])&(b.l<t['L1'])&(b.c>t['L1']),(t['C1']>t['C2'])&(t['C2']>t['C3'])&(b.h>t['H1'])&(b.c<t['H1']))))(T(b)),I_)
add(F,'inside day break',lambda b:(lambda t:oncep(b,np.where((t['H1']<t['H2'])&(t['L1']>t['L2']),L(b.c>t['H1'],b.c<t['L1']),0)))(T(b)),I_);add(F,'narrowest day break',lambda b:(lambda t:oncep(b,np.where((t['H1']-t['L1'])<np.fmin(np.fmin(t['H2']-t['L2'],t['H3']-t['L3']),.7*b.A),L(b.c>t['H1'],b.c<t['L1']),0)))(T(b)),I_)
add(F,'wide day next day',lambda b:(lambda t:first_(b,np.where((t['H1']-t['L1'])>1.5*b.A,np.sign(t['C1']-t['O1']),0)))(T(b)),I_);add(F,'three down days then up',lambda b:(lambda t:first_(b,L((t['C1']<t['O1'])&(t['C2']<t['O2'])&(t['C3']<t['O3']),(t['C1']>t['O1'])&(t['C2']>t['O2'])&(t['C3']>t['O3']))))(T(b)),I_);add(F,'failed wick thrust (daily)',lambda b:(lambda t:(lambda r,u,w:oncep(b,win(b,b.SM,60,600,L((w/r>.35)&(t['C1']<t['O1'])&(b.c>t['O0']+.3*b.A),(u/r>.35)&(t['C1']>t['O1'])&(b.c<t['O0']-.3*b.A)))))(t['H1']-t['L1']+1e-9,np.fmin(t['O1'],t['C1'])-t['L1'],t['H1']-np.fmax(t['O1'],t['C1'])))(T(b)),I_)
def vw(b,key):
    v=b.v+1e-9;t=(b.h+b.l+b.c)/3;g=lambda x:D_(x).groupby(key).cumsum().to_numpy();a=g(t*v)/g(v);s=np.sqrt(np.maximum(g(t*t*v)/g(v)-a*a,0));return a,s
wkk=lambda b:lv.wkid[b.st]
add(F,'vwap day cross',lambda b:win(b,b.LM,480,1080,X(b.c,vw(b,b.d)[0])),I_);add(F,'vwap 2sd fade',lambda b:(lambda a,s:oncep(b,win(b,b.LM,540,1200,L(b.c<a-2*s,b.c>a+2*s))))(*vw(b,b.d)),I_);add(F,'vwap pullback in trend',lambda b:(lambda a,s:oncep(b,win(b,b.LM,540,1080,L((sh(b.c,4)>sh(a+s,4))&(b.l<=a)&(b.c>a),(sh(b.c,4)<sh(a-s,4))&(b.h>=a)&(b.c<a)))))(*vw(b,b.d)),I_)
add(F,'weekly vwap cross',lambda b:X(b.c,vw(b,wkk(b))[0])*(b.dow>0)[:,None],I_);add(F,'weekly vwap 2sd fade',lambda b:(lambda a,s:np.where((b.dow>0)[:,None],on(L(b.c<a-2*s,b.c>a+2*s)),0))(*vw(b,wkk(b))),I_)
def prof(b):
    P=np.full((ND,28),np.nan);U=P.copy();W=P.copy();g=np.flatnonzero(ddow<5);tp=(M.h+M.l+M.c)/3
    for j in range(1,len(g)):
        s=slice(D0[g[j-1]],D1[g[j-1]])
        for p in range(28):
            q,e=np.histogram(tp[s,p],bins=24,weights=VOL[s,p]+1);k=np.argmax(q);a=z_=k;tot=q[k]
            while tot<.7*q.sum():
                l_=q[a-1] if a>0 else -1;r_=q[z_+1] if z_<23 else -1
                if l_>=r_:a-=1;tot+=l_
                else:z_+=1;tot+=r_
            P[g[j],p]=(e[k]+e[k+1])/2;U[g[j],p]=e[z_+1];W[g[j],p]=e[a]
    return P[b.d],U[b.d],W[b.d]
pf=lambda b:b.memo('pf',lambda:prof(b))
add(F,'yesterday poc reversion',lambda b:first_(b,np.where(np.abs(b.c-pf(b)[0])>.4*b.A,np.sign(pf(b)[0]-b.c),0),485),I_);add(F,'value area 80 rule',lambda b:(lambda q,o:oncep(b,L((o<q[2])&(b.c>q[2])&(sh(b.c)>q[2]),(o>q[1])&(b.c<q[1])&(sh(b.c)<q[1]))))(pf(b),T(b)['O0']),I_);add(F,'value area break',lambda b:(lambda q,o:oncep(b,win(b,b.LM,480,1080,L((o<q[1])&(o>q[2])&(b.c>q[1]+.1*b.A),(o<q[1])&(o>q[2])&(b.c<q[2]-.1*b.A)))))(pf(b),T(b)['O0']),I_)
# ---------- 11 currencies against each other
F='CURRENCY'
cv=lambda b:b.memo('cv',lambda:cur(np.log(b.c)));cs=lambda b,n:b.memo(('cs',n),lambda:(lambda v:df(v,n)/(sd(df(v),200)*n**.5+1e-15))(cv(b)))
pd_=lambda x:x[:,B1]-x[:,B2]
def topbot(b,s,k=1,mn=0.):
    r=np.argsort(np.argsort(np.nan_to_num(s),1),1);g=~np.isnan(s).any(1);return np.where(g[:,None],on(L((r[:,B1]>=8-k)&(r[:,B2]<k)&(pd_(s)>mn),(r[:,B2]>=8-k)&(r[:,B1]<k)&(pd_(s)<-mn))),0)
dl=lambda b,d:max(2,int(d*1440/b.mins))
add(F,'strongest vs weakest 1 day',lambda b:topbot(b,cs(b,dl(b,1))));add(F,'strongest vs weakest 3 days',lambda b:topbot(b,cs(b,dl(b,3))));add(F,'top2 vs bottom2 2 weeks',lambda b:topbot(b,cs(b,dl(b,10)),2))
add(F,'fastest rank climber',lambda b:(lambda r:topbot(b,r-sh(r,dl(b,1)),1,8))(np.argsort(np.argsort(np.nan_to_num(cs(b,dl(b,3))),1),1)*1.));add(F,'strength zero cross both',lambda b:(lambda s:on(L((s[:,B1]>.3)&(s[:,B2]<-.3),(s[:,B1]<-.3)&(s[:,B2]>.3))))(cs(b,dl(b,2))))
def cz(b,f,lo,hi):s=f(cv(b));return on(L((s[:,B1]<lo)&(s[:,B2]>hi),(s[:,B1]>hi)&(s[:,B2]<lo)))
add(F,'currency rsi extremes both',lambda b:cz(b,rsi,35,65));add(F,'currency zscore extremes both',lambda b:cz(b,lambda v:z(v,50),-1.5,1.5));add(F,'currency donchian both',lambda b:(lambda v:(lambda H,W:on(L((v[:,B1]>=H[:,B1])&(v[:,B2]<=W[:,B2]),(v[:,B1]<=W[:,B1])&(v[:,B2]>=H[:,B2]))))(hh(v,40),ll(v,40)))(cv(b)));add(F,'currency donchian one side only',lambda b:(lambda v:(lambda H,W,m_:on(L((v[:,B1]>=H[:,B1])&(np.abs(m_[:,B2])<.3),(v[:,B1]<=W[:,B1])&(np.abs(m_[:,B2])<.3))))(hh(v,40),ll(v,40),cs(b,40)))(cv(b)))
add(F,'currency macd both',lambda b:(lambda h:on(L((h[:,B1]>0)&(h[:,B2]<0),(h[:,B1]<0)&(h[:,B2]>0))))(macd(cv(b))[2]));add(F,'currency trend + pair pullback',lambda b:(lambda g:on(L((g>2)&(rsi(b.c,5)<30),(g<-2)&(rsi(b.c,5)>70))))(pd_(cs(b,dl(b,3)))));add(F,'pair high without currencies',lambda b:(lambda v:(lambda H,W:on(L((b.l<=ll(b.l,60))&(v[:,B1]>W[:,B1]+0)&(v[:,B2]<H[:,B2]),(b.h>=hh(b.h,60))&(v[:,B1]<H[:,B1])&(v[:,B2]>W[:,B2]))))(hh(v,60),ll(v,60)))(cv(b)))
add(F,'dispersion high fade leader',lambda b:(lambda s:np.where((np.nanstd(s,1)>1.4*D_(np.nanstd(s,1)).rolling(300,min_periods=60).median().to_numpy().ravel())[:,None],-topbot(b,s,2),0))(cs(b,dl(b,1))));add(F,'dispersion low breakout',lambda b:(lambda s,q:np.where((sh(np.nanstd(s,1))<.7*D_(np.nanstd(s,1)).rolling(300,min_periods=60).median().to_numpy().ravel())[:,None],topbot(b,q,1,1.5),0))(cs(b,dl(b,3)),cs(b,max(2,dl(b,1)//4))))
add(F,'steady strength (low noise)',lambda b:(lambda v:(lambda e:topbot(b,e))(df(v,40)/(rs(np.abs(df(v)),40)+1e-15)))(cv(b)));add(F,'strength acceleration',lambda b:topbot(b,cs(b,20)-sh(cs(b,20),20),1,2.))
brd=lambda b:(lambda s:np.array([sum(np.where(B1==c,1,-1)[p]*s[:,p] for p in range(28) if c in(B1[p],B2[p])) for c in range(8)]).T/7)(np.sign(b.c-sma(b.c,50)))
add(F,'breadth above ma50',lambda b:(lambda q:on(L((q[:,B1]>.8)&(q[:,B2]<-.8),(q[:,B1]<-.8)&(q[:,B2]>.8))))(brd(b)));add(F,'breadth thrust',lambda b:(lambda q:topbot(b,q-sh(q,10),1,2.))(brd(b)))
def mvn(b,k):return df(b.c,k)/(b.atr*k**.5)
def own(b,k,lag):
    "currency moved broadly; take the pair that moved least (lag) or most"
    x=mvn(b,k);s=cs(b,k);o=np.zeros(x.shape)
    for c in range(8):
        P_=np.flatnonzero((B1==c)|(B2==c));sg=np.where(B1[P_]==c,1,-1);y=x[:,P_]*sg;g=np.abs(s[:,c])>1.8;d=np.sign(s[:,c]);r=np.nan_to_num(y*d[:,None],nan=-9);j=r.argmin(1) if lag else r.argmax(1);i=np.flatnonzero(g&(np.nan_to_num(sh(np.abs(s[:,c])))<=1.8));o[i,P_[j[i]]]+=d[i]*sg[j[i]]
    return np.sign(o)
add(F,'laggard pair catches up',lambda b:own(b,8,True));add(F,'leader pair continues',lambda b:own(b,8,False))
def cvol(b):y=rv(b);return np.array([y[:,(B1==c)|(B2==c)].mean(1) for c in range(8)]).T
add(F,'currency volume surge follow',lambda b:(lambda q,s:on(np.sign(np.where(q[:,B1]>1.6,np.trunc(s[:,B1]),0)-np.where(q[:,B2]>1.6,np.trunc(s[:,B2]),0))))(cvol(b),cs(b,4)));add(F,'quiet currency strength',lambda b:(lambda q,s:topbot(b,np.where(sma(q,8)<1,s,0),1,1.5))(cvol(b),cs(b,8)))
add(F,'low vol currency vs high vol',lambda b:topbot(b,-sd(df(cv(b)),200)*1.))
def cwick(b):
    v=cv(b);o,c,H,W=sh(v,8),v,hh(v,8),ll(v,8);r=H-W+1e-12;o,c,H,W,r=[sh(x) for x in(o,c,H,W,r)];u=(H-np.fmax(o,c))/r;w=(np.fmin(o,c)-W)/r;g=np.where((w>.4)&(c>o)&(v<c),-1,np.where((u>.4)&(c<o)&(v>c),1,0));return on(np.sign(g[:,B1]-g[:,B2]))
add(F,'currency candle wick failure',cwick)
# ---------- 12 relations between pairs
F='RELATION'
SIS=[('EURUSD','GBPUSD'),('AUDUSD','NZDUSD'),('EURJPY','GBPJPY'),('AUDJPY','NZDJPY'),('EURCHF','GBPCHF'),('EURCAD','GBPCAD'),('AUDCAD','NZDCAD'),('AUDCHF','NZDCHF'),('EURAUD','EURNZD'),('GBPAUD','GBPNZD'),('CADJPY','AUDJPY'),('USDCAD','USDCHF')]
SIS=[(PAIRS.index(a),PAIRS.index(b)) for a,b in SIS]
def smt(b,n,first):
    H,W=b.h>=hh(b.h,n),b.l<=ll(b.l,n);o=np.zeros(b.c.shape)
    for a,c in SIS:
        for x,y in((a,c),(c,a)):o[:,y if first else x]+=np.where(H[:,x]&~D_(H[:,y]).rolling(5).max().to_numpy().ravel().astype(bool),-1,0)+np.where(W[:,x]&~D_(W[:,y]).rolling(5).max().to_numpy().ravel().astype(bool),1,0)
    return on(np.sign(o))
add(F,'smt divergence (fade the one that broke)',lambda b:smt(b,40,False));add(F,'smt divergence (trade the one that did not)',lambda b:smt(b,40,True))
def spread(b,n=200,th=2.):
    lc=np.log(b.c);o=np.zeros(b.c.shape)
    for a,c in SIS:
        x,y=lc[:,[a]],lc[:,[c]];be=D_(x).rolling(n).cov(D_(y)).to_numpy()/(D_(y).rolling(n).var().to_numpy()+1e-18);e=x-be*y;q=z(e,n)[:,0];o[:,a]+=np.where(q<-th,1,np.where(q>th,-1,0));o[:,c]-=np.where(q<-th,1,np.where(q>th,-1,0))
    return on(np.sign(o))
add(F,'sister spread reversion',spread)
def peers(b,n=300,k=3):
    r=np.nan_to_num(df(np.log(b.c)));o=np.full(b.c.shape,np.nan);n=min(n,b.n//3)
    for i0 in range(n,b.n,50):
        a=r[i0-n:i0];R_c=np.corrcoef(a.T);seg=slice(max(0,i0-60),min(b.n,i0+50))
        for p in range(28):
            j=[q for q in np.argsort(-np.abs(R_c[p])) if q!=p and not({PAIRS[q][:3],PAIRS[q][3:]}&{PAIRS[p][:3]} and {PAIRS[q][:3],PAIRS[q][3:]}&{PAIRS[p][3:]})][:k];w=np.linalg.lstsq(a[:,j],a[:,p],rcond=None)[0];e=r[seg,p]-r[seg][:,j]@w;c=pd.Series(e).rolling(20).sum().to_numpy();s=(a[:,p]-a[:,j]@w).std()*20**.5;o[i0:min(b.n,i0+50),p]=(c/s)[-(min(b.n,i0+50)-i0):]
    return o
pe=lambda b:b.memo('pe',lambda:peers(b));add(F,'residual vs 3 peers fade',lambda b:on(L(pe(b)<-2,pe(b)>2)))
def pca(b,n=300,k=3):
    v=np.nan_to_num(df(np.log(b.c)))/(np.nan_to_num(sd(df(np.log(b.c)),200),nan=1)+1e-12);v[:201]=0;n=min(n,b.n//3);E=np.zeros(v.shape);f=np.zeros((b.n,28))
    for i0 in range(n,b.n,50):
        u,s,w=np.linalg.svd(v[i0-n:i0]-v[i0-n:i0].mean(0),full_matrices=False);g=slice(i0,min(b.n,i0+50));x=v[g]@w[:k].T@w[:k];E[g]=v[g]-x;f[g]=v[g]@w[:1].T@w[:1]
    return E,f
pc=lambda b:b.memo('pc',lambda:pca(b));add(F,'pca residual fade',lambda b:(lambda e:on(L(z(np.cumsum(e,0),60)<-2.2,z(np.cumsum(e,0),60)>2.2)))(pc(b)[0]));add(F,'first component momentum',lambda b:(lambda e:on(L(e>1.8,e<-1.8)))(rs(pc(b)[1],20)/(20**.5*sd(pc(b)[1],200)+1e-9)))
@m(F,'lead lag regression (28 to 1)')
def _(b):
    r=np.nan_to_num(df(cv(b)));r=r/(np.nan_to_num(sd(r,200),nan=1)+1e-15);r[:201]=0;n=min(1500,b.n//3);o=np.zeros(b.c.shape)
    for i0 in range(n,b.n,100):
        a=r[max(0,i0-3000):i0];XX=a[:-1];W_=np.linalg.solve(XX.T@XX+200*np.eye(8),XX.T@a[1:]);g=slice(i0,min(b.n,i0+100));q=r[g]@W_;t=np.quantile(np.abs(pd_(a[:-1]@W_)),.98);o[g]=np.where(np.abs(pd_(q))>t,np.sign(pd_(q)),0)
    return o
add(F,'usd leads commodity crosses',lambda b:(lambda s:on(np.where((np.abs(s[:,[0]])>2)&np.isin(B1,(3,7))&np.isin(B2,(4,5,6)),-np.sign(s[:,[0]]),0)))(cs(b,4)));add(F,'risk mood: aud vs jpy leads others',lambda b:(lambda g:on(np.where((np.abs(g)>2.2)&np.isin(B1,(2,7,1))&np.isin(B2,(4,6,0)),np.sign(g),0)))((cs(b,6)[:,[3]]-cs(b,6)[:,[4]])))
add(F,'correlation break snapback',lambda b:(lambda r:(lambda o:on(o))(sum(np.where((np.arange(28)==y)[None,:],np.where((D_(r[:,x]).rolling(200).corr(D_(r[:,y][:,None])[0]).to_numpy().reshape(-1,1)>.5)&(D_(r[:,x]).rolling(15).corr(D_(r[:,y][:,None])[0]).to_numpy().reshape(-1,1)<-.1),np.sign(rs(r[:,[x]],15)-rs(r[:,[y]],15)),0),0) for x,y in SIS)))(ret(b)))
add(F,'all yen crosses aligned',lambda b:(lambda s:on(np.where((B2==4)&((s==1).sum(1)==7)[:,None],1,np.where((B2==4)&((s==-1).sum(1)==7)[:,None],-1,0))))(np.where(B2==4,np.sign(b.c-sma(b.c,30)),0)));add(F,'one yen cross diverges',lambda b:(lambda s:on(np.where((B2==4)&((s==1).sum(1)==6)[:,None]&(s==-1),1,np.where((B2==4)&((s==-1).sum(1)==6)[:,None]&(s==1),-1,0))))(np.where(B2==4,np.sign(b.c-sma(b.c,30)),0)))
# ---------- 13 daily currency indices supplied by the user
F='INDEX'
def ix(b):
    def f():
        x,_=index(M.HT);k=np.searchsorted(x.index+pd.Timedelta(days=1,hours=1),M.t[b.st],side='right')-1;R={c:pd.read_csv(f'{S}/idx/{c.lower()}.csv',parse_dates=['Date']).set_index('Date').reindex(x.index) for c in CC};return x.to_numpy(),k,{q:np.column_stack([np.log(R[c][q]) for c in CC]) for q in('Open','High','Low','Close')}
    return b.memo('ix',f)
def iday(b,f,lo,hi):
    x,k,R=ix(b);s=np.asarray(f(x,R),float);s=s[k];return at_(b,b.SM,125,L((s[:,B1]>hi)&(s[:,B2]<lo),(s[:,B1]<lo)&(s[:,B2]>hi)),60)
sg=lambda x:np.sign(np.nan_to_num(x));nz=lambda x,n:df(x,n)/(sd(df(x),60)*n**.5)
for nm,f,lo,hi in(('index 5d momentum',lambda x,R:nz(x,5),-.7,.7),('index 20d momentum',lambda x,R:nz(x,20),-.7,.7),('index 60d momentum',lambda x,R:nz(x,60),-.5,.5),('index ma20 side',lambda x,R:sg(x-sma(x,20)),-.5,.5),('index ma50 slope',lambda x,R:sg(df(sma(x,50),5)),-.5,.5),('index rsi14 extremes',lambda x,R:rsi(x),38,62),('index bollinger',lambda x,R:z(x,20),-1.4,1.4),('index donchian20',lambda x,R:np.where(x>=hh(x,20),1,np.where(x<=ll(x,20),-1,0)),-.5,.5),('index 120d range position',lambda x,R:(x-ll(x,120))/(hh(x,120)-ll(x,120)),.15,.85),('index 3 day streak',lambda x,R:rs(sg(df(x)),3),-2.5,2.5),('index macd',lambda x,R:sg(macd(x)[2]),-.5,.5),('index volatility rank',lambda x,R:-(sd(df(x),20)/np.nanmean(sd(df(x),20),1,keepdims=True)),-1.25,-.75),('index close in range',lambda x,R:(R['Close']-R['Low'])/(R['High']-R['Low']+1e-9),.2,.8),('index wide day',lambda x,R:np.where((R['High']-R['Low'])>1.4*sma(R['High']-R['Low'],20),sg(R['Close']-R['Open']),0),-.5,.5),('index short up long down',lambda x,R:np.where(sg(df(x,20))*sg(df(x,3))<0,sg(df(x,20)),0),-.5,.5)):
    add(F,nm,lambda b,f=f,lo=lo,hi=hi:iday(b,f,lo,hi),'b')
if __name__=='__main__':
    from collections import Counter
    print(len(REG),Counter(v[0] for v in REG.values()))

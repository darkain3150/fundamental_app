"""Method library part 1. One textbook setting per method, NO tuning. Each returns direction +1/-1/0 at the bar CLOSE (entry next M5 open)."""
import numpy as np,pandas as pd,warnings
from numba import njit
warnings.filterwarnings('ignore')
D_=pd.DataFrame;REG={}
def m(fam,name,tfs='abc'):
    def w(f):
        assert name not in REG,name
        REG[name]=(fam,f,tfs);return f
    return w
def add(fam,name,f,tfs='abc'):assert name not in REG,name;REG[name]=(fam,f,tfs)
sma=lambda x,n:D_(x).rolling(n,min_periods=n).mean().to_numpy()
ema=lambda x,n:D_(x).ewm(span=n,adjust=False,min_periods=n).mean().to_numpy()
rma=lambda x,n:D_(x).ewm(alpha=1/n,adjust=False,min_periods=n).mean().to_numpy()
sd=lambda x,n:D_(x).rolling(n,min_periods=n).std().to_numpy()
hh=lambda x,n:D_(x).rolling(n,min_periods=n).max().to_numpy()
ll=lambda x,n:D_(x).rolling(n,min_periods=n).min().to_numpy()
rs=lambda x,n:D_(x).rolling(n,min_periods=n).sum().to_numpy()
def sh(x,k=1):
    y=np.full(np.shape(x),np.nan);y[k:]=x[:-k];return y
df=lambda x,k=1:x-sh(x,k)
def X(a,b):return np.where((a>b)&(sh(a-b)<=0),1,np.where((a<b)&(sh(a-b)>=0),-1,0))
def L(up,dn):return np.where(up&~dn,1,np.where(dn&~up,-1,0))
def on(s):return np.where((s!=0)&(s!=np.nan_to_num(sh(s.astype(float)))),s,0)       # onset of a state
wma=lambda x,n:sum(sh(x,i)*(n-i) if i else x*n for i in range(n))/(n*(n+1)/2)
def rsi(c,n=14):d=df(c);u=rma(np.where(d>0,d,0),n);w=rma(np.where(d<0,-d,0),n);return 100*u/(u+w+1e-15)
def atr(b,n=14):pc=sh(b.c);return rma(np.fmax(b.h,pc)-np.fmin(b.l,pc),n)
def stoch(b,n=14,k=3):return sma(100*(b.c-ll(b.l,n))/(hh(b.h,n)-ll(b.l,n)+1e-15),k)
def dmi(b,n=14):
    u,d=df(b.h),-df(b.l);p=rma(np.where((u>d)&(u>0),u,0),n);q=rma(np.where((d>u)&(d>0),d,0),n);a=b.atr;P,Q=100*p/a,100*q/a;return P,Q,rma(np.nan_to_num(100*np.abs(P-Q)/(P+Q+1e-15)),n)
def macd(c,a=12,b=26,s=9):x=ema(c,a)-ema(c,b);y=ema(x,s);return x,y,x-y
def linreg(c,n):
    x=np.arange(n)-(n-1)/2;v=(x**2).sum();S1=rs(c,n);t=np.arange(len(c))[:,None].astype(float);sx=rs(c*t,n);b=(sx-(t-(n-1)/2)*S1)/v;mid=S1/n;end=mid+b*(n-1)/2;res=np.sqrt(np.maximum(D_(c).rolling(n).var(ddof=0).to_numpy()-b*b*v/n,1e-18));return b,end,res
@njit(cache=True)
def kama_(c,n):
    r=np.full(c.shape,np.nan)
    for p in range(c.shape[1]):
        k=c[n,p]
        for i in range(n+1,len(c)):
            v=0.
            for j in range(n):v+=abs(c[i-j,p]-c[i-j-1,p])
            e=abs(c[i,p]-c[i-n,p])/(v+1e-15);a=(e*(2/3-2/31)+2/31)**2;k+=a*(c[i,p]-k);r[i,p]=k
    return r
@njit(cache=True)
def sar_(h,l,s,mx):
    r=np.zeros(h.shape)
    for p in range(h.shape[1]):
        d=1;x=l[0,p];e=h[0,p];a=s
        for i in range(1,len(h)):
            x+=a*(e-x)
            if d>0:
                if l[i,p]<x:d=-1;x=e;e=l[i,p];a=s
                elif h[i,p]>e:e=h[i,p];a=min(mx,a+s)
            else:
                if h[i,p]>x:d=1;x=e;e=h[i,p];a=s
                elif l[i,p]<e:e=l[i,p];a=min(mx,a+s)
            r[i,p]=d
    return r
@njit(cache=True)
def strend_(h,l,c,a,k):
    r=np.zeros(c.shape)
    for p in range(c.shape[1]):
        d=1;ub=np.inf;lb=-np.inf
        for i in range(1,len(c)):
            if np.isnan(a[i,p]):continue
            m=(h[i,p]+l[i,p])/2;u=m+k*a[i,p];w=m-k*a[i,p]
            ub=u if (u<ub or c[i-1,p]>ub) else ub;lb=w if (w>lb or c[i-1,p]<lb) else lb
            if d>0 and c[i,p]<lb:d=-1;ub=u
            elif d<0 and c[i,p]>ub:d=1;lb=w
            r[i,p]=d
    return r
@njit(cache=True)
def piv_(h,l,k):
    "confirmed swing points (k bars each side): last & previous swing high/low and their bar ages; known only k bars later"
    n,P=h.shape;o=np.full((8,n,P),np.nan)
    for p in range(P):
        a=np.full(8,np.nan)
        for i in range(2*k,n):
            j=i-k;H=True;W=True
            for q in range(j-k,i+1):
                if h[q,p]>h[j,p]:H=False
                if l[q,p]<l[j,p]:W=False
            if H:a[1]=a[0];a[5]=a[4];a[0]=h[j,p];a[4]=j
            if W:a[3]=a[2];a[7]=a[6];a[2]=l[j,p];a[6]=j
            o[:,i,p]=a
    return o
def diverge(b,osc,n=20):
    "price at n-bar extreme but oscillator is not, then turns"
    pl,ph=b.l<=ll(b.l,n),b.h>=hh(b.h,n);ol,oh=osc>sh(ll(osc,n))+.1*sd(osc,50),osc<sh(hh(osc,n))-.1*sd(osc,50);return L(sh(pl&ol)==1.,sh(ph&oh)==1.)*(np.sign(df(b.c))==L(sh(pl&ol)==1.,sh(ph&oh)==1.))
C=lambda b:b.c
# ---------- 1 moving averages
F='MA'
add(F,'sma cross 10/30',lambda b:X(sma(b.c,10),sma(b.c,30)));add(F,'ema cross 9/21',lambda b:X(ema(b.c,9),ema(b.c,21)));add(F,'golden cross 50/200',lambda b:X(sma(b.c,50),sma(b.c,200)))
add(F,'price x sma20',lambda b:X(b.c,sma(b.c,20)));add(F,'price x sma200',lambda b:X(b.c,sma(b.c,200)))
@m(F,'triple ema align')
def _(b):x,y,z=(ema(b.c,n) for n in(8,21,55));return on(L((x>y)&(y>z),(x<y)&(y<z)))
@m(F,'ribbon expansion')
def _(b):
    e=np.array([ema(b.c,n) for n in(8,13,21,34,55)]);w=e.max(0)-e.min(0);up=(np.diff(e,axis=0)<0).all(0);dn=(np.diff(e,axis=0)>0).all(0);g=(w>sma(w,20)*1.3);return on(L(up&g,dn&g))
@m(F,'ribbon squeeze then break')
def _(b):
    e=np.array([ema(b.c,n) for n in(8,13,21,34,55)]);w=(e.max(0)-e.min(0))/b.atr;q=sh(w)<D_(w).rolling(100).quantile(.15).to_numpy();return on(L(q&(b.c>e.max(0)+.3*b.atr),q&(b.c<e.min(0)-.3*b.atr)))
@m(F,'hull turn')
def _(b):x=wma(2*wma(b.c,10)-wma(b.c,20),4);return on(np.sign(np.nan_to_num(df(x))))
@m(F,'kama turn')
def _(b):x=kama_(b.c,10);g=df(x)/b.atr;return on(L(g>.05,g<-.05))
add(F,'dema cross',lambda b:X((lambda e:2*e-ema(e,12))(ema(b.c,12)),(lambda e:2*e-ema(e,26))(ema(b.c,26))))
@m(F,'tema price cross')
def _(b):e=ema(b.c,20);f=ema(e,20);g=ema(f,20);return X(b.c,3*e-3*f+g)
add(F,'zero lag ema cross',lambda b:X(ema(2*b.c-sh(b.c,5),10),ema(2*b.c-sh(b.c,12),25)));add(F,'vwma vs sma',lambda b:X(rs(b.c*b.v,20)/rs(b.v,20),sma(b.c,20)))
add(F,'ma envelope fade',lambda b:on(L(b.c<sma(b.c,20)-2.5*b.atr,b.c>sma(b.c,20)+2.5*b.atr)))
@m(F,'pullback to ema21 in trend')
def _(b):e,s=ema(b.c,21),ema(b.c,100);return on(L((e>s)&(b.l<=e)&(b.c>e)&(sh(b.l)>sh(e)),(e<s)&(b.h>=e)&(b.c<e)&(sh(b.h)<sh(e))))
@m(F,'sma200 bounce')
def _(b):s=sma(b.c,200);return on(L((b.l<=s)&(b.c>s+.2*b.atr)&(sh(b.c,5)>s),(b.h>=s)&(b.c<s-.2*b.atr)&(sh(b.c,5)<s)))
add(F,'regression slope sign',lambda b:on(np.sign(np.nan_to_num(linreg(b.c,50)[0]))));add(F,'regression end cross',lambda b:X(b.c,linreg(b.c,30)[1]))
@m(F,'guppy compression flip')
def _(b):s=np.array([ema(b.c,n) for n in(3,5,8,10,12,15)]);g=np.array([ema(b.c,n) for n in(30,35,40,45,50,60)]);return on(L(s.min(0)>g.max(0),s.max(0)<g.min(0)))
@m(F,'alligator awake')
def _(b):p=(b.h+b.l)/2;j,t,w=sh(rma(p,13),8),sh(rma(p,8),5),sh(rma(p,5),3);return on(L((w>t)&(t>j)&(b.c>w),(w<t)&(t<j)&(b.c<w)))
add(F,'ma slope acceleration',lambda b:on(np.sign(np.nan_to_num(df(sma(b.c,20),5)))*(np.sign(np.nan_to_num(df(df(sma(b.c,20),5),5)))==np.sign(np.nan_to_num(df(sma(b.c,20),5))))))
add(F,'distance from ema50 snapback',lambda b:on(L((b.c-ema(b.c,50))/sd(b.c-ema(b.c,50),200)<-2.5,(b.c-ema(b.c,50))/sd(b.c-ema(b.c,50),200)>2.5)))
@m(F,'t3 cross')
def _(b):
    e=b.c;E=[]
    for _ in range(6):e=ema(e,5);E.append(e)
    a=.7;t=-a**3*E[5]+(3*a*a+3*a**3)*E[4]+(-6*a*a-3*a-3*a**3)*E[3]+(1+3*a+a**3+3*a*a)*E[2];return X(b.c,t)
# ---------- 2 oscillators
F='OSC'
rev=lambda x,lo,hi:L((x>lo)&(sh(x)<=lo),(x<hi)&(sh(x)>=hi))      # leaves an extreme zone
add(F,'rsi14 leaves 30/70',lambda b:rev(rsi(b.c),30,70));add(F,'rsi14 x50',lambda b:X(rsi(b.c),50+0*b.c));add(F,'rsi2 connors',lambda b:on(L((rsi(b.c,2)<5)&(b.c>sma(b.c,200)),(rsi(b.c,2)>95)&(b.c<sma(b.c,200)))))
add(F,'rsi divergence',lambda b:diverge(b,rsi(b.c)));add(F,'rsi range shift 40/60',lambda b:on(L((ll(rsi(b.c),30)>38)&(df(b.c)>0)&(rsi(b.c)<50),(hh(rsi(b.c),30)<62)&(df(b.c)<0)&(rsi(b.c)>50))))
add(F,'rsi breakout of own range',lambda b:on(L(rsi(b.c)>sh(hh(rsi(b.c),40)),rsi(b.c)<sh(ll(rsi(b.c),40)))));add(F,'rsi failure swing',lambda b:on(L((ll(rsi(b.c),20)<30)&(ll(rsi(b.c),5)>33)&(rsi(b.c)>sh(hh(rsi(b.c),6))),(hh(rsi(b.c),20)>70)&(hh(rsi(b.c),5)<67)&(rsi(b.c)<sh(ll(rsi(b.c),6))))))
add(F,'stoch cross in zone',lambda b:(lambda k:np.where((X(k,sma(k,3))>0)&(k<25),1,np.where((X(k,sma(k,3))<0)&(k>75),-1,0)))(stoch(b)));add(F,'stoch pop',lambda b:X(stoch(b),75+0*b.c)*(X(stoch(b),75+0*b.c)>0)+X(stoch(b),25+0*b.c)*(X(stoch(b),25+0*b.c)<0))
add(F,'stoch rsi',lambda b:(lambda r:rev(sma((r-ll(r,14))/(hh(r,14)-ll(r,14)+1e-9)*100,3),20,80))(rsi(b.c)))
cci=lambda b,n=20:(lambda t:(t-sma(t,n))/(.015*D_(np.abs(t-sma(t,n))).rolling(n).mean().to_numpy()+1e-15))((b.h+b.l+b.c)/3)
add(F,'cci leaves 100',lambda b:rev(cci(b),-100,100));add(F,'cci breakout 100',lambda b:on(L(cci(b)>100,cci(b)<-100)));add(F,'cci zero cross',lambda b:X(cci(b),0*b.c))
add(F,'williams %r',lambda b:rev(100*(b.c-ll(b.l,10))/(hh(b.h,10)-ll(b.l,10)+1e-15),10,90));add(F,'macd cross',lambda b:X(*macd(b.c)[:2]));add(F,'macd zero',lambda b:X(macd(b.c)[0],0*b.c))
add(F,'macd hist turn',lambda b:(lambda h:L((h<0)&(df(h)>0)&(sh(df(h))<=0),(h>0)&(df(h)<0)&(sh(df(h))>=0)))(macd(b.c)[2]));add(F,'macd divergence',lambda b:diverge(b,macd(b.c)[0],30));add(F,'macd with trend200',lambda b:(lambda x:np.where(x*np.sign(b.c-ema(b.c,200))>0,x,0))(X(*macd(b.c)[:2])))
add(F,'roc zero',lambda b:X(df(b.c,12),0*b.c));add(F,'momentum acceleration',lambda b:on(L((df(b.c,10)>0)&(df(b.c,10)>sh(df(b.c,10),5)*2)&(sh(df(b.c,10),5)>0),(df(b.c,10)<0)&(df(b.c,10)<sh(df(b.c,10),5)*2)&(sh(df(b.c,10),5)<0))))
add(F,'trix',lambda b:X(df(ema(ema(ema(b.c,15),15),15)),ema(np.nan_to_num(df(ema(ema(ema(b.c,15),15),15))),9)));tsi=lambda c:100*ema(ema(np.nan_to_num(df(c)),25),13)/(ema(ema(np.abs(np.nan_to_num(df(c))),25),13)+1e-15);add(F,'tsi signal cross',lambda b:X(tsi(b.c),ema(np.nan_to_num(tsi(b.c)),7)))
@m(F,'ultimate osc')
def _(b):pc=sh(b.c);bp=b.c-np.fmin(b.l,pc);tr=np.fmax(b.h,pc)-np.fmin(b.l,pc);u=100*(4*rs(bp,7)/rs(tr,7)+2*rs(bp,14)/rs(tr,14)+rs(bp,28)/rs(tr,28))/7;return rev(u,30,70)
ao=lambda b:sma((b.h+b.l)/2,5)-sma((b.h+b.l)/2,34)
add(F,'awesome zero',lambda b:X(ao(b),0*b.c));add(F,'awesome saucer',lambda b:(lambda a:L((a>0)&(df(a)>0)&(sh(df(a))<0)&(sh(df(a),2)<0),(a<0)&(df(a)<0)&(sh(df(a))>0)&(sh(df(a),2)>0)))(ao(b)));add(F,'awesome twin peaks',lambda b:diverge(b,ao(b),30));add(F,'accelerator',lambda b:X(ao(b)-sma(ao(b),5),0*b.c))
add(F,'dpo',lambda b:X(b.c-sma(b.c,21)*0-sh(sma(b.c,21),11),0*b.c));add(F,'kst',lambda b:(lambda k:X(k,sma(k,9)))(sma(df(b.c,10),10)+2*sma(df(b.c,15),10)+3*sma(df(b.c,20),10)+4*sma(df(b.c,30),15)));add(F,'relative vigor',lambda b:(lambda r:X(r,sma(r,4)))(sma(b.c-b.o,10)/sma(b.h-b.l,10)))
@m(F,'fisher transform')
def _(b):p=(b.h+b.l)/2;x=np.clip(ema(np.nan_to_num(2*(p-ll(p,10))/(hh(p,10)-ll(p,10)+1e-15)-1),5),-.999,.999);f=ema(.5*np.log((1+x)/(1-x)),3);return np.where(np.abs(sh(f))>1,X(f,sh(f)),0)
add(F,'cmo',lambda b:(lambda d:rev(100*rs(d,14)/rs(np.abs(d),14),-50,50))(df(b.c)));add(F,'coppock',lambda b:(lambda k:L((k<0)&(df(k)>0)&(sh(df(k))<=0),(k>0)&(df(k)<0)&(sh(df(k))>=0)))(wma(df(b.c,14)+df(b.c,11),10)))
add(F,'elder ray',lambda b:(lambda e:on(L((df(e)>0)&(b.l<e)&(df(b.l-e)>0),(df(e)<0)&(b.h>e)&(df(b.h-e)<0))))(ema(b.c,13)));add(F,'elder impulse',lambda b:(lambda e,h:on(L((df(e)>0)&(df(h)>0),(df(e)<0)&(df(h)<0))))(ema(b.c,13),macd(b.c)[2]))
@m(F,'schaff cycle')
def _(b):x=ema(b.c,23)-ema(b.c,50);k=ema(np.nan_to_num((x-ll(x,10))/(hh(x,10)-ll(x,10)+1e-15)*100),3);s=ema(np.nan_to_num((k-ll(k,10))/(hh(k,10)-ll(k,10)+1e-9)*100),3);return rev(s,25,75)
@m(F,'wavetrend')
def _(b):p=(b.h+b.l+b.c)/3;e=ema(p,10);d=ema(np.nan_to_num(np.abs(p-e)),10);t=ema(np.nan_to_num((p-e)/(.015*d+1e-15)),21);y=sma(t,4);x=X(t,y);return np.where((x>0)&(t<-40),1,np.where((x<0)&(t>40),-1,0))
@m(F,'connors rsi')
def _(b):
    d=np.sign(np.nan_to_num(df(b.c)));g=np.zeros_like(d)
    for i in range(1,len(d)):g[i]=np.where(d[i]==0,0,np.where(np.sign(g[i-1])==d[i],g[i-1]+d[i],d[i]))
    r=(rsi(b.c,3)+rsi(g,2)+100*D_(df(b.c)).rolling(100).rank(pct=True).to_numpy())/3;return on(L(r<10,r>90))
@m(F,'laguerre rsi')
def _(b):
    a=.8;c=b.c;l0=l1=l2=l3=c[0];r=np.zeros_like(c)
    for i in range(1,len(c)):
        n0=(1-a)*c[i]+a*l0;n1=-a*n0+l0+a*l1;n2=-a*n1+l1+a*l2;n3=-a*n2+l2+a*l3;cu=np.maximum(n0-n1,0)+np.maximum(n1-n2,0)+np.maximum(n2-n3,0);cd=np.maximum(n1-n0,0)+np.maximum(n2-n1,0)+np.maximum(n3-n2,0);r[i]=100*cu/(cu+cd+1e-15);l0,l1,l2,l3=n0,n1,n2,n3
    return rev(r,20,80)
add(F,'qqe-like smoothed rsi trail',lambda b:(lambda r:X(r,ema(r,14)))(ema(np.nan_to_num(rsi(b.c),nan=50),5))*(np.abs(ema(np.nan_to_num(rsi(b.c),nan=50),5)-50)>5));add(F,'smi',lambda b:(lambda s:rev(s,-40,40))(100*ema(ema(np.nan_to_num(b.c-(hh(b.h,13)+ll(b.l,13))/2),25),2)/(ema(ema(np.nan_to_num((hh(b.h,13)-ll(b.l,13))/2),25),2)+1e-15)))
add(F,'three oscillators agree',lambda b:on(L((rsi(b.c)<35)&(stoch(b)<20)&(cci(b)<-100),(rsi(b.c)>65)&(stoch(b)>80)&(cci(b)>100))));add(F,'psychological line',lambda b:on(L(rs((df(b.c)>0)*1.,12)<=3,rs((df(b.c)>0)*1.,12)>=9)))
# ---------- 3 volatility & bands
F='VOL'
bb=lambda c,n=20,k=2:(sma(c,n)-k*sd(c,n),sma(c,n)+k*sd(c,n))
add(F,'bollinger reentry',lambda b:(lambda B:L((b.c>B[0])&(sh(b.c)<sh(B[0])),(b.c<B[1])&(sh(b.c)>sh(B[1]))))(bb(b.c)));add(F,'bollinger breakout',lambda b:(lambda B:on(L(b.c>B[1],b.c<B[0])))(bb(b.c)))
@m(F,'bollinger squeeze break')
def _(b):lo,hi=bb(b.c);w=(hi-lo)/b.atr;q=D_(w<D_(w).rolling(120).quantile(.1).to_numpy()).rolling(6).max().to_numpy()==1;return on(L(q&(b.c>hi),q&(b.c<lo)))
add(F,'bollinger band walk',lambda b:(lambda B:on(L(rs((b.c>B[1])*1.,5)>=3,rs((b.c<B[0])*1.,5)>=3)))(bb(b.c,20,1.5)));add(F,'bollinger w bottom',lambda b:(lambda B:on(L((D_(sh(b.l,3)<sh(B[0],3)).rolling(12).max().to_numpy()==1)&(ll(b.l,3)>B[0])&(b.l<sma(b.c,20))&(b.c>sh(hh(b.h,3))),(D_(sh(b.h,3)>sh(B[1],3)).rolling(12).max().to_numpy()==1)&(hh(b.h,3)<B[1])&(b.h>sma(b.c,20))&(b.c<sh(ll(b.l,3))))))(bb(b.c)))
add(F,'keltner break',lambda b:(lambda e:on(L(b.c>e+2*b.atr,b.c<e-2*b.atr)))(ema(b.c,20)));add(F,'keltner reentry',lambda b:(lambda e:L((b.c>e-2*b.atr)&(sh(b.c)<sh(e-2*b.atr)),(b.c<e+2*b.atr)&(sh(b.c)>sh(e+2*b.atr))))(ema(b.c,20)))
@m(F,'ttm squeeze fire')
def _(b):lo,hi=bb(b.c);e=ema(b.c,20);s=(hi<e+1.5*b.atr)&(lo>e-1.5*b.atr);f=(sh(s)==1)&~s;d=np.sign(b.c-(hh(b.h,20)+ll(b.l,20))/4-e/2);return np.where(f,d,0)
add(F,'donchian20 break',lambda b:on(L(b.c>sh(hh(b.h,20)),b.c<sh(ll(b.l,20)))));add(F,'donchian55 break',lambda b:on(L(b.c>sh(hh(b.h,55)),b.c<sh(ll(b.l,55)))));add(F,'donchian mid cross',lambda b:X(b.c,(hh(b.h,20)+ll(b.l,20))/2))
add(F,'turtle soup',lambda b:L((b.l<sh(ll(b.l,20)))&(b.c>sh(ll(b.l,20))),(b.h>sh(hh(b.h,20)))&(b.c<sh(hh(b.h,20)))))
add(F,'chandelier flip',lambda b:(lambda s:on(s))(np.sign(D_(np.where(b.c<hh(b.h,22)-3*b.atr,-1,np.where(b.c>ll(b.l,22)+3*b.atr,1,np.nan))).ffill().fillna(0).to_numpy())));add(F,'supertrend',lambda b:on(strend_(b.h,b.l,b.c,b.atr,3.)));add(F,'parabolic sar',lambda b:on(sar_(b.h,b.l,.02,.2)));add(F,'sar slow',lambda b:on(sar_(b.h,b.l,.005,.05)))
R_=lambda b:b.h-b.l
nr=lambda b,n:R_(b)<=ll(R_(b),n)
add(F,'nr4 break',lambda b:(lambda k:L(k&(b.c>sh(b.h)),k&(b.c<sh(b.l))))(sh(nr(b,4))==1));add(F,'nr7 break',lambda b:(lambda k:L(k&(b.c>sh(b.h)),k&(b.c<sh(b.l))))(sh(nr(b,7))==1));ins=lambda b:(b.h<sh(b.h))&(b.l>sh(b.l))
add(F,'inside bar break',lambda b:(lambda k:L(k&(b.c>sh(b.h,2)),k&(b.c<sh(b.l,2))))(sh(ins(b))==1));add(F,'double inside bar',lambda b:(lambda k:L(k&(b.c>sh(b.h)),k&(b.c<sh(b.l))))((sh(ins(b))==1)&(sh(ins(b),2)==1)))
add(F,'atr expansion follow',lambda b:np.where(R_(b)>2*sh(b.atr),np.sign(b.c-b.o),0));add(F,'volatility stop breakout',lambda b:L(b.c>sh(b.c)+1.5*sh(b.atr),b.c<sh(b.c)-1.5*sh(b.atr)));add(F,'low vol drift',lambda b:on(np.where(sd(df(b.c),20)<.7*sd(df(b.c),200),np.sign(df(b.c,20)),0)))
add(F,'vol spike fade after calm',lambda b:np.where((R_(b)>2.5*sh(b.atr))&(sh(sd(df(b.c),20)/sd(df(b.c),200))<.8),-np.sign(b.c-b.o),0));add(F,'vol cooling after shock',lambda b:np.where((sh(R_(b),3)>2.5*sh(b.atr,4))&(hh(R_(b),3)<b.atr),np.sign(sh(b.c-b.o,3)),0))
add(F,'regression channel fade',lambda b:(lambda r:on(L(b.c<r[1]-2*r[2],b.c>r[1]+2*r[2])))(linreg(b.c,100)));add(F,'regression channel break with slope',lambda b:(lambda r:on(L((b.c>r[1]+2*r[2])&(r[0]>0),(b.c<r[1]-2*r[2])&(r[0]<0))))(linreg(b.c,100)));add(F,'regression channel dip with slope',lambda b:(lambda r:on(L((b.c<r[1]-1.5*r[2])&(r[0]*100>2*b.atr),(b.c>r[1]+1.5*r[2])&(r[0]*100<-2*b.atr))))(linreg(b.c,100)))
add(F,'chaikin volatility peak',lambda b:(lambda v:np.where((v>sh(hh(v,30)))&(np.abs(df(b.c,10))>2*b.atr),-np.sign(df(b.c,10)),0))(ema(R_(b),10)/sh(ema(R_(b),10),10)));add(F,'triple range contraction',lambda b:(lambda k:on(L(k&(b.c>sh(hh(b.h,5))),k&(b.c<sh(ll(b.l,5))))))((sh(hh(b.h,5)-ll(b.l,5))<.7*sh(hh(b.h,5)-ll(b.l,5),6))&(sh(hh(b.h,5)-ll(b.l,5),6)<.8*sh(hh(b.h,5)-ll(b.l,5),11))))
# ---------- 4 trend strength
F='TREND'
@m(F,'di cross adx25')
def _(b):p,q,a=dmi(b);return np.where(a>25,X(p,q),0)
@m(F,'adx rising from low')
def _(b):p,q,a=dmi(b);return on(np.where((a>20)&(sh(ll(a,20))<15)&(df(a,3)>0),np.sign(p-q),0))
@m(F,'adx exhaustion')
def _(b):p,q,a=dmi(b);return np.where((sh(a)>45)&(df(a)<0)&(sh(df(a))>=0),-np.sign(p-q),0)
@m(F,'holy grail adx pullback')
def _(b):p,q,a=dmi(b);e=ema(b.c,20);return on(L((a>30)&(p>q)&(b.l<=e)&(b.c>e),(a>30)&(p<q)&(b.h>=e)&(b.c<e)))
add(F,'low adx band fade',lambda b:(lambda d,B:on(L((d[2]<18)&(b.c<B[0]),(d[2]<18)&(b.c>B[1]))))(dmi(b),bb(b.c)))
argx=lambda x,n,f:n-1-D_(x).rolling(n).apply(f,raw=True).to_numpy()
add(F,'aroon cross',lambda b:X(-argx(b.h,25,np.argmax),-argx(b.l,25,np.argmin)));add(F,'vortex',lambda b:X(rs(np.abs(b.h-sh(b.l)),14),rs(np.abs(b.l-sh(b.h)),14)))
ich=lambda b:((hh(b.h,9)+ll(b.l,9))/2,(hh(b.h,26)+ll(b.l,26))/2,(hh(b.h,52)+ll(b.l,52))/2)
add(F,'ichimoku tk cross',lambda b:X(*ich(b)[:2]))
@m(F,'ichimoku cloud break')
def _(b):t,k,s=ich(b);a,z=sh((t+k)/2,26),sh(s,26);return on(L(b.c>np.fmax(a,z),b.c<np.fmin(a,z)))
@m(F,'ichimoku three confirmations')
def _(b):t,k,s=ich(b);a,z=sh((t+k)/2,26),sh(s,26);return on(L((t>k)&(b.c>np.fmax(a,z))&(b.c>sh(b.h,26)),(t<k)&(b.c<np.fmin(a,z))&(b.c<sh(b.l,26))))
@m(F,'kijun bounce')
def _(b):t,k,s=ich(b);return on(L((df(k,5)>0)&(b.l<=k)&(b.c>k),(df(k,5)<0)&(b.h>=k)&(b.c<k)))
add(F,'cloud twist',lambda b:(lambda i:X((i[0]+i[1])/2,i[2]))(ich(b)));add(F,'chikou cross',lambda b:X(b.c,sh(b.c,26)))
def ha(b):
    c=(b.o+b.h+b.l+b.c)/4;o=np.zeros_like(c);o[0]=b.o[0]
    for i in range(1,len(c)):o[i]=(o[i-1]+c[i-1])/2
    return o,np.fmax(b.h,np.fmax(o,c)),np.fmin(b.l,np.fmin(o,c)),c
add(F,'heikin ashi flip',lambda b:(lambda x:on(np.sign(x[3]-x[0])))(ha(b)));add(F,'heikin ashi no wick',lambda b:(lambda x:on(L((x[3]>x[0])&(x[2]>=x[0]-1e-12)&(sh(x[3]-x[0])>0),(x[3]<x[0])&(x[1]<=x[0]+1e-12)&(sh(x[3]-x[0])<0))))(ha(b)))
er=lambda c,n:np.abs(df(c,n))/(rs(np.abs(df(c)),n)+1e-15)
add(F,'efficiency ratio trend',lambda b:on(np.where(er(b.c,20)>.5,np.sign(df(b.c,20)),0)));chop=lambda b,n=14:100*np.log10(rs(b.atr,n)/(hh(b.h,n)-ll(b.l,n)+1e-15))/np.log10(n);add(F,'choppiness exits chop',lambda b:np.where((chop(b)<50)&(sh(hh(chop(b),5))>61.8),np.sign(df(b.c,5)),0))
add(F,'mass index bulge',lambda b:(lambda M_:np.where((M_<26.5)&(sh(M_)>=26.5)&(hh(M_,25)>27),-np.sign(df(ema(b.c,9),9)),0))(rs(ema(R_(b),9)/ema(ema(R_(b),9),9),25)));add(F,'random walk index',lambda b:X((b.h-sh(b.l,14))/(b.atr*14**.5),(sh(b.h,14)-b.l)/(b.atr*14**.5)))
add(F,'trend persistence count',lambda b:on(L(rs((b.c>sma(b.c,20))*1.,20)>=18,rs((b.c>sma(b.c,20))*1.,20)<=2)));add(F,'time series momentum 100',lambda b:on(np.sign(np.nan_to_num(df(b.c,100)))));add(F,'time series momentum vol scaled',lambda b:on(L(df(b.c,60)>1.5*sd(df(b.c),200)*60**.5,df(b.c,60)<-1.5*sd(df(b.c),200)*60**.5)))
add(F,'multi horizon momentum vote',lambda b:on(L(sum(np.sign(df(b.c,k)) for k in(5,20,60,120))==4,sum(np.sign(df(b.c,k)) for k in(5,20,60,120))==-4)));add(F,'long momentum short pullback',lambda b:on(L((df(b.c,100)>4*b.atr)&(df(b.c,5)<-1.5*b.atr),(df(b.c,100)<-4*b.atr)&(df(b.c,5)>1.5*b.atr))));add(F,'momentum skip recent',lambda b:on(L((sh(df(b.c,80),10)>5*b.atr)&(np.abs(df(b.c,10))<b.atr),(sh(df(b.c,80),10)<-5*b.atr)&(np.abs(df(b.c,10))<b.atr))))

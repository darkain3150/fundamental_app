from lib1 import *
# ---------- 5 candles
F='CANDLE'
bd=lambda b:b.c-b.o;ab=lambda b:np.abs(b.c-b.o);lw=lambda b:np.minimum(b.o,b.c)-b.l;uw=lambda b:b.h-np.maximum(b.o,b.c);tr5=lambda b:sh(df(b.c,5))/sh(b.atr);R=lambda b:b.h-b.l+1e-12
add(F,'hammer / hanging reversal',lambda b:L((lw(b)>2*ab(b))&(uw(b)<.3*R(b))&(tr5(b)<-1)&(R(b)>.8*b.atr),(uw(b)>2*ab(b))&(lw(b)<.3*R(b))&(tr5(b)>1)&(R(b)>.8*b.atr)))
add(F,'engulfing',lambda b:L((bd(b)>0)&(sh(bd(b))<0)&(b.c>sh(b.o))&(b.o<=sh(b.c)+.1*b.atr)&(ab(b)>sh(ab(b))),(bd(b)<0)&(sh(bd(b))>0)&(b.c<sh(b.o))&(b.o>=sh(b.c)-.1*b.atr)&(ab(b)>sh(ab(b)))));add(F,'engulfing at 20 extreme',lambda b:L((bd(b)>0)&(b.c>sh(b.h))&(ll(b.l,2)<=ll(b.l,20)),(bd(b)<0)&(b.c<sh(b.l))&(hh(b.h,2)>=hh(b.h,20))))
add(F,'harami',lambda b:L((sh(bd(b))<-.8*b.atr)&(bd(b)>0)&(b.h<sh(b.o))&(b.l>sh(b.c)),(sh(bd(b))>.8*b.atr)&(bd(b)<0)&(b.h<sh(b.c))&(b.l>sh(b.o))));add(F,'doji after run',lambda b:np.where((ab(b)<.1*R(b))&(np.abs(tr5(b))>2),-np.sign(tr5(b)),0))
add(F,'morning/evening star',lambda b:L((sh(bd(b),2)<-.7*b.atr)&(sh(ab(b))<.3*b.atr)&(bd(b)>.5*b.atr)&(b.c>sh((b.o+b.c)/2,2)),(sh(bd(b),2)>.7*b.atr)&(sh(ab(b))<.3*b.atr)&(bd(b)<-.5*b.atr)&(b.c<sh((b.o+b.c)/2,2))))
add(F,'three soldiers',lambda b:(lambda s:on(L(rs((bd(b)>.4*b.atr)*1.,3)==3,rs((bd(b)<-.4*b.atr)*1.,3)==3)))(0));add(F,'three inside up',lambda b:L((sh(bd(b),2)<-.6*b.atr)&(sh(b.h)<sh(b.o,2))&(sh(b.l)>sh(b.c,2))&(b.c>sh(b.h,2)),(sh(bd(b),2)>.6*b.atr)&(sh(b.h)<sh(b.c,2))&(sh(b.l)>sh(b.o,2))&(b.c<sh(b.l,2))))
add(F,'tweezer',lambda b:L((np.abs(b.l-sh(b.l))<.05*b.atr)&(sh(bd(b))<0)&(bd(b)>0)&(b.l<=ll(b.l,15)+.02*b.atr),(np.abs(b.h-sh(b.h))<.05*b.atr)&(sh(bd(b))>0)&(bd(b)<0)&(b.h>=hh(b.h,15)-.02*b.atr)));add(F,'piercing / dark cloud',lambda b:L((sh(bd(b))<-.8*b.atr)&(b.l<sh(b.l))&(b.c>sh((b.o+b.c)/2))&(b.c<sh(b.o)),(sh(bd(b))>.8*b.atr)&(b.h>sh(b.h))&(b.c<sh((b.o+b.c)/2))&(b.c>sh(b.o))))
add(F,'marubozu follow',lambda b:np.where((ab(b)>.9*R(b))&(R(b)>1.3*b.atr),np.sign(bd(b)),0));add(F,'outside bar follow',lambda b:np.where((b.h>sh(b.h))&(b.l<sh(b.l))&(ab(b)>.5*R(b)),np.sign(bd(b)),0));add(F,'outside bar at extreme',lambda b:L((b.h>sh(b.h))&(b.l<sh(b.l))&(bd(b)>0)&(b.l<=ll(b.l,20)),(b.h>sh(b.h))&(b.l<sh(b.l))&(bd(b)<0)&(b.h>=hh(b.h,20))))
add(F,'pin bar with trend',lambda b:L((lw(b)>.6*R(b))&(R(b)>b.atr)&(b.c>ema(b.c,50)),(uw(b)>.6*R(b))&(R(b)>b.atr)&(b.c<ema(b.c,50))));add(F,'pin bar failure',lambda b:L((sh(uw(b))>.6*sh(R(b)))&(sh(R(b))>b.atr)&(b.c>sh(b.h)),(sh(lw(b))>.6*sh(R(b)))&(sh(R(b))>b.atr)&(b.c<sh(b.l))))
add(F,'belt hold',lambda b:L((bd(b)>b.atr)&(lw(b)<.05*R(b))&(tr5(b)<-1),(bd(b)<-b.atr)&(uw(b)<.05*R(b))&(tr5(b)>1)));add(F,'three line strike',lambda b:L((sh(rs((bd(b)>0)*1.,3))==3)&(b.c<sh(b.o,3)),(sh(rs((bd(b)<0)*1.,3))==3)&(b.c>sh(b.o,3))));add(F,'rising three methods',lambda b:L((sh(bd(b),4)>b.atr)&(sh(hh(b.h,3))<sh(b.h,4))&(sh(ll(b.l,3))>sh(b.l,4))&(b.c>sh(b.h,4)),(sh(bd(b),4)<-b.atr)&(sh(hh(b.h,3))<sh(b.h,4))&(sh(ll(b.l,3))>sh(b.l,4))&(b.c<sh(b.l,4))))
add(F,'hikkake',lambda b:(lambda i:L((sh(i,2)==1)&(sh(b.l)<sh(b.l,2))&(b.c>sh(b.h,2)),(sh(i,2)==1)&(sh(b.h)>sh(b.h,2))&(b.c<sh(b.l,2))))((b.h<sh(b.h))&(b.l>sh(b.l))));add(F,'two bar reversal',lambda b:L((sh(bd(b))<-b.atr)&(bd(b)>b.atr),(sh(bd(b))>b.atr)&(bd(b)<-b.atr)));add(F,'key reversal',lambda b:L((b.l<sh(ll(b.l,10)))&(b.c>sh(b.h)),(b.h>sh(hh(b.h,10)))&(b.c<sh(b.l))))
def run_(b):
    s=np.sign(np.nan_to_num(df(b.c)));g=np.zeros_like(s)
    for i in range(1,len(s)):g[i]=np.where(np.sign(g[i-1])==s[i],g[i-1]+s[i],s[i])
    return g
add(F,'five closes same way fade',lambda b:(lambda g:L(g==-5,g==5))(run_(b)));add(F,'five closes same way follow break',lambda b:(lambda g:L((g>=5)&(b.c>=hh(b.h,50)-.1*b.atr),(g<=-5)&(b.c<=ll(b.l,50)+.1*b.atr)))(run_(b))*1);ibs=lambda b:(b.c-b.l)/R(b)
add(F,'internal bar strength',lambda b:L((ibs(b)<.1)&(R(b)>b.atr),(ibs(b)>.9)&(R(b)>b.atr)));add(F,'wide range bar fade',lambda b:np.where(R(b)>2.5*sh(b.atr),-np.sign(bd(b)),0)*(np.abs(tr5(b))>1.5));add(F,'body shrink after run',lambda b:np.where((sh(ab(b),2)>sh(ab(b)))&(sh(ab(b))>ab(b))&(np.abs(rs(np.sign(bd(b)),3))==3)&(np.abs(tr5(b))>1),-np.sign(bd(b)),0))
add(F,'body growth',lambda b:np.where((sh(ab(b),2)<sh(ab(b)))&(sh(ab(b))<ab(b))&(np.abs(rs(np.sign(bd(b)),3))==3),np.sign(bd(b)),0));add(F,'wick imbalance 10',lambda b:(lambda x:on(L(x>.25,x<-.25)))((rs(lw(b),10)-rs(uw(b),10))/rs(R(b),10)));add(F,'wick imbalance vs drift',lambda b:(lambda x,d:on(L((x>.15)&(d<-1),(x<-.15)&(d>1))))((rs(lw(b),10)-rs(uw(b),10))/rs(R(b),10),df(b.c,10)/b.atr))
add(F,'gap-like open jump',lambda b:np.where(np.abs(b.o-sh(b.c))>.3*sh(b.atr),-np.sign(b.o-sh(b.c)),0));add(F,'last bar wick failed next bar',lambda b:L((sh(uw(b))>.4*sh(R(b)))&(sh(bd(b))<0)&(b.c>sh(b.o)),(sh(lw(b))>.4*sh(R(b)))&(sh(bd(b))>0)&(b.c<sh(b.o))))
# ---------- 6 structure (confirmed swings only)
F='STRUCT'
pv=lambda b,k=5:b.memo(('pv',k),lambda:piv_(b.h,b.l,k))
add(F,'break of last swing',lambda b:(lambda s:X(b.c,s[0])*(X(b.c,s[0])>0)+X(b.c,s[2])*(X(b.c,s[2])<0))(pv(b)))
add(F,'hh-hl structure onset',lambda b:(lambda s:on(L((s[0]>s[1])&(s[2]>s[3]),(s[0]<s[1])&(s[2]<s[3]))))(pv(b)));add(F,'change of character',lambda b:(lambda s:L((s[0]<s[1])&(s[2]<s[3])&(X(b.c,s[0])>0),(s[0]>s[1])&(s[2]>s[3])&(X(b.c,s[2])<0)))(pv(b)))
add(F,'swing liquidity sweep',lambda b:(lambda s:L((b.l<s[2])&(b.c>s[2])&(sh(ll(b.l,3))>s[2]),(b.h>s[0])&(b.c<s[0])&(sh(hh(b.h,3))<s[0])))(pv(b)));add(F,'equal highs sweep',lambda b:(lambda s:L((np.abs(s[2]-s[3])<.2*b.atr)&(b.l<np.fmin(s[2],s[3]))&(b.c>np.fmax(s[2],s[3])),(np.abs(s[0]-s[1])<.2*b.atr)&(b.h>np.fmax(s[0],s[1]))&(b.c<np.fmin(s[0],s[1]))))(pv(b)));add(F,'equal highs break',lambda b:(lambda s:on(L((np.abs(s[0]-s[1])<.2*b.atr)&(b.c>np.fmax(s[0],s[1])+.1*b.atr),(np.abs(s[2]-s[3])<.2*b.atr)&(b.c<np.fmin(s[2],s[3])-.1*b.atr))))(pv(b)))
add(F,'double top neckline',lambda b:(lambda s:L((np.abs(s[2]-s[3])<.4*b.atr)&(s[4]>s[7])&(s[4]<s[6])&(X(b.c,s[0])>0),(np.abs(s[0]-s[1])<.4*b.atr)&(s[6]>s[5])&(s[6]<s[4])&(X(b.c,s[2])<0)))(pv(b)))
def tl(b,k=5):
    s=pv(b,k);t=np.arange(len(b.c))[:,None];u=s[0]+(s[0]-s[1])/(s[4]-s[5])*(t-s[4]);w=s[2]+(s[2]-s[3])/(s[6]-s[7])*(t-s[6]);return s,u,w
add(F,'trendline break',lambda b:(lambda z:L((z[0][0]<z[0][1])&(X(b.c,z[1])>0),(z[0][2]>z[0][3])&(X(b.c,z[2])<0)))(tl(b)));add(F,'trendline bounce',lambda b:(lambda z:on(L((z[0][2]>z[0][3])&(b.l<=z[2]+.1*b.atr)&(b.c>z[2]+.2*b.atr),(z[0][0]<z[0][1])&(b.h>=z[1]-.1*b.atr)&(b.c<z[1]-.2*b.atr))))(tl(b)))
add(F,'trendline retest',lambda b:(lambda z:on(L((z[0][0]<z[0][1])&(sh(hh(b.c-z[1],10))>.7*b.atr)&(b.l<=z[1]+.1*b.atr)&(b.c>z[1]),(z[0][2]>z[0][3])&(sh(ll(b.c-z[2],10))<-.7*b.atr)&(b.h>=z[2]-.1*b.atr)&(b.c<z[2]))))(tl(b)))
add(F,'symmetric triangle break',lambda b:(lambda z:L((z[0][0]<z[0][1])&(z[0][2]>z[0][3])&(X(b.c,z[1])>0),(z[0][0]<z[0][1])&(z[0][2]>z[0][3])&(X(b.c,z[2])<0)))(tl(b)));add(F,'ascending triangle',lambda b:(lambda s:L((np.abs(s[0]-s[1])<.3*b.atr)&(s[2]>s[3]+.5*b.atr)&(X(b.c,np.fmax(s[0],s[1]))>0),(np.abs(s[2]-s[3])<.3*b.atr)&(s[0]<s[1]-.5*b.atr)&(X(b.c,np.fmin(s[2],s[3]))<0)))(pv(b)))
add(F,'wedge reversal',lambda b:(lambda z:L((z[0][0]<z[0][1])&(z[0][2]<z[0][3])&((z[0][1]-z[0][0])>(z[0][3]-z[0][2])*1.3)&(X(b.c,z[1])>0),(z[0][0]>z[0][1])&(z[0][2]>z[0][3])&((z[0][2]-z[0][3])>(z[0][0]-z[0][1])*1.3)&(X(b.c,z[2])<0)))(tl(b)))
add(F,'flag break',lambda b:(lambda p,r:on(L((p>3)&(r<1.8)&(b.c>sh(hh(b.h,8))),(p<-3)&(r<1.8)&(b.c<sh(ll(b.l,8))))))(sh(df(b.c,10),9)/b.atr,sh(hh(b.h,8)-ll(b.l,8))/b.atr))
def hs(b):
    H=b.h;s=pv(b);p3h=b.memo('p3h',lambda:np.where(True,_prev(s[1],s[5]),0));p3l=b.memo('p3l',lambda:_prev(s[3],s[7]));return s,p3h,p3l
def _prev(v,a):
    o=np.full(v.shape,np.nan)
    for p in range(v.shape[1]):
        k=pd.Series(a[:,p]);chg=k.ne(k.shift())&k.notna();x=pd.Series(np.where(chg,pd.Series(v[:,p]).ffill().shift(),np.nan)).ffill();o[:,p]=x
    return o
add(F,'head and shoulders',lambda b:(lambda z:L((z[0][3]<z[0][2]-.5*b.atr)&(z[0][3]<z[2]-.5*b.atr)&(np.abs(z[0][2]-z[2])<1.2*b.atr)&(X(b.c,np.fmax(z[0][0],z[0][1]))>0),(z[0][1]>z[0][0]+.5*b.atr)&(z[0][1]>z[1]+.5*b.atr)&(np.abs(z[0][0]-z[1])<1.2*b.atr)&(X(b.c,np.fmin(z[0][2],z[0][3]))<0)))(hs(b)))
add(F,'three drives',lambda b:(lambda z:L((z[0][2]<z[0][3])&(z[0][3]<z[2])&(b.c>sh(hh(b.h,5)))&(b.c<z[0][2]+2*b.atr),(z[0][0]>z[0][1])&(z[0][1]>z[1])&(b.c<sh(ll(b.l,5)))&(b.c>z[0][0]-2*b.atr)))(hs(b))*1)
add(F,'1-2-3 reversal',lambda b:(lambda s:L((s[2]>s[3])&(s[6]>s[4])&(X(b.c,s[0])>0)&(sh(b.c,60)>s[0]),(s[0]<s[1])&(s[4]>s[6])&(X(b.c,s[2])<0)&(sh(b.c,60)<s[2])))(pv(b)))
fvg=lambda b:(np.where(b.l>sh(b.h,2)+.2*b.atr,1,0),np.where(b.h<sh(b.l,2)-.2*b.atr,1,0))
@m(F,'fair value gap retest')
def _(b):u,d=fvg(b);top=D_(np.where(u,b.l,np.nan)).ffill(limit=20).to_numpy();bot=D_(np.where(d,b.h,np.nan)).ffill(limit=20).to_numpy();a=(sh(b.l)>sh(top))&(b.l<=top);e=(sh(b.h)<sh(bot))&(b.h>=bot);return on(L(a,e))
add(F,'fair value gap follow',lambda b:L(fvg(b)[0]==1,fvg(b)[1]==1))
@m(F,'fair value gap inversion')
def _(b):u,d=fvg(b);lo=D_(np.where(u,sh(b.h,2),np.nan)).ffill(limit=20).to_numpy();hi=D_(np.where(d,sh(b.l,2),np.nan)).ffill(limit=20).to_numpy();return L(X(b.c,hi)>0,X(b.c,lo)<0)
@m(F,'order block retest')
def _(b):
    imp=np.where((df(b.c,3)>2.5*b.atr)&(sh(bd(b),3)<0),1,0);imd=np.where((df(b.c,3)<-2.5*b.atr)&(sh(bd(b),3)>0),1,0);z=D_(np.where(imp,sh(b.h,3),np.nan)).ffill(limit=60).to_numpy();y=D_(np.where(imd,sh(b.l,3),np.nan)).ffill(limit=60).to_numpy();return on(L((b.l<=z)&(sh(b.l)>sh(z)),(b.h>=y)&(sh(b.h)<sh(y))))
@m(F,'breaker block')
def _(b):s=pv(b);br=D_(np.where((b.l<s[2])&(sh(b.l)>=s[2]),s[0],np.nan)).ffill(limit=30).to_numpy();bu=D_(np.where((b.h>s[0])&(sh(b.h)<=s[0]),s[2],np.nan)).ffill(limit=30).to_numpy();return L(X(b.c,br)>0,X(b.c,bu)<0)
add(F,'support flips resistance',lambda b:(lambda s:on(L((b.c>s[1])&(sh(hh(b.c,15))>s[1]+b.atr)&(b.l<=s[1]+.1*b.atr)&(bd(b)>0),(b.c<s[3])&(sh(ll(b.c,15))<s[3]-b.atr)&(b.h>=s[3]-.1*b.atr)&(bd(b)<0))))(pv(b)))
def leg(b,n=60):H,W=hh(b.h,n),ll(b.l,n);ah,al=argx(b.h,n,np.argmax),argx(b.l,n,np.argmin);up=al>ah;return H,W,up,np.where(up,(H-b.c)/(H-W+1e-12),(b.c-W)/(H-W+1e-12)),(H-W)/b.atr
def fib(b,a,z):H,W,up,r,s=b.memo('leg',lambda:leg(b));k=(r>=a)&(r<=z)&(s>4);t=np.sign(bd(b));return on(L(k&up&(t>0),k&~up&(t<0)))
for a_,z_ in((.2,.27),(.36,.42),(.47,.53),(.58,.66),(.74,.82)):add(F,f'fib {round((a_+z_)/2,2)} bounce',lambda b,a=a_,z=z_:fib(b,a,z))
add(F,'fib fail 78.6 break',lambda b:(lambda q:on(L(~q[2]&(q[3]>.85)&(q[4]>4),q[2]&(q[3]>.85)&(q[4]>4))))(b.memo('leg',lambda:leg(b))))
add(F,'fib extension 1.618 fade',lambda b:(lambda s:on(L((s[4]>s[7])&(s[6]>s[4])&(b.c<s[0]-1.618*(s[0]-s[3])-0*b.c)&(s[0]>s[3]),(s[6]>s[5])&(s[4]>s[6])&(b.c>s[2]+1.618*(s[1]-s[2]))&(s[1]>s[2]))))(pv(b)));add(F,'measured move abcd',lambda b:(lambda s:L((s[4]>s[6])&(s[0]<s[1])&(X(s[0]-(s[1]-s[3]),b.c)>0),(s[6]>s[4])&(s[2]>s[3])&(X(b.c,s[2]+(s[1]-s[3]))>0)))(pv(b)))
def harm(b,xb,xd):
    s,p3h,p3l=hs(b);r=lambda a,z,t,e=.06:np.abs(a-t*z)<e*np.abs(z);A_=s[1];X_=p3l;B_=s[3];C1=s[0];D1=s[2];bull=(s[6]>s[4])&r(A_-B_,A_-X_,xb,.08)&r(A_-D1,A_-X_,xd);A2=s[3];X2=p3h;B2_=s[1];D2=s[0];bear=(s[4]>s[6])&r(B2_-A2,X2-A2,xb,.08)&r(D2-A2,X2-A2,xd);return on(L(bull,bear))
add(F,'gartley',lambda b:harm(b,.618,.786));add(F,'bat',lambda b:harm(b,.45,.886));add(F,'butterfly/crab',lambda b:harm(b,.786,1.27)|harm(b,.618,1.618))
add(F,'range edge fade',lambda b:(lambda w:on(L((w<5*b.atr)&(b.l<=sh(ll(b.l,40))+.1*b.atr)&(bd(b)>0),(w<5*b.atr)&(b.h>=sh(hh(b.h,40))-.1*b.atr)&(bd(b)<0))))(sh(hh(b.h,40)-ll(b.l,40))));add(F,'range failed break to other side',lambda b:(lambda H,W:on(L((sh(ll(b.l,5))<sh(W,6))&(X(b.c,(sh(H,6)+sh(W,6))/2)>0),(sh(hh(b.h,5))>sh(H,6))&(X(b.c,(sh(H,6)+sh(W,6))/2)<0))))(hh(b.h,40),ll(b.l,40)));add(F,'staircase pullback depth',lambda b:(lambda s:on(L((s[0]>s[1])&(s[2]>s[3])&((s[0]-b.c)>(s[0]-s[2])*.6)&(b.c>s[2])&(bd(b)>0),(s[0]<s[1])&(s[2]<s[3])&((b.c-s[2])>(s[0]-s[2])*.6)&(b.c<s[0])&(bd(b)<0))))(pv(b)))
# ---------- 7 volume
F='VOLUME'
rv=lambda b:np.where(np.isnan(b.vn),1.,b.v/(b.vn+1e-9));obv=lambda b:np.cumsum(np.sign(np.nan_to_num(df(b.c)))*rv(b),0);clv=lambda b:((b.c-b.l)-(b.h-b.c))/R(b)
add(F,'obv cross',lambda b:X(ema(obv(b),10),ema(obv(b),30)));add(F,'obv divergence',lambda b:diverge(b,obv(b),30));add(F,'obv leads price break',lambda b:on(L((obv(b)>sh(hh(obv(b),50)))&(b.c<sh(hh(b.c,50))),(obv(b)<sh(ll(obv(b),50)))&(b.c>sh(ll(b.c,50))))))
@m(F,'money flow index')
def _(b):t=(b.h+b.l+b.c)/3;d=df(t);u=rs(np.where(d>0,t*rv(b),0),14);w=rs(np.where(d<0,t*rv(b),0),14);return rev(100*u/(u+w+1e-15),20,80)
add(F,'chaikin money flow',lambda b:(lambda x:on(L(x>.15,x<-.15)))(rs(clv(b)*rv(b),20)/rs(rv(b),20)));add(F,'a/d oscillator',lambda b:(lambda a:X(ema(a,3)-ema(a,10),0*b.c))(np.cumsum(clv(b)*rv(b),0)));add(F,'force index pullback',lambda b:(lambda f,e:on(L((f<0)&(sh(f)>=0)&(df(e)>0),(f>0)&(sh(f)<=0)&(df(e)<0))))(ema(np.nan_to_num(df(b.c)*rv(b)),2),ema(b.c,22)))
add(F,'volume climax reversal',lambda b:np.where((rv(b)>2.5)&(np.abs(clv(b))<.4)&(np.abs(tr5(b))>1.5),-np.sign(tr5(b)),0));add(F,'volume thrust follow',lambda b:np.where((rv(b)>2)&(np.abs(clv(b))>.7)&(R(b)>1.2*b.atr),np.sign(clv(b)),0));add(F,'low volume pullback',lambda b:(lambda e:L((b.c>e)&(rs((bd(b)<0)*1.,3)==3)&(sma(rv(b),3)<.8),(b.c<e)&(rs((bd(b)>0)*1.,3)==3)&(sma(rv(b),3)<.8)))(ema(b.c,50)))
add(F,'ease of movement',lambda b:X(sma(df((b.h+b.l)/2)*R(b)/(rv(b)+.1),14),0*b.c));add(F,'effort no result',lambda b:np.where((rv(b)>1.8)&(R(b)<.6*b.atr)&(np.abs(tr5(b))>1),-np.sign(tr5(b)),0));add(F,'result no effort',lambda b:np.where((rv(b)<.7)&(ab(b)>1.2*b.atr),-np.sign(bd(b)),0));add(F,'volume dry up then break',lambda b:(lambda k:on(L(k&(b.c>sh(hh(b.h,10))),k&(b.c<sh(ll(b.l,10))))))(sh(sma(rv(b),10))<.75))
add(F,'break confirmed by volume',lambda b:on(L((b.c>sh(hh(b.h,20)))&(rv(b)>1.5),(b.c<sh(ll(b.l,20)))&(rv(b)>1.5))));add(F,'break without volume fade',lambda b:on(L((b.c<sh(ll(b.l,20)))&(rv(b)<.9),(b.c>sh(hh(b.h,20)))&(rv(b)<.9))));add(F,'negative volume index',lambda b:(lambda n:X(n,ema(n,50)))(np.cumsum(np.where(rv(b)<sh(rv(b)),np.nan_to_num(df(b.c)/b.atr),0),0)));add(F,'positive volume index',lambda b:(lambda n:X(n,ema(n,50)))(np.cumsum(np.where(rv(b)>sh(rv(b)),np.nan_to_num(df(b.c)/b.atr),0),0)))
add(F,'up/down volume ratio',lambda b:(lambda x:on(L(x>.35,x<-.35)))(rs(rv(b)*np.sign(bd(b)),20)/rs(rv(b),20)));add(F,'volume weighted momentum gap',lambda b:(lambda x:on(L(x>.8,x<-.8)))((rs(df(b.c)*rv(b),20)/rs(rv(b),20)*20-df(b.c,20))/b.atr));add(F,'klinger',lambda b:(lambda k:X(k,ema(k,13)))(ema(np.nan_to_num(rv(b)*np.sign(df(b.h+b.l+b.c))),34)-ema(np.nan_to_num(rv(b)*np.sign(df(b.h+b.l+b.c))),55)))
# ---------- 8 statistical
F='STAT'
z=lambda c,n:(c-sma(c,n))/(sd(c,n)+1e-15);ret=lambda b:np.nan_to_num(df(np.log(b.c)))
def corr1(x,n):return D_(x).rolling(n).corr(D_(sh(x))).to_numpy()
add(F,'zscore50 fade',lambda b:on(L(z(b.c,50)<-2.5,z(b.c,50)>2.5)));add(F,'zscore200 fade',lambda b:on(L(z(b.c,200)<-2.3,z(b.c,200)>2.3)));add(F,'3 sigma bar follow',lambda b:(lambda r:np.where(np.abs(r)>3*sh(sd(r,100)),np.sign(r),0))(ret(b)));add(F,'autocorr adaptive',lambda b:(lambda r:on(np.where(np.abs(corr1(r,100))>.15,np.sign(corr1(r,100)*r),0)))(ret(b)))
vr=lambda b,q=10,n=200:rs(df(b.c,q)**2,n)/(q*rs(df(b.c)**2,n)+1e-15)
add(F,'variance ratio regime',lambda b:(lambda v:on(np.where(v>1.2,np.sign(df(b.c,10)),np.where(v<.8,-np.sign(df(b.c,10)),0))*(np.abs(df(b.c,10))>1.5*b.atr)))(vr(b)));add(F,'return skew reversal',lambda b:(lambda s:on(L(s>1.2,s<-1.2)))(D_(ret(b)).rolling(60).skew().to_numpy()));add(F,'semivariance tilt',lambda b:(lambda r:(lambda x:on(L(x>.35,x<-.35)))((rs(np.where(r>0,r*r,0),40)-rs(np.where(r<0,r*r,0),40))/rs(r*r,40)))(ret(b)));add(F,'jump share follow',lambda b:(lambda r:on(np.where(hh(np.abs(r),20)>.5*np.abs(rs(r,20))+3*sd(r,100),np.sign(rs(r,20)),0)))(ret(b)))
add(F,'smooth drift follow',lambda b:(lambda r:on(np.where((np.abs(rs(r,30))>2*sd(r,200)*30**.5)&(hh(np.abs(r),30)<2.5*sd(r,200)),np.sign(rs(r,30)),0)))(ret(b)));add(F,'jumpy move fade',lambda b:(lambda r:on(np.where((np.abs(rs(r,30))>2*sd(r,200)*30**.5)&(hh(np.abs(r),30)>4*sd(r,200)),-np.sign(rs(r,30)),0)))(ret(b)))
@m(F,'kalman trend')
def _(b):
    x=b.c[0].copy();v=np.zeros(28);o=np.zeros_like(b.c);a,g=.1,.005
    for i in range(1,len(b.c)):p=x+v;e=b.c[i]-p;x=p+a*e;v=v+g*e;o[i]=v
    return on(L(o>.05*b.atr,o<-.05*b.atr))
@m(F,'ou half life fade')
def _(b):c=b.c;n=100;d=df(c);x=sh(c)-sma(sh(c),n);be=rs(x*d,n)/(rs(x*x,n)+1e-15);return on(np.where((be<-.08)&(np.abs(z(c,n))>1.5),-np.sign(z(c,n)),0))
@m(F,'nearest pattern vote')
def _(b):
    r=ret(b)/(sd(ret(b),100)+1e-15);W=8;n=len(r);H=8;out=np.zeros(r.shape);f=D_(ret(b)).rolling(H).sum().shift(-H).to_numpy();st=max(1,n//900)
    for p in range(28):
        P_=np.lib.stride_tricks.sliding_window_view(np.nan_to_num(r[:,p]),W)
        for i in range(600 if n>1200 else n//2,n,st):
            lo=max(0,i-3000);a=P_[lo:i-W-H+1];
            if len(a)<200:continue
            dd=((a-P_[i-W+1])**2).sum(1);k=np.argpartition(dd,30)[:30]+lo+W-1;m_=np.nanmean(f[k,p]);s_=np.nanstd(f[k,p])/30**.5
            if abs(m_)>2*s_:out[i,p]=np.sign(m_)
    return out
@m(F,'rolling regression forecast')
def _(b):
    r=ret(b);n=len(r);fe=[ret(b),rs(r,5),rs(r,20),rs(r,60),z(b.c,50),(rsi(b.c)-50)/50];S_=np.array([x/(sd(x,200)+1e-15) for x in fe]);S_=np.nan_to_num(np.clip(S_,-4,4));H=8;y=D_(r).rolling(H).sum().shift(-H).to_numpy();y=y/(sd(r,200)+1e-15);out=np.zeros(r.shape);w=None
    for i in range(500 if n>1000 else n//2,n):
        if w is None or i%100==0:a=slice(max(200,i-3000),i-H);XX=S_[:,a].reshape(6,-1);yy=np.nan_to_num(y[a]).ravel();w=np.linalg.solve(XX@XX.T+50*np.eye(6),XX@yy);t=np.quantile(np.abs(w@XX),.97)
        q=w@S_[:,i];out[i]=np.where(np.abs(q)>t,np.sign(q),0)
    return on(out)
add(F,'entropy low follow',lambda b:(lambda u:on(np.where(np.abs(u-.5)>.22,np.sign(u-.5),0)))(sma((df(b.c)>0)*1.,30)));add(F,'runs exhaustion by length',lambda b:(lambda g:(lambda q:np.where(np.abs(g)>=np.fmax(q,4),-np.sign(g),0))(D_(np.abs(g)).rolling(300).quantile(.985).to_numpy()))(run_(b)));add(F,'drawdown from peak buy',lambda b:(lambda u,d:on(L((u>3)&(sh(b.c,100)<b.c),(d>3)&(sh(b.c,100)>b.c))))((hh(b.h,30)-b.c)/b.atr,(b.c-ll(b.l,30))/b.atr))
add(F,'time since extreme',lambda b:(lambda a,q:on(L((a==20)&(b.c<ll(b.l,60)+3*b.atr),(q==20)&(b.c>hh(b.h,60)-3*b.atr))))(argx(b.l,60,np.argmin),argx(b.h,60,np.argmax)));add(F,'range position mean',lambda b:on(L(((b.c-ll(b.l,100))/(hh(b.h,100)-ll(b.l,100)+1e-12)<.1)&(vr(b)<.9),((b.c-ll(b.l,100))/(hh(b.h,100)-ll(b.l,100)+1e-12)>.9)&(vr(b)<.9))))

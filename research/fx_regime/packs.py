"""Complete packages: order (market / stop / limit with expiry), wrong level, goal, and a state that must stay alive - each belongs to one reason. [n]=user's third list, own=not on it.
Limit orders pay spread but no slippage and need the price to go THROUGH the level. Control: same order geometry, other day, coin side."""
import sys;sys.argv=['states.py','60'];from states import *
lag=lambda x,s:sh(x,s) if s else x
rsi=osc(np.maximum(ch,0),np.maximum(-ch,0))*100+50;HX,LX=lambda k,s=0:lag(D_(h).rolling(k,min_periods=max(2,k//2)).max().to_numpy(),s),lambda k,s=0:lag(D_(l).rolling(k,min_periods=max(2,k//2)).min().to_numpy(),s);macd=em(c,12)-em(c,26);PK={};one=np.ones((b.n,28));never=np.zeros((b.n,28),np.int8)
def P_(name,s,kind,level,exp,wrong,goal,frac=0.,g1=None,trail=0,alive=None,hold=2720):
    "s: +1/-1 at H1 close. frac: share taken at g1. trail 1: below the last 3 hours after g1. alive: signed state that must not turn against / leave"
    s=np.nan_to_num(s);i,p=np.nonzero(s[:-1]);q=b.e[i]+1;k=(q<N-300)&~lv.bad[np.minimum(q,N-1)]&(costA[p]<.12);i,p,q=i[k],p[k],q[k];d=np.sign(s[i,p]).astype(int);last={};z=[]
    for x in np.argsort(q,kind='stable'):
        y=(p[x],d[x])
        if q[x]-last.get(y,-10**9)>=144:z.append(x);last[y]=q[x]
    i,p,q,d=i[z],p[z],q[z],d[z];f=lambda x:np.asarray(x,float)[i,p] if x is not None else np.full(len(i),np.nan);PK[name]=dict(q=q,p=p,d=d.astype(np.int64),kind=kind,lv=f(level),exp=exp,wr=f(wrong),gl=f(goal),frac=frac,g1=f(g1),trail=trail,al=never if alive is None else np.nan_to_num(np.asarray(alive,float)).astype(np.int8),has=alive is not None,hold=hold)
L2=lambda s,a_,b_:w(s>0,a_,b_);new=lambda x:w((x!=sh(x,1))&(np.nan_to_num(x)!=0),x,0);H1,L1,C1,O0=[dt[k] for k in('H1','L1','C1','O0')];WH,WL,WC,WO=[dt[k] for k in('WH','WL','WC','WO')]
s=sg(macd)*(sg(macd)==sg(em(c,10)-em(c,50)));P_('MACD and EMA10/50 agree, out on opposite [1]',new(s),0,None,1,None,None,alive=s)
s=sg(em(c,8)-em(c,21))*(sg(em(c,8)-em(c,21))==sg(em(c,21)-em(c,55)));R5=.12*A;P_('trend, 60-minute pending stop, 1:1 [3]',s,1,L2(s,h+.02*A,l-.02*A),12,L2(s,h-R5,l+R5),L2(s,h+R5+.04*A,l-R5-.04*A))
up,dn=bb+2*bs,bb-2*bs;s=w((c>up)&(pc>.7),1,w((c<dn)&(pc<.3),-1,0));P_('band break, half at 2/3 range, rest trails [5]',s,1,L2(s,h+.01*A,l-.01*A),36,L2(s,h-atr_*2,l+atr_*2),None,.5,L2(s,h+atr_*1.33,l-atr_*1.33),1)
gr=w(np.median(c,0)>20,1.,.01);s=w((np.ceil(c/gr)*gr-c)<.1*A,1,w((c-np.floor(c/gr)*gr)<.1*A,-1,0));lvl=L2(s,np.ceil(c/gr)*gr,np.floor(c/gr)*gr);P_('round-number grid break, 1:3 [6]',s,1,lvl+s*.02*A,96,lvl-s*.13*A,lvl+s*.47*A)
s=w((c>H1)&(sh(c,1)<=H1),1,w((c<L1)&(sh(c,1)>=L1),-1,0));lvl=L2(s,H1,L1);P_('break, then retest by limit [7]',s,2,lvl,272,lvl-s*.25*A,lvl+s*.5*(H1-L1));P_('same break bought at once (own: what waiting is worth)',s,0,None,1,lvl-s*.25*A,lvl+s*.5*(H1-L1))
H48,L48=HX(48),LX(48);im=(H48-L48)>1.5*A;s=w(im&(h>=H48)&(em(c,34)>em(c,89)),1,w(im&(l<=L48)&(em(c,34)<em(c,89)),-1,0));P_('impulse, limit at half way back [7]',s,2,(H48+L48)/2,816,L2(s,H48-.8*(H48-L48),L48+.8*(H48-L48)),L2(s,H48,L48))
s=w((WC>WO)&(c>WH)&(sh(c,1)<=WH),1,w((WC<WO)&(c<WL)&(sh(c,1)>=WL),-1,0));P_('last week high broken with weekly bias, out on Friday [9]',s,0,None,1,L2(s,LX(24),HX(24)),c+s*A,alive=keep(s,((b.dow==4)[:,None]&(b.SM>1290)[:,None]&np.ones((1,28),bool),)*2))
tz=sg(em(em(ch,25),13));s=new(tz);sw=L2(s,LX(10),HX(10));rr=np.abs(c-sw);P_('zero-line cross, part at 2R, rest until next cross [10]',s,0,None,1,sw,None,.6,c+s*2*rr,0,alive=tz)
s=w((C1>dt['O1'])&(c>O0+.25*A),1,w((C1<dt['O1'])&(c<O0-.25*A),-1,0));P_('day anchor: limit back at the open, two goals [11]',s,2,O0+0*c,204,O0-s*.3*A,O0+s*.75*A,.5,O0+s*.45*A)
dv=(c-e200)/(rs_(c-e200,200)+1e-12);s=w((dv<-2)&(rsi<30),1,w((dv>2)&(rsi>70),-1,0));P_('far from 200 average, back to it [12]',s,0,None,1,None,None,alive=far(dv,1.999))
vd=v8-rm(v8,120);rz=vd/(D_(vd).rolling(480,min_periods=120).std().to_numpy()+1e-12);dz=rz[:,B1]-rz[:,B2];s=w((dz<-3)&(rsi<30),1,w((dz>3)&(rsi>70),-1,0));P_('currency far from all its peers, back in line [14]',s,0,None,1,None,None,alive=far(dz,2.99))
hac=(o+h+l+c)/4;hao=(sh(o,1)+sh(c,1))/2;ll20,hh20=LX(20,1),HX(20,1);s=w((sh(l,1)<sh(ll20,1))&(sh(rsi,1)>D_(rsi).rolling(20).min().to_numpy()+4)&(hac>hao),1,w((sh(h,1)>sh(hh20,1))&(sh(rsi,1)<D_(rsi).rolling(20).max().to_numpy()-4)&(hac<hao),-1,0));P_('divergence turns, back to average [13]',s,0,None,1,L2(s,LX(3)-.05*A,HX(3)+.05*A),bb)
s=w(c<dn,1,w(c>up,-1,0));P_('limit deeper outside band, back to middle [15]',s,2,c-s*.15*A,36,c-s*.65*A,bb)
ms=np.asarray(Z['month stretch comes back (own)'],float);P_('month stretch, limit better by a quarter day (own)',new(ms),2,c-ms*.25*A,272,None,None,alive=ms);P_('month stretch, only after the turn shows (own)',w((ms!=0)&(sg(c-e20)==ms)&(sg(sh(c-e20,1))==-ms),ms,0),0,None,1,L2(ms,LX(24)-.1*A,HX(24)+.1*A),None,alive=ms)
s=w((h>WH)&(c<WH)&(sh(c,1)<WH),-1,w((l<WL)&(c>WL)&(sh(c,1)>WL),1,0));P_('stops above last week taken, sell the level again (own)',s,2,L2(s,WL,WH),96,L2(s,l-.05*A,h+.05*A),(WH+WL)/2)
vx=b.v>=D_(b.v).rolling(120,min_periods=48).max().to_numpy();wu,wl_=(h-np.maximum(o,c))/(rg+1e-12),(np.minimum(o,c)-l)/(rg+1e-12);s=w(vx&(wu>.5)&(rg>1.5*atr_),-1,w(vx&(wl_>.5)&(rg>1.5*atr_),1,0));P_('biggest volume of the week rejected (own)',s,2,c-s*.05*A,36,L2(s,l-.05*A,h+.05*A),c+s*.6*A)
wm=c-dt['WO0'];s=at_(b,b.NM,600,w(np.abs(wm)>1.5*A,-np.sign(wm),0)*(b.dow==4)[:,None]);P_('week move is unwound before the weekend (own)',s,0,None,1,c-s*.5*A,c+s*.4*A,hold=130)
vh=v8>=D_(v8).rolling(120,min_periods=48).max().to_numpy();vl=v8<=D_(v8).rolling(120,min_periods=48).min().to_numpy();s=w(vh[:,B1]&vl[:,B2],1,w(vl[:,B1]&vh[:,B2],-1,0));P_('both currencies at week extremes, buy the pullback (own)',s,2,c-s*.3*A,272,c-s*.9*A,c+s*.7*A)
close_=np.array([x in('AUDNZD','EURCHF','EURGBP','AUDCAD','NZDCAD','GBPCHF') for x in PAIRS])
l20=c-rm(c,480);z20=l20/(rs_(l20,480)+1e-12);s=w(close_&(z20<-1.8),1,w(close_&(z20>1.8),-1,0));P_('neighbour currencies drift apart, meet again (own)',new(s),0,None,1,None,None,alive=far(z20,1.79)*close_)
@njit(cache=True)
def go(q,p,d,kind,lev,exp,wr,gl,frac,g1,trail,al,has,hold,o,h,l,c,at,nite,sp,slp,di,RD,mk,EN,HI):
    n=len(q);R=np.full(n,np.nan);J=np.zeros(n,np.int64);F=np.zeros(n,np.int64);Ep=np.zeros(n);N=len(o)
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];off=0. if D>0 else sp[k];e=np.nan;sp_=sp[k];up_=sp_ if D>0 else 0.
        if np.isnan(a) or(kind>0 and np.isnan(lev[i])):continue
        for f in range(b,min(b+exp,N-10)):
            if kind==0:e=o[f,k]+up_+D*slp[k];break
            if kind==1 and D*((h[f,k] if D>0 else l[f,k])-lev[i])>=0:e=(max(lev[i],o[f,k]) if D>0 else min(lev[i],o[f,k]))+up_+D*slp[k];break
            if kind==2 and D*(lev[i]-((l[f,k] if D>0 else h[f,k])+up_))>.1*sp_:e=min(lev[i],o[f,k]+up_) if D>0 else max(lev[i],o[f,k]);break
        if np.isnan(e):continue
        st=e-D*3*a;W=wr[i]
        if not np.isnan(W):
            if not D*(e-W)>.05*a:W=e-D*.05*a
            if D*(W-st)>0:st=W
        tg=gl[i];tg=e+D*1e9 if np.isnan(tg) or not D*(tg-e)>.03*a else tg;g=g1[i];half=not(frac>0 and D*(g-e)>.03*a);w=1.;acc=0.;out=False;F[i]=f;Ep[i]=e
        for j in range(f,N-1):
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off
            if j>f and nite[j]>0:acc-=w*nite[j]*(mk-D*RD[di[j],k])/365*e/a
            x=np.nan
            if out or j-f>=hold or j==N-2:x=O-D*slp[k]
            elif D*((lw if D>0 else hi)-st)<=0:x=((min(O,st) if D>0 else max(O,st)) if j>f else st)-D*slp[k]
            elif j>f and D*((hi if D>0 else lw)-tg)>=0:x=tg
            if not np.isnan(x):R[i]=acc+w*D*(x-e)/a;J[i]=j;break
            if j>f and not half and D*((hi if D>0 else lw)-g)>=0:acc+=frac*D*(g-e)/a;w=1-frac;half=True
            if EN[j]:
                u=HI[j]
                if has and al[u,k]!=D:out=True
                if trail==1 and frac>0 and half and w<1 and u>3:
                    m=1e18 if D>0 else -1e18
                    for y in range(j-35,j+1):m=min(m,l[y,k]) if D>0 else max(m,h[y,k])
                    if D*(m+off-st)>0:st=m+off
    return R,J,F,Ep
EN=np.zeros(N,bool);EN[b.e]=True;HI=np.minimum(np.searchsorted(b.e,np.arange(N)),b.n-1)
def run(k):return go(k['q'],k['p'],k['d'],k['kind'],k['lv'],k['exp'],k['wr'],k['gl'],k['frac'],k['g1'],k['trail'],k['al'],k['has'],k['hold'],M.o,M.h,M.l,M.c,AT5,NT,M.sp,M.sl,di,RD,MK,EN,HI)
def fake(k,hd,rng):
    "other day, coin side; a state-based exit becomes the holding time of the real trades, dealt out"
    q,p,d=k['q'],k['p'],k['d'];a0=AT5[q,p];j=np.minimum(D0[rng.integers(8,ND-3,len(q))]+(q-D0[di[q]]),N-301);a1=AT5[j,p];s=rng.choice([-1,1],len(q));f=lambda x:M.o[j,p]+s*(x-M.o[q,p])/a0*a1;o=np.flatnonzero(~np.isnan(a1));r=dict(k);r.update(q=j[o],p=p[o],d=(d*s)[o],lv=f(k['lv'])[o],wr=f(k['wr'])[o],gl=f(k['gl'])[o],g1=f(k['g1'])[o]);
    if k['has']:r.update(has=False,hold=max(12,int(hd)))
    return r
if __name__=='__main__':
    rng=np.random.default_rng(1);X={}
    for n,k in PK.items():
        r,J,F,ep=run(k);g=~np.isnan(r)&(J>0);hd=(J-F)[g].mean() if g.any() else 100;fk=np.concatenate([(lambda x:x[~np.isnan(x)])(run(fake(k,hd,rng))[0]) for _ in range(4)]);X[n]=dict(r=r[g],pips=(r*AT5[k['q'],k['p']]/PIP[k['p']])[g],wk=lv.wkid[F[g]],n=len(r),fake=fk,days=hd/272,F=F[g],J=J[g],p=k['p'][g],d=k['d'][g],e=ep[g])
    pd.to_pickle(X,S+'/packs.pkl');print(YEAR,len(X),sum(len(v['r']) for v in X.values()))

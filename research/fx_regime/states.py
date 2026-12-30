"""A reason as a STATE: +1/-1/0 at every bar close. In when state i switches on, out when state j stops agreeing. Diagonal i=j is entry and exit as one judgement; everything else is an exit borrowed from another reason.
Only a 3-day-range safety line and 10 days besides. Net of spread, slippage, true swap, in average day ranges. [n] = user's second list, own = not on it."""
import sys;from bk import *;import lf27
mins=int(sys.argv[1]);b=Bars(mins);c,h,l,o,A=b.c,b.h,b.l,b.o,b.A;w=np.where;em=lambda x,k:D_(x).ewm(span=k,adjust=False,min_periods=min(k,60)).mean().to_numpy();rm=lambda x,k:D_(x).rolling(k,min_periods=max(2,k//3)).mean().to_numpy();rs_=lambda x,k:D_(x).rolling(k,min_periods=max(2,k//3)).std().to_numpy();sg=lambda x:np.sign(np.nan_to_num(x))
def osc(u,d,k=14):u,d=[D_(np.nan_to_num(x)).ewm(alpha=1/k,adjust=False,min_periods=k).mean().to_numpy() for x in(u,d)];return u/(u+d+1e-15)-.5
def keep(on,off):
    "state that starts at `on` (+1/-1) and lives until `off` (bool matrices for long, short)"
    r=np.zeros(on.shape,int);p=np.zeros(28,int)
    for t in range(len(on)):p=w((p>0)&off[0][t]|(p<0)&off[1][t],0,p);p=w(on[t]!=0,on[t],p).astype(int);r[t]=p
    return r
dt=day(b);ch=c-sh(c,1);tp=(h+l+c)/3;mf=tp*b.v;md=(h+l)/2;ao=rm(md,5)-rm(md,34);ac=ao-rm(ao,5);e7,e20=em(c,7),em(c,20);e200=em(c,200);bb,bs=rm(c,20),rs_(c,20);rg=h-l;pc=(c-l)/(rg+1e-12);H20,L20=sh(D_(h).rolling(20,min_periods=8).max().to_numpy(),1),sh(D_(l).rolling(20,min_periods=8).min().to_numpy(),1);atr_=rm(rg,14)
v8=cur(np.log(c));per=1440//mins
def stg(k):
    m=v8-sh(v8,k);z=m/(D_(m).rolling(20*per,min_periods=4*per).std().to_numpy()+1e-12);return z
z1,z5=stg(per),stg(5*per);both=lambda z,q:w((z[:,B1]>q)&(z[:,B2]<-q),1,w((z[:,B1]<-q)&(z[:,B2]>q),-1,0))
dk=np.searchsorted(lf27.L.index,pd.DatetimeIndex(lv.ud),side='left')-1;daily=lambda x:(lambda y:(y[:,B1]-y[:,B2]))(x.ffill(limit=5).fillna(0).to_numpy()[dk][b.d])
def far(x,on):x=np.nan_to_num(x);return keep(w(x>on,-1,w(x<-on,1,0)),(x>=0,x<=0))        # stretched -> bet on return, over when back at the middle
ww=np.unique(lv.wkid[D0],return_inverse=True)[1][b.d];vw=(D_(tp*b.v).rolling(5*per,min_periods=per).sum()/D_(b.v).rolling(5*per,min_periods=per).sum()).to_numpy();er=(c-sh(c,20))/(D_(np.abs(ch)).rolling(20,min_periods=8).sum().to_numpy()+1e-12)
Z={'day candle direction [1]':sg((dt['C1']-dt['O1']))*(sg(dt['C1']-dt['O1'])==sg(c-dt['O0'])),'EMA7 over EMA20 [2]':sg(e7-e20),'RSI over 50 [3]':w(np.abs(osc(np.maximum(ch,0),np.maximum(-ch,0)))>0,sg(osc(np.maximum(ch,0),np.maximum(-ch,0))),0),'MFI over 50 [4]':sg(osc(w(tp>sh(tp,1),mf,0),w(tp<sh(tp,1),mf,0))),'price over EMA20 [5]':sg(c-e20),
'strong close until opposite one [6]':keep(w((pc>.75)&(rg>atr_),1,w((pc<.25)&(rg>atr_),-1,0)),(pc<.25,pc>.75)),'move with growing volume [7]':sg(c-o)*(b.v>sh(b.v,1))*(np.abs(c-o)>.3*atr_),'huge extension comes back [8]':far((c-e20)/(5*atr_+1e-12)*2.,1.),'pullback into 7-20 zone, trend alive [9]':keep(w((e7>e20)&(sh(e7,5)>sh(e20,5))&(l<=e7)&(c>e20)&(c>o),1,w((e7<e20)&(sh(e7,5)<sh(e20,5))&(h>=e7)&(c<e20)&(c<o),-1,0)),(c<e20,c>e20)),
'AO and AC same colour [10]':w((ao>sh(ao,1))&(ac>sh(ac,1)),1,w((ao<sh(ao,1))&(ac<sh(ac,1)),-1,0)),'opening range of the week broken [31]':(lambda H_,L_,ok:keep(w(ok&(c>H_),1,w(ok&(c<L_),-1,0)),(~ok|(c<L_),~ok|(c>H_))))(*[D_(w((b.dow==0)[:,None],x,np.nan)).groupby(ww).transform(f).to_numpy() for x,f in((h,'max'),(l,'min'))],(b.dow>0)[:,None]&np.ones((1,28),bool)),
'EMA34 over EMA89 [33]':sg(em(c,34)-em(c,89)),'back to EMA200 [21]':far((c-e200)/(rs_(c-e200,200)+1e-12),2.),'back to middle band [22]':far((c-bb)/(bs+1e-12),2.),'20-bar range broken until middle [18]':keep(w(c>H20,1,w(c<L20,-1,0)),(c<(H20+L20)/2,c>(H20+L20)/2)),
'one currency strong, other weak, day (own)':both(z1,.5),'one currency strong, other weak, week (own)':both(z5,.5),'week strong but day pulled back (own)':w((z5[:,B1]-z5[:,B2]>1.5)&(z1[:,B1]-z1[:,B2]<0),1,w((z5[:,B1]-z5[:,B2]<-1.5)&(z1[:,B1]-z1[:,B2]>0),-1,0)),'over 5-day volume price (own)':sg(c-vw)*(np.abs(c-vw)>.2*A),'straight path (own)':w(np.abs(er)>.4,sg(er),0),
'choppy: return to 5-day volume price (own)':far((c-vw)/(A+1e-12)*(np.abs(er)<.3),.8),'yields moved, price not (own)':w(sg(daily(lf27.z0(lf27.dy(lf27.yy,20))))==-sg(daily(lf27.m(20))),sg(daily(lf27.z0(lf27.dy(lf27.yy,20)))),0),'yields and price agree (own)':w(sg(daily(lf27.z0(lf27.dy(lf27.yy,20))))==sg(daily(lf27.m(20))),sg(daily(lf27.m(20))),0),
'month stretch comes back (own)':far(daily(lf27.m(20)),1.5),'carry with fear falling (own)':w(daily(pd.DataFrame({k:lf27.vz for k in lf27.C8}).mul([1]+[0]*7))[:,[0]]*0+np.nan_to_num(lf27.vz.reindex(lf27.L.index).ffill().to_numpy()[dk][b.d])[:,None]<0,sg(daily(lf27.R3)),0),'fear rising: havens (own)':w(np.nan_to_num(lf27.vz.to_numpy()[dk][b.d])[:,None]>.05,sg(daily(lf27.beta*-1.)),0),
'quiet range edges fade (own)':keep(w((rg.shape[0]>0)&((H20-L20)<1.*A)&(h>=H20)&(c<H20),-1,w(((H20-L20)<1.*A)&(l<=L20)&(c>L20),1,0)),(c>(H20+L20)/2,c<(H20+L20)/2))}
NM_=list(Z);SX=np.stack([np.nan_to_num(np.asarray(Z[k],float)).astype(np.int8) for k in NM_]);K=len(NM_);nb=np.add.reduceat(NT,b.st).astype(float);OB=M.o[b.st];bad=lv.bad[b.st]
@njit(cache=True)
def mat(SX,O,h,l,A,nb,sp,sl,RD,mk,d_,bad,cheap,maxb,wk,nw,mode,seed):
    K,T,P=SX.shape;np.random.seed(seed);Mn=np.zeros((K,K));Cn=np.zeros(K);W=np.zeros((K,K,nw));Hd=np.zeros((K,K));Wi=np.zeros((K,K));ex=np.full((K,),-1)
    for i in range(K):
        for p in range(P):
            if not cheap[p]:continue
            for t in range(10,T-maxb-3):
                s=SX[i,t,p]
                if s==0 or SX[i,t-1,p]==s or bad[t+1] or np.isnan(A[t+1,p]):continue
                D=s if mode==0 else (1 if np.random.random()<.5 else -1);a=A[t+1,p];off=0. if D>0 else sp[p];e=O[t+1,p]+(sp[p] if D>0 else 0.)+D*sl[p];st=e-D*3*a;Cn[i]+=1;ex[:]=-1;left=K;ac=0.
                al=np.zeros(K,np.bool_)
                for j in range(K):al[j]=SX[j,t,p]==s
                for u in range(t+1,min(t+1+maxb,T-1)):
                    if u>t+1 and nb[u]>0:ac-=nb[u]*(mk-D*RD[d_[u],p])/365*e/a
                    hit=D*((l[u,p] if D>0 else h[u,p])+off-st)<=0;last=u==min(t+1+maxb,T-1)-1;x=D*(O[u+1,p]+off-D*sl[p]-e)/a+ac
                    if hit:x=min(-3.,D*(O[u,p]+off-e)/a)+ac
                    for j in range(K):
                        if ex[j]>=0:continue
                        v=SX[j,u,p]
                        if v==s:al[j]=True
                        if hit or last or v==-s or (al[j] and v!=s):ex[j]=u;left-=1;Mn[i,j]+=x;W[i,j,wk[t]]+=x;Hd[i,j]+=u-t;Wi[i,j]+=x>0
                    if left==0:break
    return Mn,Cn,W,Hd,Wi
if __name__=='__main__':
    wk=np.unique(lv.wkid[b.st],return_inverse=True)[1];r={}
    for mode in(0,1):
        m,n,W,H,Q=mat(SX,OB,h,l,A,nb,M.sp,M.sl,RD,MK,b.d,bad,costA<.12,10*per,wk,wk.max()+1,mode,3);r[mode]=(m/n[:,None],n,W,H/n[:,None]/per,Q/n[:,None])
    pd.to_pickle((NM_,r),f'{S}/states{mins}.pkl');m,n,W,H,Q=r[0];g=m-m.mean(1,keepdims=True)-m.mean(0,keepdims=True)+m.mean();print(YEAR,mins,'entries/mo',int(n.sum()/NMO),'all cells',m.mean().round(3),'coin side',r[1][0].mean().round(3),'diagonal',np.diag(m).mean().round(3),'extra of diagonal after entry and exit averages',np.diag(g).mean().round(4),flush=True)

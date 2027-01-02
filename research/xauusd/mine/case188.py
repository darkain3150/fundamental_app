"""188巡目: 渡されたトレード案16件を、出典の初期設定のまま測る(式は自分で書き直した。出典名は ../TICK_RESULTS.md)。使い方: case188.py look(先読みと照合) / case188.py / case188.py fx 案番号…"""
import sys,os,glob,numpy as np,pandas as pd
from numba import njit
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../../fx'];import mtf182 as m
from zlag186 import ema,rma
MIN=60000;nan=np.nan
@njit(cache=True)
def eng(o,h,l,c,N,kc,fin,fs,di,halt,force,e,C,sg,sd,g,q,xb,xs,tm,mA,A,tl,ts,t0,be,step,fr,mb,cd,rev,sess,mx,gap,pl,pend,ia,ib,y):
    """建てる足の単位で1本ずつ進め、足の終わり e[p] で合図を見る。tm: 0=追わない 1=最も進んだ値-mA×A 2=線 tl/ts 3=毎足 終値-A・+3A へ引き直す。戻り: 取引, 停止で見送り, 建てた数"""
    R=[];p=0;pos=0;po=0;pc=False;PL=PS=nan;PT=[0,0];S=e0=u=r=qt=risk=ext=pv=0.;T=np.zeros(3);hit=0;ei=sb=0;lx=-10**9;ls=-10**9;cs=-10**9;nc=0;bl=0;no=0;n=len(c);why=0
    while p<len(e) and e[p]<0: p+=1
    for i in range(n):
        if pos!=0 and i>ei: a=(fin[i-1] if pos==1 else fs[i-1])*u*qt;y[di[i]]-=a;r-=a
        if pos!=0 and (pc or force[i]):
            v=(o[i]-pv)*pos*u*qt-kc[i]*qt;y[di[i]]+=v;r+=v;R.append((pos,ei,i,e0,o[i],risk,2 if pc else 5,r));pos=0;lx=p
        pc=False;s=0;f0=0.
        if po!=0:
            if pos==0:
                if halt[i] or force[i]: bl+=1
                else: s=po;f0=o[i]
            po=0
        if pend and pos==0:
            a=PL==PL and h[i]>=PL;b=PS==PS and l[i]<=PS
            if a and b:
                if abs(o[i]-PL)<=abs(o[i]-PS): b=False
                else: a=False
            if a or b:
                if halt[i] or force[i]: bl+=1
                elif a: s=1;f0=max(o[i],PL);sb=PT[0]
                else: s=-1;f0=min(o[i],PS);sb=PT[1]
                PL=PS=nan
        if s!=0:
            pos=s;e0=f0;ei=i;u=1/N[i] if N[i]>0 else 0.;no+=1;hit=0;qt=1.;r=-kc[i];y[di[i]]-=kc[i];pv=e0;ext=e0;rf=e0 if pend else C[sb];risk=sd[sb];S=rf-s*risk
            if fr: risk=max((e0-S)*s,1e-9);rf=e0
            for k in range(3): T[k]=rf+s*(g[sb,k]*(risk/sd[sb] if fr else 1.))
        if pos!=0:
            d=pos;ad=l[i] if d==1 else h[i];fv=h[i] if d==1 else l[i];x=0.;w=0
            if (ad-S)*d<=0: x=S if (o[i]-S)*d>0 or (pend and i==ei) else o[i];w=1
            else:
                while hit<3 and q[hit]>0 and (fv-T[hit])*d>=0:
                    z=min(q[hit],qt);X=T[hit] if (o[i]-T[hit])*d<0 else o[i]
                    if hit==2 or q[hit+1]==0:
                        if q.sum()>.999: z=qt
                    v=(X-pv)*d*u*z-kc[i]*z;y[di[i]]+=v;r+=v;qt-=z;hit+=1
                    if qt<1e-9: x=X;w=3;break
            if w==1: v=(x-pv)*d*u*qt-kc[i]*qt;y[di[i]]+=v;r+=v
            if w: R.append((pos,ei,i,e0,x,risk,w,r));pos=0;lx=p
            else:
                v=(c[i]-pv)*d*u*qt;y[di[i]]+=v;r+=v;pv=c[i];ext=max(ext,h[i]) if d==1 else min(ext,l[i])
                if ia>0 and (ext-e0)*d>=ia*risk: z=ext-d*ib*risk;S=max(S,z) if d==1 else min(S,z)
        if p<len(e) and e[p]==i:
            if pos!=0:
                d=pos;z=nan
                if hit>=1 and be: S=max(S,e0) if d==1 else min(S,e0)
                if hit>=2 and step: S=max(S,T[0]) if d==1 else min(S,T[0])
                if tm==3: S=c[i]-d*A[p];T[0]=c[i]+d*3*A[p]
                elif tm==1 and hit>=t0: z=ext-d*mA*A[p]
                elif tm==2 and hit>=t0: z=tl[p] if d==1 else ts[p]
                if z==z: S=max(S,z) if d==1 else min(S,z)
                if (d==1 and xb[p]) or (d==-1 and xs[p]) or (mb>0 and p-ls>=mb): pc=True
                if rev and sg[p]==-d and sd[p]>0: pc=True;po=sg[p];sb=p;ls=p
            elif sg[p]!=0 and sd[p]>0:
                if sess[p]!=cs: cs=sess[p];nc=0
                if p-lx>=cd and nc<mx and p-ls>=gap:
                    if pend:
                        if sg[p]==1: PL=pl[p];PT[0]=p
                        else: PS=pl[p];PT[1]=p
                    else: po=sg[p];sb=p;ls=p;nc+=1
            p+=1
    if pos!=0: v=-kc[n-1]*qt;y[di[n-1]]+=v;r+=v;R.append((pos,ei,n-1,e0,c[n-1],risk,4,r))
    return R,bl,no
# ---- 指標
sma=lambda x,n:pd.Series(x).rolling(n).mean().values
std=lambda x,n:pd.Series(x).rolling(n).std(ddof=0).values
mx_=lambda x,n:pd.Series(x).rolling(n).max().values
mn_=lambda x,n:pd.Series(x).rolling(n).min().values
def lag(x,k=1): x=np.asarray(x);o=np.empty(len(x),x.dtype if x.dtype!=bool else bool);o[:k]=False if x.dtype==bool else (0 if x.dtype.kind=='i' else nan);o[k:]=x[:-k];return o
def tr_(h,l,c): p=np.r_[c[0],c[:-1]];return np.maximum(h-l,np.maximum(np.abs(h-p),np.abs(l-p)))
atr_=lambda h,l,c,n:rma(tr_(h,l,c),n)
def rsi_(c,n): d=np.r_[0,np.diff(c)];a,b=rma(np.maximum(d,0),n),rma(np.maximum(-d,0),n);return np.where(b==0,100.,100-100/(1+a/np.where(b==0,1,b)))
def conv(x,w):
    """w[0]=今の足の重み"""
    o=np.full(len(x),nan);w=w/w.sum();k=len(w);b=~np.isfinite(x);z=np.where(b,0,x);o[k-1:]=np.convolve(z,w,'valid');bad=np.convolve(b.astype(float),np.ones(k),'valid')>.5;o[k-1:][bad]=nan;return o
wma=lambda x,n:conv(x,np.arange(n,0,-1.))
hma=lambda x,n:wma(2*wma(x,n//2)-wma(x,n),int(n**.5))
def linreg(x,n): a=sma(x,n);b=wma(x,n);return 3*b-2*a          # 最小二乗の線の最後の値 = 3×加重平均 - 2×単純平均
def piv(x,w,s):
    """左右 w 本の折り返し。確定した足に値を置く(s=1 高値、-1 安値)"""
    z=pd.Series(x*s);a=z.rolling(w).max().values;n=len(x);o=np.full(n,nan);i=np.arange(w,n-w);ok=(z.values[i]>a[i-1])&(z.values[i]>=a[i+w]);o[i[ok]+w]=x[i[ok]];return o
ff=lambda x:pd.Series(x).ffill().values
up_=lambda a,b:(a>b)&(lag(np.asarray(a,float))<=lag(np.asarray(b,float)+np.zeros(len(a))))
@njit(cache=True)
def st13(bs,bw,c):
    n=len(c);D=np.ones(n,np.int64);S=np.full(n,nan);U=bs+bw;L=bs-bw;f=False
    for i in range(n):
        if U[i]!=U[i]: continue
        if f:
            pu,pl=U[i-1],L[i-1];L[i]=L[i] if (L[i]>pl or c[i-1]<pl) else pl;U[i]=U[i] if (U[i]<pu or c[i-1]>pu) else pu
            D[i]=(-1 if c[i]>U[i] else 1) if S[i-1]==pu else (1 if c[i]<L[i] else -1)
        S[i]=L[i] if D[i]==-1 else U[i];f=True
    return S,-D
@njit(cache=True)
def st6(hl,c,a,k):
    n=len(c);o=np.full(n,nan);D=np.ones(n,np.int64);tu=td=nan;d=1
    for i in range(n):
        if a[i]==a[i]:
            u=hl[i]-k*a[i];q=hl[i]+k*a[i]
            if tu==tu:
                if c[i-1]>tu: u=max(u,tu)
                if c[i-1]<td: q=min(q,td)
                if c[i]>td: d=1
                elif c[i]<tu: d=-1
            tu,td=u,q;o[i]=tu if d==1 else td
        D[i]=d
    return o,D
@njit(cache=True)
def poc6(h,l,n,R):
    m_=len(h);P=np.full(m_,nan)
    for i in range(n-1,m_):
        hi=h[i-n+1:i+1].max();lo=l[i-n+1:i+1].min();z=(hi-lo)/R
        if z<=0: continue
        D=np.zeros(R+1)
        for k in range(i-n+1,i+1): a=max(0,min(R-1,int(np.floor((l[k]-lo)/z))));b=max(0,min(R-1,int(np.floor((h[k]-lo)/z))));v=1/(b-a+1);D[a]+=v;D[b+1]-=v
        s=0.;B=-1.;j=0
        for r in range(R):
            s+=D[r]
            if max(s,0.)>B+1e-12: B=max(s,0.);j=r
        P[i]=lo+(j+.5)*z
    return P
@njit(cache=True)
def hold(a,b):
    o=np.zeros(len(a),np.int64);s=0
    for i in range(len(a)):
        if s!=1 and a[i]: s=1
        elif s!=-1 and b[i]: s=-1
        o[i]=s
    return o
@njit(cache=True)
def k8(c,h,l,a,wr):
    n=len(c);sg=np.zeros(n,np.int64);X=np.full(n,nan);TR=np.zeros(n,np.int64);LT=np.full(n,nan);LS=np.full(n,nan);est=c[0];vS=max((c[0]*.01)**2,1e-12);mR=vS;eV=vS;qR=(2/11)**2;pQ=vS*qR;mS=0.;tr=0;rT=rB=nan;arm=0;ex=nan;ls=-10000;al=2/21
    for i in range(n):
        pr=est;pV=eV+pQ;su=c[i]-pr;ce=su-mS;raw=i>0 and ce*ce/max(vS,1e-20)>2.05**2;mS=(1-al)*mS+al*su;vS=(1-al)*vS+al*ce*ce;mR=.05*ce*ce+mR if raw else .1*vS+.9*mR;K=pV/(pV+mR);est=pr+K*su;eV=(1-K)*pV;pQ=vS*qR
        if raw and i>30: ls=i
        if a[i]!=a[i]: continue
        b=.5*a[i];ot=tr
        if rT!=rT: rT=est;rB=est-b;tr=1
        elif tr>=0:
            if est>rT+b: k=int(np.floor((est-rT)/b));rB=rT+(k-1)*b;rT+=k*b;tr=1
            elif est<rB-2*b: k=int(np.floor((rB-est)/b));rT=rB;rB-=k*b;tr=-1
        else:
            if est<rB-b: k=int(np.floor((rB-est)/b));rT=rB-(k-1)*b;rB-=k*b
            elif est>rT+2*b: k=int(np.floor((est-rT)/b));rB=rT;rT+=k*b;tr=1
        TR[i]=tr;LT[i]=rB-b;LS[i]=rT+b
        if tr!=ot: arm=0
        if tr==1 and wr[i]<=-65: ex=l[i] if arm!=1 else ex;arm=1
        if tr==-1 and wr[i]>=-35: ex=h[i] if arm!=-1 else ex;arm=-1
        if arm==1: ex=min(ex,l[i])
        if arm==-1: ex=max(ex,h[i])
        if i>60:
            L=arm==1 and wr[i]>-55 and wr[i-1]<=-55;Z=arm==-1 and wr[i]<-45 and wr[i-1]>=-45
            if (L or Z) and i-ls>=3: sg[i]=1 if L else -1;X[i]=ex
            if L or Z: arm=0
    return sg,X,TR,LT,LS
@njit(cache=True)
def k12(c,h,l,sq,tide):
    n=len(c);o=np.zeros(n,np.int64);E=np.full(n,nan);live=False;cb=ca=0;H_=L_=0.
    for i in range(1,n):
        if live:
            ar=cb>=3;b=1 if ar and c[i]>H_ else -1 if ar and c[i]<L_ else 0
            if b!=0 and tide[i]==b: o[i]=b;E[i]=L_ if b==1 else H_;live=False
            elif sq[i]: H_=max(H_,h[i]);L_=min(L_,l[i]);cb+=1;ca=0
            elif not ar: live=False
            else:
                ca+=1
                if ca>15: live=False
        elif sq[i] and not sq[i-1]: live=True;H_=h[i];L_=l[i];cb=1;ca=0
    return o,E
@njit(cache=True)
def k15(o,h,l,c,a,ph,pl):
    n=len(c);sg=np.zeros(n,np.int64);sd=np.full(n,nan);tp=np.full(n,nan);up=False;hp=lp=nan;dm=[0.];dm.pop();sp=[0.];sp.pop();bb=sb=-10**9;bl=sh=bv=sv=0.
    for i in range(1,n):
        if ph[i]==ph[i]: hp=ph[i]
        if pl[i]==pl[i]: lp=pl[i]
        if hp==hp and c[i]>hp and c[i-1]<=hp: up=True;hp=nan
        if lp==lp and c[i]<lp and c[i-1]>=lp: up=False;lp=nan
        if a[i]!=a[i]: continue
        z=.25*a[i]
        for s in range(2):
            v=ph[i] if s==0 else pl[i];Q=sp if s==0 else dm
            if v==v:
                mg=False
                for k in range(len(Q)):
                    if abs(Q[k]-v)<=.3*a[i]: Q[k]=(Q[k]+v)/2;mg=True;break
                if not mg:
                    Q.append(v)
                    while len(Q)>5: Q.pop(0)
        for k in range(len(dm)-1,-1,-1):
            if l[i]<dm[k]-z:
                if i-bb>6: bb=i;bl=l[i];bv=dm[k]+z
                else: bl=min(bl,l[i])
                dm.pop(k)
        for k in range(len(sp)-1,-1,-1):
            if h[i]>sp[k]+z:
                if i-sb>6: sb=i;sh=h[i];sv=sp[k]-z
                else: sh=max(sh,h[i])
                sp.pop(k)
        if i<45: continue
        rl=l[i-40:i].min();rh=h[i-40:i].max()
        if l[i]<rl and c[i]>rl:
            if i-bb>6: bb=i;bl=l[i];bv=rl
            else: bl=min(bl,l[i])
        if h[i]>rh and c[i]<rh:
            if i-sb>6: sb=i;sh=h[i];sv=rh
            else: sh=max(sh,h[i])
        if 0<i-bb<=6: bl=min(bl,l[i])
        if 0<i-sb<=6: sh=max(sh,h[i])
        L=i-bb<=6 and c[i]>bv and c[i]>o[i] and up;S=i-sb<=6 and c[i]<sv and c[i]<o[i] and not up and not L
        if L or S:
            d=1 if L else -1;R=max(.4*a[i],min(2.5*a[i],(c[i]-((bl if L else sh)-d*.15*a[i]))*d));B=1e18
            for v in (sp if L else dm):
                x=(v-d*z-c[i])*d
                if x>=1.2*R: B=min(B,x)
            sg[i]=d;sd[i]=R;tp[i]=2*R if B>1e17 else min(B-.1*a[i],5*R)
            if L: bb=-10**9
            else: sb=-10**9
    return sg,sd,tp
@njit(cache=True)
def k16(h,l,c,a,wk):
    n=len(c);VH=np.full(n,nan);VL=np.full(n,nan);F=np.full(n,nan);TR=np.zeros(n,np.int64);s0=0;vh=vl=nan
    for i in range(n):
        if i and wk[i]!=wk[i-1]:
            hi=h[s0:i].max();lo=l[s0:i].min()
            if hi>lo:
                rs=(hi-lo)/48;t=np.zeros(48)
                for k in range(s0,i):
                    r0=max(0,min(47,int((l[k]-lo)/rs)));r1=max(r0,min(47,int((h[k]-lo)/rs)))
                    if h[k]>l[k]:
                        for r in range(r0,r1+1):
                            ov=min(h[k],lo+(r+1)*rs)-max(l[k],lo+r*rs)
                            if ov>0: t[r]+=ov/(h[k]-l[k])
                    else: t[r0]+=1
                j=int(np.argmax(t));A_=B_=j;ac=t[j];tot=t.sum()
                while ac<tot*.7 and (A_>0 or B_<47):
                    uu=t[B_+1] if B_<47 else -1.;dd=t[A_-1] if A_>0 else -1.
                    if uu>=dd: B_+=1;ac+=uu
                    else: A_-=1;ac+=dd
                vh=lo+(B_+1)*rs;vl=lo+A_*rs
            s0=i
        VH[i]=vh;VL[i]=vl
    t=0;pk=tg=nan
    for i in range(n):
        s=1.5*a[i]
        if s!=s: continue
        p1=c[i-1];p2=c[i-2];rf=max(min(c[i],p1),min(max(c[i],p1),p2));w=v=0.
        for k in range(min(40,i+1)): q=np.exp(-.5*k*k/100)*np.exp(-.5*((c[i-k]-rf)/s)**2);w+=q;v+=q*c[i-k]
        f=v/w
        if t==0:
            pk=f if pk!=pk else max(pk,f);tg=f if tg!=tg else min(tg,f)
            if f>=tg+s: t=1;pk=f
            elif f<=pk-s: t=-1;tg=f
        elif t==1:
            pk=max(pk,f)
            if f<=pk-s: t=-1;tg=f
        else:
            tg=min(tg,f)
            if f>=tg+s: t=1;pk=f
        TR[i]=t
    return VH,VL,TR
@njit(cache=True)
def k7(o,h,l,c,ME,MD,MH,ML):
    """ME: 掃きの足が終わった1分足の番号(昇順)、MD=向き、MH・ML=その高安"""
    n=len(c);sg=np.zeros(n,np.int64);sd=np.full(n,nan);d=0;b0=0;hi=lo=0.;q=0;ro=go=nan;sH=[0.];sH.pop();sL=[0.];sL.pop();bH=[0];bH.pop();bL=[0];bL.pop()
    for i in range(4,n):
        x=h[i-2]
        if x>h[i-1] and x>h[i] and x>=h[i-3] and x>=h[i-4]: sH.append(x);bH.append(i-2)
        x=l[i-2]
        if x<l[i-1] and x<l[i] and x<=l[i-3] and x<=l[i-4]: sL.append(x);bL.append(i-2)
        if c[i]<o[i] and not c[i-1]<o[i-1]: ro=o[i]
        if c[i]>o[i] and not c[i-1]>o[i-1]: go=o[i]
        bu=ro==ro and c[i]>ro;bd=go==go and c[i]<go
        if bu: ro=nan
        if bd: go=nan
        while q<len(ME) and ME[q]<=i:
            if ME[q]==i: d=MD[q];b0=i;hi=MH[q];lo=ML[q]
            q+=1
        if d!=0 and i>b0:
            if i-b0>60 or (d==-1 and h[i]>hi) or (d==1 and l[i]<lo): d=0
        if d!=0 and i>b0 and ((d==1 and bu) or (d==-1 and bd)):
            P,B=(sL,bL) if d==1 else (sH,bH);z=nan
            for k in range(len(P)-1,max(-1,len(P)-62),-1):
                if i-B[k]>60: break
                if (c[i]-P[k])*d>0: z=P[k];break
            if z!=z: z=l[max(0,i-59):i+1].min() if d==1 else h[max(0,i-59):i+1].max()
            R=(c[i]-(z-d*.1))*d
            if R>=.4 and lo<=c[i]<=hi: sg[i]=d;sd[i]=R;d=0
    return sg,sd
def manip(D,tk):
    """15・30・60・240分の掃きの足のうち、同じ向きの FVG に届いたもの"""
    G=[];M=[]
    for k,T in enumerate(D):
        o,h,l,c=(T[q].values for q in'ohlc');s,e=T.s.values,T.e.values;n=len(T);g=[]
        for i in range(2,n):
            if l[i]>h[i-2]: g.append((i,1,l[i],h[i-2]))
            elif h[i]<l[i-2]: g.append((i,-1,l[i-2],h[i]))
        for i,d,t,b in g:
            z=np.flatnonzero((c[i+1:i+3001]<b) if d==1 else (c[i+1:i+3001]>t));inv=e[i+1+z[0]] if len(z) else 10**9;G.append((e[i],inv,d,t,b))
        for i in range(1,n):
            bt,bb=max(o[i-1],c[i-1]),min(o[i-1],c[i-1]);bu=l[i]<l[i-1] and l[i-1]-l[i]>=tk and c[i]>bt and c[i]>o[i];bd=h[i]>h[i-1] and h[i]-h[i-1]>=tk and c[i]<bb and c[i]<o[i]
            if bu or bd: M.append((e[i],k,1 if bu and not bd else -1,h[i],l[i],s[i],(h[i] if bd else min(o[i],c[i])),(max(o[i],c[i]) if bd else l[i])))
    G=np.array(sorted(G));M.sort();keep=[];a=G[:,0]
    for x in M:
        j=np.searchsorted(a,x[5]-1,'right');w=G[max(0,j-600):j];ok=(w[:,2]==x[2])&(w[:,1]>=x[5])&(w[:,3]>=x[7])&(w[:,4]<=x[6])
        if ok.any(): keep.append(x)
    return keep
CASES={1:(60,30),2:(5,),3:(60,240),4:(1,),5:(1440,),6:(60,240),7:(1,),8:(60,240),9:(5,),10:(1440,),11:(1440,),12:(60,240),13:(60,240),14:(5,),15:(60,240),16:(60,240)}
def one_min(S,d):
    o,Y=dict(A=('old05/',range(2005,2015)),B=('old/',range(2015,2022)))[S];f=m.M+f'm1_{S}.pkl'
    if not os.path.exists(f):
        r=lambda s:pd.concat([pd.read_csv(q) for y in Y for q in sorted(glob.glob(m.R+o+f'x{y}?{s}.csv'))]).drop_duplicates('timestamp').set_index('timestamp').sort_index();b,a=r('b'),r('a');i=b.index.intersection(a.index);z=(b.loc[i]+a.loc[i])/2;z.columns=list('ohlc')[:len(z.columns)];z['ms']=z.index;z.reset_index(drop=True).to_pickle(f)
    z=pd.read_pickle(f);j=np.searchsorted(d.ms.values//300000,z.ms.values//300000);k=(j<len(d));k[k]&=(d.ms.values[j[k]]//300000==z.ms.values[k]//300000);z=z[k].reset_index(drop=True);j=j[k];z['N']=d.N.values[j];z['st']=d.st.values[j];last=np.r_[j[1:]!=j[:-1],True];z['fin']=np.where(last,d.fin.values[j],0.);return z
def ny(ms): u=pd.DatetimeIndex(pd.to_datetime(ms,unit='ms',utc=True)).tz_convert('America/New_York');return u.hour.values*60+u.minute.values,u.dayofweek.values,(u.tz_localize(None).normalize().values.astype('datetime64[D]')).astype(int)
class Base:
    def __init__(s,S,d,g,tk=.1,px=1.):
        s.d=d;s.g=g;s.tk=tk;s.px=px;ms=d.ms.values;s.ms=ms;s.a=[d[x].values.astype(float) for x in'ohlc'];s.N=d.N.values.astype(float);s.kc=d['kc'].values.astype(float) if 'kc' in d else np.full(len(d),.0086);s.fin=d.fin.values.astype(float);s.fs=d['fs'].values.astype(float) if 'fs' in d else np.zeros(len(d));s.halt=d.st.values.astype(bool)|~(s.N>0);day=ms//86400000;s.ud=np.unique(g.day);s.di=np.minimum(np.searchsorted(s.ud,day),len(s.ud)-1);s.lo,s.hi=g.ms[0],pd.Timestamp(os.environ.get('XAU_END','2021-07-01')).value//10**6 if S=='B' else g.ms[-1];s.nm,s.nw,s.nd=ny(ms);s.T={}
    def tf(s,n):
        if n not in s.T: s.T[n]=m.tf(s.d,n)
        return s.T[n]
    def asof(s,e,T,v): return m.asof(T.k.values,np.asarray(v,float),len(s.ms))[e]
def sig(B,k,n):
    """案 k の n 分足の合図と出口。戻り: dict"""
    T,sv=B.tf(n);o,h,l,c=(T[x].values.astype(float) for x in'ohlc');s,e=T.s.values,T.e.values;L=len(T);a=atr_(h,l,c,14);R=dict(e=e,c=c,sv=sv[s]);z=lambda *v:R.update(dict(zip(('sg','sd'),v)));p1=lag;ms0=B.ms[s];nm,nw,nd=B.nm,B.nw,B.nd;F=np.zeros(len(B.ms),bool);d_=lambda x,y:np.where(x,1,0)-np.where(y&~x,1,0)
    if k==1 and n==60:
        u=ms0//86400000;q=pd.DataFrame(dict(u=u,o=o,h=h,l=l)).groupby('u').agg(o=('o','first'),h=('h','max'),l=('l','min'));w=(q.h-q.l).shift();O=q.o.reindex(u).values;W=w.reindex(u).values;hr=ms0//3600000%24;fr=(nw[s]==4)&(nm[s]>=16*60);ok=(hr<23)&~fr
        z(d_(ok&(c>O+.6*W),ok&(c<O-.6*W)),np.abs(c-O));R.update(sess=u,mx=1,xb=hr==23,xs=hr==23);F=(nw==4)&(nm>=16*60+45)
    elif k==1:
        ok=(nm[s]==120)&(h-l>=.5*a)&(h-l>=.75*B.px)&(np.abs(c-o)>=.65*(h-l));z(d_(ok&(c>o),ok&(c<o)),h-l);R.update(g=[2],q=[1]);F=(nm>=15*60+45)&(nm<18*60)
    elif k==2:
        T15,_=B.tf(15);E=B.asof(e,T15,ema(T15.c.values,36));U,D=E*1.00175,E*.99825;H1,_=B.tf(60);E1=B.asof(e,H1,ema(H1.c.values,55));e21=ema(c,21);r=rsi_(c,14);pc=p1(c);po=p1(o);ph,pl=p1(h),p1(l);al=hold((pc>U)&(c>U),(pc<D)&(c<D))
        bd=np.abs(c-o);lo_,hi_=c*.00098,c*.0055;inr=(bd>=lo_)&(bd<=hi_);pr=lo_*.6;tol=.25*B.px;bu=((pc<po)|((po<pc)&(pc-po<=pr)))&(c>o)&(o<=pc+tol)&(c>np.where(pc<po,po,ph))&inr;be=((pc>po)|((po>pc)&(po-pc<=pr)))&(c<o)&(o>=pc-tol)&(c<np.where(pc>po,po,pl))&inr
        rg=ph-pl;pb=np.abs(pc-po);uw=ph-np.maximum(po,pc);lw=np.minimum(po,pc)-pl;lg=np.maximum(uw,lw);pin=(rg>=lo_*.7)&(rg>0)&(pb<=.2*rg)&(lg>=.7*rg)&(lg>=3*pb);in2=(bd>=lo_*.7)&(bd<=hi_);PB=pin&(lw>uw)&(p1(mn_(l,10),2)>pl)&(c>o)&(c>ph)&in2;PS=pin&(lw<=uw)&(p1(mx_(h,10),2)<ph)&(c<o)&(c<pl)&in2
        sc=sma(c,20);sdv=std(c,20);bw=4*sdv/sc;v=linreg(c-((mx_(h,20)+mn_(l,20))/2+sc)/2,20);ch=(o>=D)&(o<=U);w=nm[s];ok=ch&(bw>=.002)&(nw[s]!=4)&~((w>=16*60+40)&(w<=19*60));Lg=ok&(al==1)&(bu|PB)&(r<=70)&((c>e21)|PB)&(v<0)&(c>E1);Sg=ok&(al==-1)&(be|PS)&(r>=30)&((c<e21)|PS)&(v>0)&(c<E1)
        x=d_(Lg,Sg);z(x,np.where(x==1,c-(D-.5*B.px),(U+.5*B.px)-c));R.update(g=[3],q=[1],mx=2,gap=4,sess=nd[s]*4+(w>=210)+(w>=570)+(w>=1200));F=nm==17*60-5
    elif k==3: f=ff(piv(h,10,1));b=ff(piv(l,10,-1));t=f+(f-b)*.618;x=(c>t)&(c>ema(c,200));x[:200]=False;z(x*1,a);R.update(tm=3,A=a,g=[3],q=[1])
    elif k==4:
        f,w=ema(c,3),ema(c,33);r=rsi_(c,12);u=hma(c,66);du=u-p1(u);rg=mx_(h,14)-mn_(l,14)>.5*a;z(d_(up_(f,w)&(r>56)&(du>0)&rg,up_(w,f)&(r<45)&(du<0)&rg),np.full(L,1e9));R.update(rev=True)
    elif k==5: E=[ema(c,q) for q in(8,13,21,55)];b=(E[0]>E[1])&(E[1]>E[2])&(E[2]>E[3]);x=b&~p1(b)&(c>ema(c,200));x[:200]=False;z(x*1,4*a);R.update(tm=1,mA=4.,A=a)
    elif k==6:
        w=np.exp(-(np.arange(34)-.85*33)**2/(2*(34/6)**2))[::-1];al=conv(c,w);dv=std(c,34);sl=(al-p1(al,3))/a;t=hold((sl>.08)&(c>al+.65*dv),(sl<-.08)&(c<al-.65*dv));P=poc6(h,l,120,40);tl,D=st6((h+l)/2,c,a,3.);x=(t==1)&(P>=p1(P,20))&(mn_(l,5)<=P+.5*a)&(c>p1(h))&(c>P);z(x*1,np.clip(c-p1(mn_(l,12)),.75*a,3*a));R.update(tm=2,tl=np.where(D==1,tl,nan),xb=t==-1)
    elif k==7:
        M=manip([B.tf(q)[0] for q in(15,30,60,240)],B.tk);M=[x for i,x in enumerate(M) if i==len(M)-1 or M[i+1][0]!=x[0]];x=np.array(M);b,sd=k7(o,h,l,c,x[:,0].astype(np.int64),x[:,2].astype(np.int64),x[:,3],x[:,4]);z(b,sd);R.update(ia=.75,ib=.5)
    elif k==8:
        hh,ll=mx_(h,21),mn_(l,21);w=np.where(hh>ll,-100*(hh-c)/np.where(hh>ll,hh-ll,1),-50.);x,X,t,tl,ts=k8(c,h,l,a,w);z(x,np.where(x==1,c-(X-.25*a),X+.25*a-c));R.update(g=[1.5],q=[.5],be=True,tm=2,tl=tl,ts=ts,t0=1,xb=t!=1,xs=t!=-1)
    elif k==9: E=ema(c,8);x=d_((c<o)&(c>E),(c>o)&(c<E));x[:20]=0;z(x,.0005*c);R.update(pend=True,pl=np.where(x==1,h,l),g=[.00065/.0005],q=[1],cd=1)
    elif k==10: x=(c>sma(c,200))&(c<=mn_(c,7));z(x*1,3*atr_(h,l,c,10));R.update(g=[1.5],q=[.4],xb=c>=mx_(c,7),mb=15)
    elif k==11: x=(c>sma(c,200))&(rsi_(c,2)<10);z(x*1,2.5*a);R.update(g=[.75],q=[.5],be=True,xb=c>sma(c,5),mb=10)
    elif k==12:
        f=ema(c,21);t=np.where(f>ema(c,55),1,-1);tr=tr_(h,l,c);sq=2*std(c,20)<1.5*sma(tr,20);br,E=k12(c,h,l,sq,t);rl,rh=mn_(l,3),mx_(h,3);pb=d_((t==1)&(mn_(l-f,1)<=1e18)&(pd.Series((l<=f)*1.).rolling(3).max().values>0)&(c>f)&(c>o)&(c>p1(h)),(t==-1)&(pd.Series((h>=f)*1.).rolling(3).max().values>0)&(c<f)&(c<o)&(c<p1(l)))
        x=np.where(br!=0,br,pb);eg=np.where(br!=0,E,np.where(x==1,mn_(l,5),mx_(h,5)));z(x,np.clip(x*(c-eg)+.25*a,a,2.5*a));R.update(g=[1.5],q=[.5],fr=True,tm=1,mA=3.,A=a,xb=t!=1,xs=t!=-1)
    elif k==13:
        md=pd.Series(c).rolling(16).median().values;bs=conv(md,np.exp(-.5*((np.arange(16)-7.5)/5)**2));a10=atr_(h,l,c,10);S_,D=st13(bs,3*a10,c);pd_=p1(D);r=rsi_(c,14);fu=(D==1)&(pd_==-1);fd=(D==-1)&(pd_==1);fu[:60]=False;fd[:60]=False;x=d_(fu&(r>50),fd&(r<50));z(x,np.maximum(x*(c-S_)+.1*a10,.5*a10));R.update(g=[1,2,3],q=[.4,.3,.3],be=True,step=True,xb=fd,xs=fu,rev=True)
    elif k==14:
        def chk(c_):
            r=rsi_(c_,21);r[:60]=50;f,w,md=sma(r,2),sma(r,7),sma(r,34);e5,e8,e14=ema(c_,50),ema(c_,8),ema(c_,14);return e5,e8,e14,f,w,md
        e5,e8,e14,f,w,md=chk(c);e2=ema(c,200);M,_=B.tf(15);C=M.c.values;q=chk(C);A_=lambda v:B.asof(e,M,v)==1;lg=[(c>e5)&(e5>e2),c>e5,e8>e14,(c>e8)&(c>e14),f>w,(w>50)&(f>50),md>50,f>md]+[A_(v) for v in(C>q[0],q[1]>q[2],q[5]>50,(q[4]>50)&(q[3]>50),q[3]>q[5])];st=[(c<e5)&(e5<e2),c<e5,e8<e14,(c<e8)&(c<e14),f<w,(w<50)&(f<50),md<50,f<md]+[A_(v) for v in(C<q[0],q[1]<q[2],q[5]<50,(q[4]<50)&(q[3]<50),q[3]<q[5])]
        gl,gs=(sum(v.astype(int) for v in X)/13>=.55 for X in(lg,st));vo=a>sma(a,20)*VM;x=d_(gl&~p1(gl)&vo,gs&~p1(gs)&vo);x[:250]=0;z(x,np.full(L,2*B.px));R.update(rev=True,xb=gs,xs=gl,ia=.5,ib=.5)
    elif k==15: x,sd,tp=k15(o,h,l,c,a,piv(h,5,1),piv(l,5,-1));z(x,sd);R.update(gab=tp/sd,g=[1],q=[1],mb=60,cd=5)
    elif k==16:
        wk=(sv[s]-1440*4)//10080;VH,VL,t=k16(h,l,c,a,wk);hu=.65*ema((c-ema(c,9))/a_(a),3)/1.5+.35*ema((c-ema(c,34))/a_(a),5)/2.5;x=d_((l<=VH+.25*a)&(c>VH)&(c>o)&(t==1)&(hu>0),(h>=VL-.25*a)&(c<VL)&(c<o)&(t==-1)&(hu<0));x[:60]=0;z(x,1.5*a);R.update(g=[2],q=[1],xb=t==-1,xs=t==1,rev=True)
    R['sg']=np.where(np.isfinite(R['sd']),R['sg'],0).astype(np.int64);R['force']=F;return R
a_=lambda a:np.where(np.isfinite(a)&(a>0),a,1e9)
VM=1.0
def go(B,R,side=(1,-1),shift=0):
    L=len(R['e']);e=R['e'].astype(np.int64);sg=R['sg'].copy();N=B.N[e];sg[~(N>0)|(B.ms[e]<B.lo)|(B.ms[e]>=B.hi)]=0;sd=np.nan_to_num(R['sd'].astype(float));G=np.zeros((L,3));Q=np.zeros(3);ga=R.get('gab')
    for i,(x,w) in enumerate(zip(R.get('g',[]),R.get('q',[]))): G[:,i]=sd*(x*ga if isinstance(ga,np.ndarray) else x);Q[i]=w
    G=np.nan_to_num(G);pl=R.get('pl',R['c'])-R['c']
    if shift:
        sv=R['sv'];i=np.flatnonzero(sg);t=sv[i]+shift*10080;j=np.searchsorted(sv,t);ok=j<L;i,j,t=i[ok],j[ok],t[ok];ok=(sv[j]==t)&(N[j]>0);i,j=i[ok],j[ok];r=N[j]/N[i];s2=np.zeros(L,np.int64);d2=np.zeros(L);g2=np.zeros((L,3));p2=np.zeros(L);s2[j]=sg[i];d2[j]=sd[i]*r;g2[j]=G[i]*r[:,None];p2[j]=pl[i]*r;sg,sd,G,pl=s2,d2,g2,p2
    sg[~np.isin(sg,side)]=0;f=lambda k,v=nan:np.asarray(R.get(k,np.full(L,v)),float);b=lambda k:np.asarray(R.get(k,np.zeros(L,bool)),bool);y=np.zeros(len(B.ud))
    r,bl,no=eng(*B.a,B.N,B.kc,B.fin,B.fs,B.di,B.halt,R['force'],e,R['c'],sg,sd,G,Q,b('xb'),b('xs'),R.get('tm',0),R.get('mA',0.),f('A'),f('tl'),f('ts'),R.get('t0',0),R.get('be',False),R.get('step',False),R.get('fr',False),R.get('mb',0),R.get('cd',0),R.get('rev',False),np.asarray(R.get('sess',np.zeros(L)),np.int64),R.get('mx',10**9),R.get('gap',0),R['c']+pl,R.get('pend',False),R.get('ia',0.),R.get('ib',0.),y)
    assert len(r)==no,(len(r),no);return y,pd.DataFrame(r,columns=['D','E','X','e','x','risk','w','p']),bl
def load(S,n,j=-1):
    g=m.engine.Side(m.engine.W+S+'.npz')
    if j<0: d=m.bars(S);return Base(S,one_min(S,d) if n==1 else d,g)
    import mtf184 as M
    d=M.pair(j,S);r=np.nanmedian(d.c)/(1200. if S=='A' else 1300.);return Base(S,d,g,tk=.1*r,px=r)
def job(a):
    k,S,n,j=a;B=load(S,n,j);R=sig(B,k,n);o={q:go(B,R,**v) for q,v in dict(中心={},買い=dict(side=(1,)),売り=dict(side=(-1,))).items()};o['ずらし']=[go(B,R,shift=w)[0] for w in range(1,25)];q=o['中心'][1];q['h']=(B.ms[q.X]-B.ms[q.E])/3600000;q['rn']=q.risk/B.N[q.E];q['f']=B.kc[q.E]*2;o['合図']=[int((R['sg']==s).sum()) for s in(1,-1)];return a,o

def same(k,n,S='A',cut=300001):
    """途中で切ったデータと、合図・取引が同じか"""
    d=m.bars(S);g=m.engine.Side(m.engine.W+S+'.npz');o=one_min(S,d) if n==1 else d;q=cut*5 if n==1 else cut;q=min(q,len(o)-1000);A,B=Base(S,o,g),Base(S,o.iloc[:q].copy().reset_index(drop=True),g);a,b=sig(A,k,n),sig(B,k,n);z=len(b['e'])-2;i=b['e'][z-1];x=int((a['sg'][:z]!=b['sg'][:z]).sum());K=a['sg'][:z]!=0;w=float(np.nanmax(np.r_[0,np.abs(a['sd'][:z][K]-b['sd'][:z][K])]));u,v=go(A,a)[1],go(B,b)[1];u,v=u[u.X<i],v[v.X<i];t=[q_ for q_ in('D','E','X','e','x')]
    return (k,n),'合図',int(K.sum()),'食い違い',x,'損切り幅の差',round(w,9),'取引',len(u),len(v),'食い違い',int((np.abs(u[t].values-v[t].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    K=[int(x) for x in ARG if x.isdigit()] or list(CASES);P=[(k,n) for k in K for n in CASES[k]]
    if 'look' in ARG:
        with ProcessPoolExecutor(3) as Q:
            for r in Q.map(same,*zip(*P)): print(*r,flush=True)
        sys.exit()
    fx_=[j for j in range(7)] if 'fx' in ARG else [-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(k,s,n,j) for k,n in P for s in'AB' for j in fx_]))
    import pickle;pickle.dump(R,open(m.M+('case188fx.pkl' if 'fx' in ARG else 'case188.pkl'),'wb'))
    f=lambda v,n=3:[round(float(a),n) for a in v]
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];sd=(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12);o.append(round(G[k].gain(ys[k],sd),3))
        return o
    sh=lambda ys:f([g.whole(y) for y,g in zip(ys,G)],2)
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2)
    def book(K,w='中心'): return [sum(R[k,s,n,j][w][0] for k,n in K for j in fx_)/len(K)/len(fx_) for s in'AB']
    def rot(K): return [[G[i].whole(sum(R[k,s,n,j]['ずらし'][w] for k,n in K for j in fx_)/len(K)/len(fx_)) for i,s in enumerate('AB')] for w in range(24)]
    def line(t,K,w='中心'):
        q=[pd.concat([R[k,s,n,j][w][1] for k,n in K for j in fx_]) for s in'AB'];ys=book(K,w);z=''
        if w=='中心': b=rot(K);r=[g.whole(y) for y,g in zip(ys,G)];z=('位置',round(np.mean([min(x)<min(r) for x in b])*100),'ずらし中央',f(np.median(b,0),2),'候補2への差',gain(ys),'保有h中央・最長',[(round(float(a.h.median()),1),round(float(a.h.max()))) for a in q if len(a)],'損切り幅N',round(float(pd.concat(q).rn.median()),3),'見送り',[sum(R[k,s,n,j][w][2] for k,n in K for j in fx_) for s in'AB'])
        print(t,w,'回数',[len(a) for a in q],'1回N',f([a.p.mean() if len(a) else 0 for a in q],4),'勝率',f([(a.p>0).mean() if len(a) else 0 for a in q],2),'年率',sh(ys),'÷誤差',te(ys),*z,flush=True)
    for k in K:
        PK=[x for x in P if x[0]==k];line(f'案{k}',PK);[line(f'  案{k}',PK,w) for w in('買い','売り')]
        if len(PK)>1: [print('    ',n,'分',sh(book([(k,n)])),'÷誤差',te(book([(k,n)])),'回数',[sum(len(R[k,s,n,j]['中心'][1]) for j in fx_) for s in'AB']) for _,n in PK]
    if len(K)>1:
        C=[[x for x in P if x[0]==k] for k in K];nm=[book(c) for c in C];ya=[sum(x[i] for x in nm)/len(nm) for i in(0,1)];ra=np.array([rot(c) for c in C]);print('16案の等分',sh(ya),'÷誤差',te(ya),'候補2への差',gain(ya))
        v=np.array([[G[i].whole(x[i]) for i in(0,1)] for x in nm]);b=v.min(1).max();print('一番良い案の低い方',round(b,2),K[int(v.min(1).argmax())],'ずらした世界の一番',f(np.percentile(ra.min(2).max(0),[50,90,100]),2),'位置',round(float((ra.min(2).max(0)<b).mean()*100)))

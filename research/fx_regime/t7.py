"""Deep dive of the previous-day wick: who was trapped? + time-of-day table of the v2 unwind direction + unwind entries at real levels"""
from t2def import *;from feat import build
from ens import ens
import fin
F,E=build(M);JP=np.array(['JPY' in x for x in PAIRS]);V=np.load(S+'/fx/vol26.npy');rows=[]
def line(nm,q,p,D,st_=.5,tp=0.,h=0):
    q,p,D=np.asarray(q,int),np.asarray(p,int),np.asarray(D,float);k0=(D!=0)&~np.isnan(D)&(q<N-2);q,p,D=q[k0],p[k0],D[k0]
    if len(q)<40:return
    x=out(q,p,D,st_,tp,h);k=~np.isnan(x);R=x[k]/(st_*AT5[q,p][k]);w=wkid[q][k];m=mon[q][k];pp=x[k]/M.pip[p[k]];g=pd.Series(R).groupby(w).sum().sort_values(ascending=False);J_=JP[p[k]];rows.append((nm,len(R)/9,R.mean(),stat(R,w),R[m<=5].mean(),R[m>5].mean(),R[~J_].mean(),R[J_].mean() if J_.any() else np.nan,g.iloc[3:].sum()/len(R),pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
def show(t):
    global rows;r=pd.DataFrame(rows,columns='name n R t h1 h2 nonJ JPY ex3wk W L win'.split());rows=[];print('\n'+t);print(r.round(2).to_string(index=False))
pd.set_option('display.width',200);s1=first((SM>=65)&(SM<200));eA=first((LM>=480)&(LM<540));bf=np.zeros((9000,3))
# where in time was the wick made, and was volume in it? wick side extreme time
Lt=np.full((ND,28),np.nan);Ht=Lt.copy()
for d in range(ND):
    a,b=D0[d],D1[d];Lt[d]=np.argmin(M.l[a:b],0)+a;Ht[d]=np.argmax(M.h[a:b],0)+a
bull=(up>.35)&(b_>0);bear=(dn_>.35)&(b_<0);z=np.where(bull,1,np.where(bear,-1,0));xt=np.where(bull,Lt,Ht);xs=np.where(np.isnan(xt),0,xt).astype(int);se=np.where((LM[xs]<480)|(LM[xs]>=1260),0,np.where(NM[xs]<480,1,2))
base=lambda z,dp=.3:(lambda x:(x[:,0],x[:,1],-x[:,2]))(dip(M.h,M.l,M.c,M.o,A,np.where((ddow<5)[:,None],sh(z.astype(float)),0),s1,eA,dp,0,bf).copy())
line('all wick candles',*base(z))
for s_,n in enumerate(('asia','london','ny')):line(f'wick made in {n}',*base(np.where(se==s_,z,0)))
line('wick swept earlier day extreme',*base(np.where(np.where(bull,L<L1_,H>H1_),z,0)));line('wick did not sweep',*base(np.where(np.where(bull,L<L1_,H>H1_),0,z)))
line('small day (<.8ATR)',*base(np.where(rg<.8*A,z,0)));line('big day (>1ATR)',*base(np.where(rg>A,z,0)))
line('candle against 3d trend',*base(np.where(z*np.sign(C_-sh(C_,3))<0,z,0)));line('candle with 3d trend',*base(np.where(z*np.sign(C_-sh(C_,3))>0,z,0)))
# enter instead when yesterday's wick midpoint / low breaks
def lvl(z,frac):
    y=sh(z.astype(float));lo=sh(np.where(bull,L+(np.minimum(O,C_)-L)*frac,np.nan));hi=sh(np.where(bear,H-(H-np.maximum(O,C_))*frac,np.nan));x=scan(M.h,M.l,M.c,AD,hi,lo,s1,eod[D0],np.zeros((60000,6)));x=x[x[:,3]==0];q=x[:,0].astype(int);k=~bad[q]&(ddow[di[q]]<5);return x[k]
for fr_ in(1.,.5,0.):
    x=lvl(z,fr_);q=x[:,0].astype(int)
    for n,k in(('any',np.ones(len(x),bool)),('asia',LM[q]<480),('london',(LM[q]>=480)&(NM[q]<480)),('ny',(NM[q]>=480)&(NM[q]<1020))):line(f'break into wick {["low","mid","body edge"][[0.,.5,1.].index(fr_)]} {n}',q[k],x[k,1],x[k,2])
show('FAILED THRUST: who is trapped')
s=ens(0,.5);d=s[0];hq=M.hs[1:];hq=hq[:len(d)-1];H_=np.arange(len(hq))   # H1 bar H closes -> entry at hs[H+1]
import itertools
from abl import sig2;import ens as EN,fin
dn24=sum(sig2(M,fin.F,fin.E,fin.X,t,c,dd,9.,'all','flat')[0] for t,c,dd in EN.NB)/27;dA=np.where(np.abs(dn24)>=.5,np.sign(dn24),0)
for h0 in range(1,22):
    k=(M.HT.hour[1:len(hq)+1]==h0)&(np.asarray(M.HT.dayofweek[1:len(hq)+1])<5);q=np.repeat(hq[k],28);line(f'unwind entry server {h0:02d}:00',q,np.tile(np.arange(28),k.sum()),dA[:len(hq)][k].ravel(),.75,0.,1440)
show('UNWIND by hour (all signal hours, overlapping)')
e=pd.read_pickle(S+'/ev1.pkl');q=e.q.to_numpy(int);p=e.p.to_numpy(int);D=e.D.to_numpy();hh=np.maximum(np.searchsorted(M.hs,q,side='right')-2,0);X=fin.X[hh,p]*D;ca=E['disp72'][hh,p];LN='prev_day prev_week prev_month asia london prev_ny prev_london prev_fix today_fix tokyo_fix round50 two_day'.split()
for lv in range(12):
    for ty,tn in enumerate(('break','sweep')):
        k=(e.lev==lv).to_numpy()&(e.typ==ty).to_numpy()&(X<-1.8)&(ca<1.)&(NM[q]>=1020)|((e.lev==lv).to_numpy()&(e.typ==ty).to_numpy()&(X<-1.8)&(ca<1.)&(NM[q]<480));line(f'unwind on {LN[lv]} {tn}',q[k],p[k],D[k],.75,0.,1440)
show('UNWIND timed by levels (72% of internal rules: calm, before NY)')

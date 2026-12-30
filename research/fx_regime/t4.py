"""Failed thrust: yesterday's bullish (wick) candle, but today trades below the open first. Why does it continue?"""
from t2def import *
from feat import build
F,E=build(M);X=np.nan_to_num(np.nanmean(np.array([F['gap480'],F['idx20']]),0));JP=np.array(['JPY' in x for x in PAIRS]);bf=np.zeros((9000,3));s1=first((SM>=65)&(SM<200));eA=first((LM>=480)&(LM<540));eL=first((NM>=480)&(NM<540));rows=[]
def ev(z,dp,e=eA):
    z=np.where((ddow<5)[:,None],sh(np.nan_to_num(z.astype(float))),0);x=dip(M.h,M.l,M.c,M.o,A,z,s1,e,dp,0,bf).copy();return x[:,0].astype(int),x[:,1].astype(int),-x[:,2]     # direction = with today's move, against yesterday's candle
def line(nm,q,p,D,st_=.5,tp=0.,h=0,sel=None):
    x=out(q,p,D,st_,tp,h);k=~np.isnan(x) if sel is None else ~np.isnan(x)&sel
    if k.sum()<40:return
    R=x[k]/(st_*AT5[q,p][k]);w=wkid[q][k];m=mon[q][k];pp=x[k]/M.pip[p[k]];g=pd.Series(R).groupby(w).sum().sort_values(ascending=False);J_=JP[p[k]];rows.append((nm,len(R)/9,R.mean(),stat(R,w),R[m<=5].mean(),R[m>5].mean(),R[~J_].mean(),stat(R[~J_],w[~J_]),R[J_].mean() if J_.any() else np.nan,g.iloc[3:].sum()/len(R),pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
one=np.ones_like(b_)
for dp in(.15,.2,.3,.4,.5):
    for nm in('wick_and_body','lower_wick','any_candle','big_body','close_near_extreme','engulf'):line(f'{nm} dip{dp} asia',*ev(ST[nm],dp))
    # control: same early move whatever yesterday was; and yesterday pointing the same way as today's move
    a=[ev(one,dp),ev(-one,dp)];q,p,D=[np.concatenate(v) for v in zip(*a)];line(f'CONTROL any early move {dp}',q,p,D);a=ev(-ST['wick_and_body'],dp);line(f'CONTROL yesterday same way {dp}',*a)
q,p,D=ev(ST['wick_and_body'],.3);
for s_ in(.25,.35,.5,.75,1.):
    for tp,h in((0,0),(1.,0),(2.,0),(0,24),(0,48),(0,576),(0,1440)):line(f'wb .3 stop{s_} tp{tp} hold{h}',q,p,D,s_,tp,h)
for dw in range(5):line(f'wb .3 dow{dw}',q,p,D,sel=dow[q]==dw)
hh=np.maximum(np.searchsorted(M.hs,q,side='right')-2,0);x20=X[hh,p]*D;x3=np.nan_to_num(F['gap72'])[hh,p]*D;ca=E['disp72'][hh,p]
for n,k in(('with 20d',x20>.8),('against 20d',x20<-.8),('20d flat',np.abs(x20)<=.8),('with 3d',x3>.7),('against 3d',x3<-.7),('calm',ca<.85),('wild',ca>=1.05),('early <04:00 srv',SM[q]<240),('late',SM[q]>=240)):line(f'wb .3 {n}',q,p,D,sel=k)
for w in(.25,.3,.4,.5):line(f'wick>{w}&body .3',*ev(np.where((up>w)&(b_>0),1,np.where((dn_>w)&(b_<0),-1,0)),.3))
line('wb .3 by london-close-ny',*ev(ST['wick_and_body'],.3,eL))
r=pd.DataFrame(rows,columns='name n R t h1 h2 nonJ tNJ JPY ex3wk W L win'.split());pd.set_option('display.width',220);print(r.round(2).to_string(index=False))

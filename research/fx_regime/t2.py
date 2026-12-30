"""Time & shape: fixes, session opens, hour drift, prior daily candle -> today's wick (thrust), used-up range, weekend gap"""
from lv import *;import itertools
from scipy.stats import norm
Dy=hl(np.ones(N,bool));O,H,L,C_=[np.where(ddow[:,None]<5,x,np.nan) for x in(Dy[2],Dy[0],Dy[1],Dy[3])];sh=lambda x,k=1:np.vstack([np.full((k,28),np.nan),x[:-k]]);A=AD
res=[]
def test(fam,name,q,p,D,cfg=((.5,0.,0),(1.,0.,0),(.5,2.,0),(1.,0.,288*2),(.5,0.,48),(1.,0.,48),(1.,0.,24)),both=True):
    q,p,D=np.asarray(q,int),np.asarray(p,int),np.asarray(D,float);k=(D!=0)&~np.isnan(D)&(q<N-2);q,p,D=q[k],p[k],D[k]
    if len(q)<60:return
    for f in((1,-1) if both else (1,)):
        for st_,tp,h in cfg:
            x=out(q,p,f*D,st_,tp,h);R=x/(st_*AT5[q,p]);g=~np.isnan(R);r=R[g];w=wkid[q][g];m=mon[q][g];pp=x[g]/M.pip[p[g]]
            if len(r)<60:continue
            res.append((fam,name,'as' if f>0 else 'opp',st_,tp,h,len(r)/9,r.mean(),stat(r,w),r[m<=5].mean(),r[m>5].mean(),pp[pp>0].mean() if (pp>0).any() else 0,pp[pp<=0].mean() if (pp<=0).any() else 0,100*(pp>0).mean()))
def at(mask):r=first(mask);ok=(r<D1)&(ddow<5);return r,ok
grid=lambda r,ok:(np.repeat(r[ok],28),np.tile(np.arange(28),ok.sum()))
def mv(r0,r1):return (M.o[np.minimum(r1,N-1)]-M.o[np.minimum(r0,N-1)])/A
# 1 fixes and opens: move before -> after
CL=dict(london_fix=(LM,960),tokyo_fix=(TM,595),ecb_fix=(LM,795),ny_open=(NM,480),ny_cash=(NM,570),opt_cut=(NM,600),london_open=(LM,480),tokyo_open=(TM,540),us_news=(NM,510))
dates=pd.DatetimeIndex(ud);me=np.asarray(pd.Series(dates.month).groupby(dates.month).transform(lambda s:np.arange(len(s))[::-1]))
lastb=np.zeros(ND,bool);b=np.flatnonzero(ddow<5)
for m in range(1,10):lastb[[x for x in b if dates[x].month==m][-1]]=True
fr=ddow==4;gt=np.zeros(ND,bool);gt[[i for i in b if (dates[i].day%5==0)]]=True
for nm,(cl,t0) in CL.items():
    for pre in(30,60,180):
        r1,o1=at((cl>=t0)&(cl<t0+30));r0,o0=at((cl>=t0-pre)&(cl<t0-pre+30));ok=o1&o0&(r0<r1);x=mv(r0,r1)
        for lab,k in(('all',ok),('month-end',ok&lastb),('friday',ok&fr),('gotobi',ok&gt)):
            if lab=='gotobi' and nm!='tokyo_fix':continue
            for sz,th in(('any',0.),('big',.25)):
                q,p=grid(r1,k);z=x[k].ravel();test('clock',f'{nm} pre{pre} {lab} {sz}',q,p,np.where(np.abs(z)>th,np.sign(z),0),cfg=((.5,0.,12),(.5,0.,24),(.5,0.,48),(1.,0.,0)))
# 2 gotobi / fix drift of USDJPY & JPY crosses with fixed direction
for nm,(cl,a_,h_) in dict(before_tokyo_fix=(TM,540,11),after_tokyo_fix=(TM,595,24),before_ldn_fix=(LM,900,12),after_ldn_fix=(LM,960,24),asia_am=(TM,480,36)).items():
    r,ok=at((cl>=a_)&(cl<a_+30))
    for c in CC:
        i=CC.index(c);pr=[p for p in range(28) if i in(B1[p],B2[p])]
        for lab,k in(('all',ok),('gotobi',ok&gt),('month-end',ok&lastb)):
            q=np.repeat(r[k],7);p=np.tile(pr,k.sum());test('drift',f'{nm} {c} {lab}',q,p,np.where(B1[p]==i,1.,-1.),cfg=((.5,0.,h_),(1.,0.,48)))
# 3 daily candle -> today's wick. State from yesterday; buy the early dip below today's open (thrust-up expectation), mirror for sells
b_=C_-O;rg=H-L;up=(np.minimum(O,C_)-L)/rg;dn_=(H-np.maximum(O,C_))/rg;cl=(C_-L)/rg;bd=np.abs(b_)/rg
S1=lambda z:sh(np.nan_to_num(z))
ma=pd.DataFrame(C_).rolling(5).mean().to_numpy();H1_,L1_=sh(H),sh(L)
ST=dict(any_candle=np.sign(b_),big_body=np.sign(b_)*(bd>.6),marubozu=np.sign(b_)*(bd>.75),close_near_extreme=np.where(cl>.85,1,np.where(cl<.15,-1,0)),lower_wick=np.where((up>.5),1,np.where(dn_>.5,-1,0)),wick_and_body=np.where((up>.35)&(b_>0),1,np.where((dn_>.35)&(b_<0),-1,0)),engulf=np.where((b_>0)&(C_>H1_),1,np.where((b_<0)&(C_<L1_),-1,0)),inside=np.sign(b_)*((H<H1_)&(L>L1_)),sweep_prevday=np.where((L<L1_)&(C_>L1_)&(b_>0),1,np.where((H>H1_)&(C_<H1_)&(b_<0),-1,0)),three_day=np.sign(C_-sh(C_,3)),above_ma5=np.sign(C_-ma),wide=np.sign(b_)*(rg>1.4*A),narrow=np.sign(b_)*(rg<.6*A),two_same=np.where(np.sign(b_)==np.sign(sh(b_)),np.sign(b_),0))
@njit(cache=True)
def dip(h,l,c,o,at,dirn,s0,s1,depth,mode,out_):
    "mode0: price depth*ATR against bias from day open -> enter; mode1: after that depth, wait for M5 close back through the open (wick formed)"
    n=0
    for d in range(len(s0)):
        for p in range(c.shape[1]):
            D=dirn[d,p]
            if D==0 or np.isnan(D) or np.isnan(at[d,p]) or s0[d]>=s1[d]:continue
            O=o[s0[d],p];hit=False
            for q in range(s0[d]+1,s1[d]-1):
                y=l[q,p] if D>0 else h[q,p]
                if D*(y-O)<=-depth*at[d,p]:
                    if mode==0:out_[n,0]=q+1;out_[n,1]=p;out_[n,2]=D;n+=1;break
                    hit=True
                if hit and D*(c[q,p]-O)>0:out_[n,0]=q+1;out_[n,1]=p;out_[n,2]=D;n+=1;break
    return out_[:n]
bf=np.zeros((9000,3));s1=first((SM>=65)&(SM<200))
for nm,z in ST.items():
    z=S1(z.astype(float));z=np.where((ddow<5)[:,None],z,0)
    q,p=grid(s1,np.ones(ND,bool));test('candle',f'{nm} at open',q,p,z.ravel())
    for wn,(cl,e0) in dict(asia=(LM,480),london=(NM,480)).items():
        e=first((cl>=e0)&(cl<e0+60))
        for dp in(.15,.3,.5):
            for md in(0,1):x=dip(M.h,M.l,M.c,M.o,A,z,s1,e,dp,md,bf).copy();test('wick',f'{nm} dip{dp} {"buy dip" if md==0 else "reclaim open"} by {wn}',x[:,0],x[:,1],x[:,2])
# frequency fact: does the bias day make its low before its high?
# 4 used-up range
hc=pd.DataFrame(M.h).groupby(di).cummax().to_numpy();lc_=pd.DataFrame(M.l).groupby(di).cummin().to_numpy()
for nm,(cl,t0) in dict(london_open=(LM,480),ny_open=(NM,480),ldn_close=(LM,990)).items():
    r,ok=at((cl>=t0)&(cl<t0+30));q,p=grid(r,ok);u=((hc-lc_)[r[ok]-1]/A[ok]).ravel();ps=((M.c[r[ok]-1]-lc_[r[ok]-1])/(hc-lc_)[r[ok]-1]).ravel();sd=np.where(ps>.8,1,np.where(ps<.2,-1,0))
    for lab,k in(('used<.4',u<.4),('.4-.8',(u>=.4)&(u<.8)),('.8-1.2',(u>=.8)&(u<1.2)),('>1.2',u>=1.2)):test('range',f'{nm} {lab} at extreme',q,p,np.where(k,sd,0))
# 5 weekend gap
pc=np.vstack([M.c[:1],M.c[:-1]]);mo_=np.flatnonzero(ddow==0);r=s1[mo_];gp=((M.o[D0[mo_]]-pc[D0[mo_]])/A[mo_]).ravel()
for th in(.1,.2,.4):test('gap',f'weekend gap>{th}',np.repeat(r,28),np.tile(np.arange(28),len(mo_)),np.where(np.abs(gp)>th,np.sign(gp),0))
r=pd.DataFrame(res,columns='fam name dir stop tp hold n R t h1 h2 W L win'.split());r.to_pickle(S+'/t2.pkl');pd.set_option('display.width',220)
thr=norm.isf(.05/len(r));print('cells',len(r),'positive',(r.R>0).mean().round(3),'t>2',(r.t>2).sum(),'t needed if all independent',round(thr,2));print(r.groupby(['fam','dir']).R.agg(['mean','max','size']).round(3).to_string())
for f in r.fam.unique():print('\n',f);print(r[r.fam==f].sort_values('t',ascending=False).drop_duplicates(['name','dir']).head(9).round(2).drop(columns='fam').to_string(index=False))

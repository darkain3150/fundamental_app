"""Tick volume (relative to same time of day, prior 20 days), opening ranges, climax bars, weekday"""
from t2def import *;V=np.load(S+'/fx/vol26.npy');JP=np.array(['JPY' in x for x in PAIRS])
slot=SM//5;RV=np.full(V.shape,np.nan);V3=pd.DataFrame(V).rolling(3).sum().to_numpy()
for s in np.unique(slot):
    i=np.flatnonzero(slot==s);RV[i]=V3[i]/pd.DataFrame(V3[i]).shift().rolling(20,min_periods=8).median().to_numpy()
cv=pd.DataFrame(V).groupby(di).cumsum().to_numpy();RD=np.full(V.shape,np.nan)
for s in np.unique(slot):i=np.flatnonzero(slot==s);RD[i]=cv[i]/pd.DataFrame(cv[i]).shift().rolling(20,min_periods=8).median().to_numpy()
rows=[]
def line(fam,nm,q,p,D,cfg=((.5,0.,0),(1.,0.,0),(1.,0.,24),(.5,2.,576))):
    q,p,D=np.asarray(q,int),np.asarray(p,int),np.asarray(D,float);k0=(D!=0)&~np.isnan(D)&(q<N-2)&~bad[np.minimum(q,N-1)];q,p,D=q[k0],p[k0],D[k0]
    if len(q)<90:return
    for f in(1,-1):
        for st_,tp,h in cfg:
            x=out(q,p,f*D,st_,tp,h);k=~np.isnan(x);R=x[k]/(st_*AT5[q,p][k]);w=wkid[q][k];m=mon[q][k];pp=x[k]/M.pip[p[k]];J_=JP[p[k]];g=pd.Series(R).groupby(w).sum().sort_values(ascending=False)
            if k.sum()<90 or (~J_).sum()<30:continue
            rows.append((fam,nm,'follow' if f>0 else 'fade',st_,tp,h,len(R)/9,R.mean(),stat(R,w),R[m<=5].mean(),R[m>5].mean(),R[~J_].mean(),g.iloc[3:].sum()/len(R),pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
# levels x volume at the break
d=pd.read_pickle(S+'/ev1.pkl');q=d.q.to_numpy(int);p=d.p.to_numpy(int);D=d.D.to_numpy();rv=RV[q-1,p];LN='prev_day prev_week prev_month asia london prev_ny prev_london prev_fix today_fix tokyo_fix round50 two_day'.split()
for lv in range(12):
    for ty,tn in enumerate(('break','sweep','retest')):
        k=(d.lev==lv).to_numpy()&(d.typ==ty).to_numpy()
        for ln,c in(('vol<.7',rv<.7),('vol>1.5',rv>1.5),('vol>2.5',rv>2.5)):line('level+vol',f'{LN[lv]} {tn} {ln}',q[k&c],p[k&c],D[k&c])
# climax: 15-min move >= x ATR, by volume and session; follow/fade
c=M.c;mv3=(c-np.vstack([np.full((3,28),np.nan),c[:-3]]))/AT5;ses=np.where((LM<480)|(LM>=1260),0,np.where(NM<480,1,2))
def firstin(k,gap=24):
    a,b=np.nonzero(k);o=np.lexsort((a,b));a,b=a[o],b[o];keep=[];lq,lp=-999,-1
    for x,y in zip(a,b):
        if y!=lp or x-lq>gap:keep.append((x,y));lq,lp=x,y
    return np.array(keep) if keep else np.zeros((0,2),int)
for th in(.2,.35,.5):
    for ln,vk in(('any',np.ones_like(RV,bool)),('vol>2',RV>2),('vol<1.2',RV<1.2)):
        e=firstin((np.abs(mv3)>=th)&vk)
        for s_,sn in((-1,'all'),(0,'asia'),(1,'london'),(2,'ny')):
            z=e if s_<0 else e[ses[e[:,0]]==s_] if len(e) else e
            if len(z):line('climax',f'15min move>{th} {ln} {sn}',z[:,0]+1,z[:,1],np.sign(mv3[z[:,0],z[:,1]]))
# opening ranges
bufr=np.zeros((60000,6));eo=eod[D0]
for nm,cl,t0,end in(('tokyo',TM,540,first((LM>=480)&(LM<540))),('london',LM,480,eo),('ny',NM,480,eo),('ny_cash',NM,570,eo)):
    for ln in(15,30,60):
        b=hl((cl>=t0)&(cl<t0+ln));s0=first((cl>=t0+ln)&(cl<t0+ln+60));x=scan(M.h,M.l,M.c,AD,b[0],b[1],s0,end,bufr).copy()
        for ty,tn in enumerate(('break','sweep','retest')):
            y=x[x[:,3]==ty];qi,pi=y[:,0].astype(int),y[:,1].astype(int);w=((b[0]-b[1])/A)[y[:,5].astype(int),pi];md=np.nanmedian(w)
            for lab,k in(('',np.ones(len(y),bool)),(' tight',w<md*.8),(' wide',w>md*1.25),(' vol>1.5',RV[qi-1,pi]>1.5)):line('open range',f'{nm} OR{ln} {tn}{lab}',qi[k],pi[k],y[k,2])
r=pd.DataFrame(rows,columns='fam name dir stop tp hold n R t h1 h2 nonJ ex3wk W L win'.split());r.to_pickle(S+'/t6.pkl');pd.set_option('display.width',220)
print('cells',len(r),'t>2',(r.t>2).sum(),'max t',r.t.max().round(2));print(r.groupby(['fam','dir']).R.agg(['mean','max']).round(3))
for f in r.fam.unique():print('\n',f);print(r[r.fam==f].sort_values('t',ascending=False).drop_duplicates(['name','dir']).head(9).drop(columns='fam').round(2).to_string(index=False))

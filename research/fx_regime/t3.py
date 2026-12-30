"""Where (strength) x when (level reaction): level events conditioned on 20d/3d strength, calm, and how many pairs of the currency break together"""
from lv import *;from feat import build;import itertools
d=pd.read_pickle(S+'/ev1.pkl');LVN='prev_day prev_week prev_month asia london prev_ny prev_london prev_fix today_fix tokyo_fix round50 two_day'.split();TY=['break','sweep','retest']
F,E=build(M);q=d.q.to_numpy(int);p=d.p.to_numpy(int);D=d.D.to_numpy();h=np.searchsorted(M.hs,q,side='right')-2;h=np.maximum(h,0)
X=np.nan_to_num(np.nanmean(np.array([F['gap480'],F['idx20']]),0))[h,p]*D;s3=np.nan_to_num(F['gap72'])[h,p]*D;cal=E['disp72'][h,p];rg=E['range120'][h,p]
# breadth: distinct pairs carrying the same currency move through the same kind of level in the previous 60 min (strong side or weak side)
br=np.zeros(len(d));o_=np.lexsort((q,d.typ,d.lev));k0=(d.lev*10+d.typ).to_numpy()
for v in np.unique(k0):
    i=np.flatnonzero(k0==v);i=i[np.argsort(q[i],kind='stable')];qq,pp,DD=q[i],p[i],D[i];lo=np.searchsorted(qq,qq-12)
    b1,b2=np.where(DD>0,B1[pp],B2[pp]),np.where(DD>0,B2[pp],B1[pp])
    for a in range(len(i)):
        e=np.searchsorted(qq,qq[a],side='right');s=slice(lo[a],e);br[i[a]]=max(len(set(pp[s][b1[s]==b1[a]])),len(set(pp[s][b2[s]==b2[a]])))
C={'none':np.ones(len(d),bool),'with 20d strong':X>1.5,'against 20d (unwind)':X<-1.5,'unwind+calm':(X<-1.5)&(cal<1.),'with 20d+calm':(X>1.5)&(cal<1.),'with 3d':s3>1.5,'against 3d':s3<-1.5,'3d with & 20d against':(s3>.7)&(X<-1.2),'calm':cal<.75,'narrow 5d range':rg<.8,'breadth>=4':br>=4,'breadth>=5':br>=5,'alone':br<=1,'breadth>=4 unwind':(br>=4)&(X<-1.2),'breadth>=4 with20d':(br>=4)&(X>1.2)}
JP=np.array(['JPY' in x for x in PAIRS])[p];res=[]
for st_,tp,ho in((.25,0.,0),(.5,0.,0),(1.,0.,0),(.5,2.,576),(.5,0.,576),(1.,0.,576),(.75,0.,1440)):
    for f in(1,-1):
        x=out(q,p,f*D,st_,tp,ho);R=x/(st_*d.a.to_numpy())
        for cn,ck in C.items():
            for lv in range(12):
                for ty in range(3):
                    for ses in(-1,0,1,2):
                        k=ck&(d.lev.to_numpy()==lv)&(d.typ.to_numpy()==ty)&~np.isnan(R)
                        if ses>=0:k=k&(d.ses.to_numpy()==ses)
                        if k.sum()<90:continue
                        r=R[k];pp=x[k]/M.pip[p[k]];m=d.m.to_numpy()[k];nj=R[k&~JP];res.append((cn,LVN[lv],TY[ty],ses,'as' if f>0 else 'opp',st_,tp,ho,len(r)/9,r.mean(),stat(r,d.w.to_numpy()[k]),r[m<=5].mean(),r[m>5].mean(),nj.mean() if len(nj) else 0,pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
r=pd.DataFrame(res,columns='cond lev typ ses dir stop tp hold n R t h1 h2 nonJ W L win'.split());r.to_pickle(S+'/t3.pkl');pd.set_option('display.width',240)
print('cells',len(r),'pos',(r.R>0).mean().round(3),'t>2',(r.t>2).sum(),'t>3',(r.t>3).sum());print(r[r.ses<0].groupby(['cond','typ','dir']).R.mean().unstack([1,2]).round(3).to_string())
u=r[(r.n>=12)].sort_values('t',ascending=False).drop_duplicates(['cond','lev','typ','ses','dir']);print(u.head(40).round(2).to_string(index=False));print('nonJPY best');print(u[(u.h1>0)&(u.h2>0)].sort_values('nonJ',ascending=False).head(12).round(2).to_string(index=False))

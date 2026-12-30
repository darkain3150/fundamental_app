"""Levels x reaction x session x follow/fade x exits"""
from lv import *;import itertools,pickle
A=hl((SM>=60)&(LM<8*60)&(LM>=0)|((SM>=60)&(LM>=22*60)));Ld=hl((LM>=480)&(NM<480));Ny=hl((NM>=480)&(NM<1020));Dy=hl(np.ones(N,bool));Fx=hl((LM>=930)&(LM<990));TF=hl((TM>=540)&(TM<600))
sh=lambda x,k=1:np.vstack([np.full((k,28),np.nan),x[:-k]])
wk=wkid[D0];W=np.unique(wk);WH=np.array([Dy[0][wk==w].max(0) for w in W]);WL=np.array([Dy[1][wk==w].min(0) for w in W]);wi=np.searchsorted(W,wk);PWH,PWL=[np.where(wi[:,None]>0,x[np.maximum(wi-1,0)],np.nan) for x in(WH,WL)]
mo=mon[D0];PMH=np.array([Dy[0][mo==k].max(0) for k in range(1,10)]);PML=np.array([Dy[1][mo==k].min(0) for k in range(1,10)]);PMH,PML=[np.where((mo>1)[:,None],x[np.maximum(mo-2,0)],np.nan) for x in(PMH,PML)]
op=M.o[D0];rd=np.where(M.pip>.005,.5,.005);RH=np.ceil(op/rd+1e-9)*rd;RL=np.floor(op/rd-1e-9)*rd
s=first(SM>=65);e=eod[D0]+0;ls=first((LM>=480)&(LM<1000));ns=first((NM>=480)&(NM<1000));fe=first((LM>=990)&(LM<1200));te=first((TM>=600)&(TM<900))
LV=dict(prev_day=(sh(Dy[0]),sh(Dy[1]),s),prev_week=(PWH,PWL,s),prev_month=(PMH,PML,s),asia=(A[0],A[1],ls),london=(Ld[0],Ld[1],ns),prev_ny=(sh(Ny[0]),sh(Ny[1]),s),prev_london=(sh(Ld[0]),sh(Ld[1]),s),prev_fix=(sh(Fx[0]),sh(Fx[1]),s),today_fix=(Fx[0],Fx[1],fe),tokyo_fix=(TF[0],TF[1],te),round50=(RH,RL,s),two_day=(np.fmax(sh(Dy[0]),sh(Dy[0],2)),np.fmin(sh(Dy[1]),sh(Dy[1],2)),s))
# look-ahead guard: a same-day level may only be used after the last bar that builds it
def endof(mask):
    r=D0.copy()
    for d in range(ND):
        k=np.flatnonzero(mask[D0[d]:D1[d]]);r[d]=D0[d]+k[-1]+1 if len(k) else D0[d]
    return r
for nm,mk,s0 in(('asia',((SM>=60)&(LM<480))|((SM>=60)&(LM>=1320)),ls),('london',(LM>=480)&(NM<480),ns),('fix',(LM>=930)&(LM<990),fe),('tokyo',(TM>=540)&(TM<600),te)):assert (s0>=endof(mk)).all(),nm
buf=np.zeros((400000,6));ev=[]
for i,(k,(a,b,s0)) in enumerate(LV.items()):
    x=scan(M.h,M.l,M.c,AD,a,b,s0,e,buf).copy();ev.append(np.c_[x,np.full(len(x),i)])
ev=np.vstack(ev);q=ev[:,0].astype(int);ev=ev[~bad[q]&~M.fri[q]];q=ev[:,0].astype(int);d=pd.DataFrame(ev,columns=['q','p','D','typ','ext','d','lev']);d['w']=wkid[q];d['m']=mon[q];d['ses']=np.where((LM[q]<480)|(LM[q]>=1260),0,np.where(NM[q]<480,1,2));d['a']=AT5[q,d.p.astype(int)]
d.to_pickle(S+'/ev1.pkl');res=[]
for st_,tp,h in itertools.product((.25,.5,1.),(0.,1.,2.),(48,0,576)):
    for f in(1,-1):
        x=out(q,ev[:,1],f*ev[:,2],st_,tp,h);R=x/(st_*d.a.to_numpy())
        for (lv,ty),g in d.groupby(['lev','typ']).groups.items():
            for ses in(-1,0,1,2):
                k=np.asarray(g) if ses<0 else np.asarray(g)[d.ses.to_numpy()[g]==ses];k=k[~np.isnan(R[k])]
                if len(k)<150:continue
                r=R[k];pp=x[k]/M.pip[ev[k,1].astype(int)];hf=d.m.to_numpy()[k]<=5;res.append((list(LV)[int(lv)],['break','sweep','retest'][int(ty)],ses,'follow' if f*(1 if ty!=1 else 1)>0 else 'oppose',st_,tp,h,len(r)/9,r.mean(),stat(r,d.w.to_numpy()[k]),r[hf].mean(),r[~hf].mean(),pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
r=pd.DataFrame(res,columns='lev typ ses dir stop tp hold n R t h1 h2 W L win'.split());r.to_pickle(S+'/t1.pkl')
print('events',len(d),'cells',len(r),'positive',(r.R>0).mean().round(3),'t>2',(r.t>2).mean().round(4),'t<-2',(r.t<-2).mean().round(3))
pd.set_option('display.width',220);print(r[r.ses<0].groupby(['lev','typ','dir']).R.mean().unstack([1,2]).round(3).to_string());# max-t null: flip whole weeks after removing each cell's mean
rng=np.random.default_rng(0);uw=np.unique(d.w);best=[]
print('sessions, best exit avg');print(r[r.ses>=0].groupby(['lev','typ','dir','ses']).R.mean().unstack([1,2,3]).round(2).to_string())
print(r[(r.n>=20)].sort_values('t',ascending=False).drop_duplicates(['lev','typ','ses','dir']).head(25).round(2).to_string())

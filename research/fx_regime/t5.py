"""Breadth (many pairs of one currency break together), weekend gap, currency-level candles from the user's daily indices"""
from t2def import *;rows=[];JP=np.array(['JPY' in x for x in PAIRS]);s1=first((SM>=65)&(SM<200))
def line(nm,q,p,D,st_=1.,tp=0.,h=0,sel=None):
    q,p,D=np.asarray(q,int),np.asarray(p,int),np.asarray(D,float);k0=(D!=0)&~np.isnan(D)&(q<N-2)
    if sel is not None:k0&=sel
    q,p,D=q[k0],p[k0],D[k0]
    if len(q)<50:return
    x=out(q,p,D,st_,tp,h);k=~np.isnan(x);R=x[k]/(st_*AT5[q,p][k]);w=wkid[q][k];m=mon[q][k];pp=x[k]/M.pip[p[k]];g=pd.Series(R).groupby(w).sum().sort_values(ascending=False);J_=JP[p[k]];rows.append((nm,len(R)/9,R.mean(),stat(R,w),R[m<=5].mean(),R[m>5].mean(),R[~J_].mean(),stat(R[~J_],w[~J_]),R[J_].mean() if J_.any() else np.nan,g.iloc[3:].sum()/len(R),pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
def show(t):
    global rows;r=pd.DataFrame(rows,columns='name n R t h1 h2 nonJ tNJ JPY ex3wk W L win'.split());rows=[];print('\n'+t);print(r.round(2).to_string(index=False))
pd.set_option('display.width',220);d=pd.read_pickle(S+'/ev1.pkl');q=d.q.to_numpy(int);p=d.p.to_numpy(int);D=d.D.to_numpy();key=(d.lev*10+d.typ).to_numpy()
for lv,nl_ in((3,'asia'),(0,'prev_day'),(6,'prev_london'),(9,'tokyo_fix')):
    i=np.flatnonzero(key==lv*10);i=i[np.argsort(q[i],kind='stable')];Q,P_,DD=q[i],p[i],D[i];b1,b2=np.where(DD>0,B1[P_],B2[P_]),np.where(DD>0,B2[P_],B1[P_])
    for win in(12,36):
        lo=np.searchsorted(Q,Q-win);hi=np.searchsorted(Q,Q,side='right');n1=np.array([len(set(P_[lo[a]:hi[a]][b1[lo[a]:hi[a]]==b1[a]])) for a in range(len(i))]);n2=np.array([len(set(P_[lo[a]:hi[a]][b2[lo[a]:hi[a]]==b2[a]])) for a in range(len(i))]);n=np.maximum(n1,n2)
        for t0 in(3,4,5,6):
            for st_,h in((.5,0),(1.,0),(.5,576)):line(f'{nl_} break {win*5}min breadth>={t0} stop{st_} h{h}',Q,P_,DD,st_,0.,h,sel=n>=t0)
show('BREADTH follow')
pc=np.vstack([M.c[:1],M.c[:-1]]);mo_=np.flatnonzero(ddow==0);gp=((M.o[D0[mo_]]-pc[D0[mo_]])/A[mo_]).ravel()
v=cur(np.log(M.o[D0]));vp=cur(np.log(pc[D0]))
for nm,r in(('srv01',s1[mo_]),('tokyo09',first((TM>=540)&(TM<600))[mo_]),('london',first((LM>=480)&(LM<540))[mo_])):
    for th in(.1,.25,.4,.6):
        for st_,h in((.5,0),(1.,0),(1.,576)):line(f'gap fade {nm} >{th} stop{st_} h{h}',np.repeat(r,28),np.tile(np.arange(28),len(mo_)),np.where(np.abs(gp)>th,-np.sign(gp),0),st_,0.,h)
show('WEEKEND GAP')
# currency-level daily candle from index csv (known from server 02:00 next day); trade the 7 pairs of the currency or strongest-vs-weakest signal difference
I={c:pd.read_csv(f'{S}/idx/{c.lower()}.csv',parse_dates=['Date']).set_index('Date')[['Open','High','Low','Close']].loc['2025-06-01':'2026-09-29'] for c in CC};ix=I['USD'].index
G={k:np.column_stack([I[c][k].reindex(ix) for c in CC]) for k in('Open','High','Low','Close')};rg_=G['High']-G['Low'];bo=G['Close']-G['Open'];lw=(np.minimum(G['Open'],G['Close'])-G['Low'])/rg_;uw=(G['High']-np.maximum(G['Open'],G['Close']))/rg_
dts=pd.DatetimeIndex(ud);kk=np.searchsorted(ix+pd.Timedelta(days=1),dts,side='right')-1;s2=first((SM>=125)&(SM<200))
sigs=dict(wick=(lw-uw),wick_body=np.where((lw>.35)&(bo>0),1,np.where((uw>.35)&(bo<0),-1,0)).astype(float),body=bo/rg_,closepos=(G['Close']-G['Low'])/rg_-.5)
for nm,z in sigs.items():
    z=z[kk];x=z[:,B1]-z[:,B2];sd=np.nanstd(x);ok=ddow<5
    for th in(1.,1.7):
        Dd=np.where(np.abs(x)>th*sd,np.sign(x),0)[ok]
        for f in(1,-1):
            for st_,h in((.5,0),(1.,576)):line(f'index {nm} >{th}sd {"follow" if f>0 else "fade"} stop{st_} h{h}',np.repeat(s2[ok],28),np.tile(np.arange(28),ok.sum()),f*Dd.ravel(),st_,0.,h)
show('INDEX CANDLES')

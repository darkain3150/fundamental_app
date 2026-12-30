"""TECHNICAL layer: is this moment better than an ordinary moment of the same pair and clock time? Gross drift only: no stop, no cost, no strength filter."""
from lib3 import *
from constitution import hyp
WHY=dict(MA='average holders flip from profit to loss',OSC='short-term buyers are exhausted or renewed',VOL='calm stores orders, expansion releases them',TREND='persistence of one-sided flow',CANDLE='a rejected price shows who lost the bar',STRUCT='stops and orders sit at visible swing points',VOLUME='participation confirms or denies the price',STAT='return distribution itself carries memory',SESSION='different regions bring different flow',LEVEL='shared reference prices attract orders',CURRENCY='two separate currency stories meet in one pair',RELATION='linked pairs must agree or snap back',INDEX='daily currency baskets show the broad demand')
SRC=('bounce','trendline','ribbon','rsi14','regression channel','fib','support flips')
for n,(f,fn,tf) in REG.items():hyp('technical',f,n,WHY[f],'user' if any(x in n for x in SRC) else 'own')(fn)
BAR=(.2,.5);MAXH=272;TF={'a':15,'b':60,'c':240}
from numba import njit,prange
@njit(parallel=True,cache=True)
def race(o,h,l,a,k,mx):
    "which side k day-ranges away is touched first from each bar open: +1 up, -1 down, 0 unresolved/same bar; and bars taken"
    n,P=o.shape;w=np.zeros((n,P),np.int8);t=np.full((n,P),mx,np.int32)
    for p in prange(P):
        for i in range(n):
            x=a[i,p]*k
            if np.isnan(x):continue
            u=o[i,p]+x;d=o[i,p]-x
            for j in range(i,min(n,i+mx)):
                A=h[j,p]>=u;B=l[j,p]<=d
                if A or B:
                    w[i,p]=0 if A and B else (1 if A else -1);t[i,p]=j-i+1;break
    return w,t
def base():
    "ordinary moment of the same pair and clock hour"
    r=[];s=SM//60
    for k in BAR:
        w,t=race(M.o,M.h,M.l,AT5,k,MAXH);lt=np.log(t);pu=np.zeros(w.shape);lb=np.zeros(w.shape)
        for q in np.unique(s):
            i=s==q;x=w[i];pu[i]=(x>0).sum(0)/np.maximum((x!=0).sum(0),1);lb[i]=lt[i].mean(0)
        r.append((w,pu,lt-lb))
    return r
def work(part):
    RB=base();W=np.unique(lv.wkid);wq=np.searchsorted(W,lv.wkid);BB={k:Bars(v) for k,v in TF.items()};res=[];pl=[];J_=[(n,t) for n,(f,_,tf) in REG.items() for t in(tf if set(tf)<=set('abc') else 'abc')][part::4];JP=np.array(['JPY' in x for x in PAIRS]);shifts=[272*i for i in(7,13,23,37,52,71,88,103,121,140,156,171)]
    tv=lambda y,w:(lambda b:b.sum()/np.sqrt((b**2).sum()+1e-12))(np.bincount(w,y,len(W)))
    def edge(a,q,p,d):
        w,pu,lt=RB[a];x=w[q,p];g=x!=0;y=(x*d>0)-np.where(d>0,pu[q,p],1-pu[q,p]);return y[g],g
    for n,t in J_:
        b=BB[t]
        try:s=np.nan_to_num(np.asarray(REG[n][1](b),float))
        except Exception as e:res.append((n,t,-1)+(0,)*9+(repr(e)[:60],));continue
        i,p=np.nonzero(s[:-1]);d=np.sign(s[i,p]);q=b.e[i]+1;k=q<N-1;k&=~lv.bad[np.minimum(q,N-1)];q,p,d=q[k],p[k],d[k]
        if len(q)<100:res.append((n,t,-2,len(q))+(0,)*8+('few',));continue
        for a in(0,1):
            y,g=edge(a,q,p,d);mo=lv.mon[q[g]];jp=JP[p[g]];w=wq[q[g]];sp_=RB[a][2][q,p];c=np.bincount(w,y,len(W));c=np.sort(c*np.sign(y.mean()))[::-1]
            res.append((n,t,BAR[a],len(y)/9,y.mean(),tv(y,w),y[mo<=5].mean() if (mo<=5).any() else 0,y[mo>5].mean() if (mo>5).any() else 0,y[~jp].mean() if (~jp).any() else 0,np.sign(y.mean())*c[3:].sum()/len(y),np.exp(sp_.mean()),tv(sp_,wq[q]),''));z=[]
            for v in shifts:Y,G=edge(a,(q+v)%N,p,d);z.append(tv(Y,wq[((q+v)%N)[G]]))
            pl.append(z)
    pd.to_pickle((res,np.array(pl)),f'{S}/LT_{part}.pkl');print('technical',part,'done',flush=True)
def report():
    z_=[pd.read_pickle(f'{S}/LT_{i}.pkl') for i in range(4)];r=pd.DataFrame(sum([a for a,_ in z_],[]),columns='name tf bar n edge t h1 h2 nonJ ex3wk time time_t err'.split());pl=np.vstack([b for _,b in z_]);bad_=r[r.bar<0];r=r[r.bar>0].copy();r['fam']=r.name.map(lambda n:REG[n][0]);r.to_pickle(S+'/LT.pkl');mx=np.abs(pl).max(0);pd.set_option('display.width',220)
    print('TECHNICAL methods',r.name.nunique(),'cells',len(r),'| few',(bad_.bar==-2).sum(),'error',(bad_.bar==-1).sum(),bad_[bad_.bar==-1][['name','err']].head().values.tolist());print('best |t| real %.2f placebo median %.2f 90%% %.2f | share |t|>2 real %.3f placebo %.3f'%(r.t.abs().max(),np.median(mx),np.quantile(mx,.9),(r.t.abs()>2).mean(),(np.abs(pl)>2).mean()))
    print(r.groupby('fam').agg(cells=('t','size'),sig=('t',lambda x:(x.abs()>2).mean()),fast=('time_t',lambda x:(x<-3).mean()),slow=('time_t',lambda x:(x>3).mean())).round(2).to_string());g=np.sign(r.edge);r['ok']=(np.sign(r.h1)==g)&(np.sign(r.h2)==g)&(np.sign(r.nonJ)==g)&(np.sign(r.ex3wk)==g);c=r[r.ok&(r.n>5)].copy();c['a']=c.t.abs();c=c.sort_values('a',ascending=False).drop_duplicates('name');print('consistent',len(c));print(c.drop(columns=['a','ok','err']).head(26).round(3).to_string(index=False))

"""Q2b: what separates continuation from reversal? Each condition is measured BEFORE the forecast window. Units: daily-vol-normalised relative return in the direction of past strength."""
import warnings,numpy as np,pandas as pd
from base import *
warnings.filterwarnings('ignore')
M=mkt();lc=np.log(M.H['c']);v=cur(lc);n=len(v);HT=M.HT;r=np.diff(v,axis=0,prepend=v[:1]);vol=pd.DataFrame(r).rolling(480,min_periods=120).std().to_numpy()
wk=(HT.normalize()-pd.to_timedelta(HT.dayofweek,unit='D')).asi8;half=np.asarray(HT<'2026-05-16');hr=np.asarray(HT.hour)
lag=lambda x,L:np.vstack([np.full((L,)+x.shape[1:],np.nan),x[:-L]])
fwd=lambda F:np.vstack([v[F:]-v[:-F],np.full((F,8),np.nan)])
sess={'Tokyo':(2,10),'London':(10,15),'NY':(15,24)}
def tt(x,w):
    a=pd.Series(x).groupby(w).sum();return x.mean(),a.sum()/np.sqrt((a**2).sum()),len(x)
out=[]
grid=np.isin(hr,(2,10,15))      # 3 decision times a day
V=pd.DataFrame(v)
for L,F in ((24,24),(48,48),(72,72),(120,72),(240,120),(480,120)):
    g=v-lag(v,L);z=g/(vol*L**.5);f=fwd(F)/(vol*F**.5);sm=np.abs(g)/pd.DataFrame(np.abs(r)).rolling(L).sum().to_numpy()*L**.5
    jump=pd.DataFrame(np.abs(r)).rolling(L).max().to_numpy()/np.abs(g)
    lp=lc-lag(lc,L);br=np.zeros((n,8))
    for p in range(28):s=np.sign(lp[:,p]);br[:,B1[p]]+=s;br[:,B2[p]]-=s
    breadth=np.abs(br)/7;disp=np.nanstd(z,1);lv=pd.DataFrame(r).rolling(24).std().to_numpy()/vol;short=np.sign(g)*(v-lag(v,max(L//6,8)))/(vol*max(L//6,8)**.5)
    rng=(pd.DataFrame(v).rolling(480,min_periods=240).max().to_numpy()-v)/(pd.DataFrame(v).rolling(480,min_periods=240).max()-pd.DataFrame(v).rolling(480,min_periods=240).min()).to_numpy();edge=np.where(g>0,1-rng,rng)
    ex=np.abs(z)>.7
    y=np.sign(g)*f;base_=grid[:,None]&ex&~np.isnan(y)
    W=np.repeat(wk[:,None],8,1);Hf=np.repeat(half[:,None],8,1)
    def add(nm,k):
        k=k&base_
        if k.sum()<60:return
        m,t,c=tt(y[k],W[k]);out.append(dict(L=L,F=F,cond=nm,n=c,mean=m,t=t,h1=y[k&Hf].mean(),h2=y[k&~Hf].mean()))
    add('all',ex)
    for nm,q in (('|z|',np.abs(z)),('smooth',sm),('jump share',jump),('breadth',breadth),('dispersion',np.repeat(disp[:,None],8,1)),('vol now/normal',lv),('short agrees',short),('at 20d extreme',edge)):
        a,b=np.nanquantile(q[base_],[1/3,2/3]);add(nm+' low',q<=a);add(nm+' high',q>=b)
    for i,c in enumerate(CC):k=np.zeros((n,8),bool);k[:,i]=True;add(c,k)
R=pd.DataFrame(out);P=R.assign(s=lambda d:d['mean'].map('{:+.2f}'.format)+' t'+d.t.map('{:+.1f}'.format)+' '+d.h1.map('{:+.2f}'.format)+'/'+d.h2.map('{:+.2f}'.format)).assign(k=lambda d:d.L.astype(str)+'>'+d.F.astype(str));print(P.pivot(index='cond',columns='k',values='s').reindex(P.cond.unique())[P.k.unique()].to_string())
# session origin: move made in session A -> move in the next sessions
print('\nsession move -> next sessions (corr of relative currency returns, weekly t, halves)')
d=HT.normalize();days=d.unique();X={}
for s,(a,b) in sess.items():
    k=(hr>=a)&(hr<b);X[s]=pd.DataFrame(r[k],index=d[k]).groupby(level=0).sum().reindex(days).fillna(0)
seq=['Tokyo','London','NY'];sv={s:X[s].std() for s in seq}
for s in seq:
    o=[]
    for j in range(1,5):
        i=seq.index(s)+j;q=seq[i%3];y=X[q].shift(-(i//3));x=X[s]/sv[s];y=y/sv[q];ic=(x*y).sum(axis=1)/8;w=(days-pd.to_timedelta(days.dayofweek,unit='D')).asi8;m,t,_=tt(ic.to_numpy(),w);h=np.asarray(days<'2026-05-16');o.append(f'{q}+{j}: {m:+.3f} t{t:+.1f} {ic[h].mean():+.2f}/{ic[~h].mean():+.2f}')
    print(s,o)
print('\nseasonality: mean hourly relative return (bp) by session, t over days, halves')
for s in seq:print(s,{c:f'{1e4*X[s][i].mean():+.1f} t{X[s][i].mean()/X[s][i].std()*len(days)**.5:+.1f} {1e4*X[s][i][days<"2026-05-16"].mean():+.1f}/{1e4*X[s][i][days>="2026-05-16"].mean():+.1f}' for i,c in enumerate(CC)})

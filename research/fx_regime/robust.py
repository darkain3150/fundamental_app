"""Try to break each seed: edge at 3/8/10% instead of 5%, enter 1h later, hold half / one and a half as long. Per year, real and fake seeds alike."""
import seeds2 as Q2;from seeds2 import *
SEL=pd.concat([pd.read_csv(f'{S0}/sel{s}.csv').assign(set=s or 'P') for s in('','B')]).reset_index(drop=True) if (S0:='/tmp/claude-0/s/676557179081/scratchpad') else 0
cx={k:CX_ for k,CX_ in CT.items()};T=b.n;R_=[];cache={}
def y_(p,hd,lag=0):
    k=(p,hd,lag)
    if k not in cache:v=np.full(T,np.nan);v[:T-hd-1-lag]=(LO_[hd+1+lag:,p]-LO_[1+lag:T-hd,p])/AO[:T-hd-1-lag,p];v=np.clip(v,-4,4);cache[k]=v-np.nanmean(v)
    return cache[k]
for i,s in SEL.iterrows():
    n,hl=s.feature.rsplit(' ',1);x=pd.Series((X[:,s.p,nf.index(n)] if s.set=='P' else XE[:,s.p,en.index(n)]));r_=x.rolling(1440,min_periods=240);xv=x.to_numpy();c_=cx[s.context][:,s.p];row=[i]
    def go(q,hd,lag=0):
        on=xv>r_.quantile(1-q).shift().to_numpy() if hl=='HIGH' else xv<r_.quantile(q).shift().to_numpy();on=on.copy();on[1:]&=~on[:-1]|(np.arange(1,T)%24==0);y=y_(s.p,hd,lag);last=-10**9;o=[]
        for t in np.flatnonzero(on&c_):
            if t<1 or t>=T-75 or bad[t+1] or t-last<max(s.hold,12):continue
            last=t;v=y[(t+s['shift'])%(T-80)]
            if v==v:o.append(v*s.side)
        return np.array(o)
    b0=go(.05,s.hold);vs=[b0]+[go(q,s.hold) for q in(.03,.08,.10)]+[go(.05,s.hold,1),go(.05,max(2,s.hold//2)),go(.05,s.hold*3//2)]
    for a in vs:row+=[len(a),a.sum()]
    R_.append(row+[np.sort(b0)[::-1][:6].tolist()])
pd.to_pickle(R_,f'{S}/robust.pkl');print(YEAR,len(R_))

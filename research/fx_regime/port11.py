"""Is switching by market state real? Many different definitions of state (all known the day before), hidden month, against coin pools."""
import sys;from port10 import *
def ser(x):return pd.Series(np.asarray(x,float))
C_=M.c[D1-1][DM];O_=M.o[D0][DM];R_=(np.maximum.reduceat(M.h,D0)-np.minimum.reduceat(M.l,D0))[DM];lr=np.diff(np.log(C_),axis=0,prepend=np.log(C_[:1]));L8=cur(np.log(C_));d8=np.diff(L8,axis=0,prepend=L8[:1])
def two(x):x=ser(x).shift(1);return (x>x.rolling(40,min_periods=5).median()).to_numpy().astype(int)
def st():
    a=ser((R_/C_).mean(1));o={'volatility level':two(a),'volatility rising':two(a.rolling(3).mean()/a.rolling(15).mean()),'currencies spread out over 20 days':two(np.nanstd(L8-np.vstack([np.full((20,8),np.nan),L8[:-20]]),axis=1))}
    e=ser(np.abs(L8-np.vstack([np.full((5,8),np.nan),L8[:-5]])).sum(1))/ser(np.abs(d8).sum(1)).rolling(5).sum();o['moves carry on or cancel (5 day efficiency)']=two(e)
    z=np.full(len(d8),np.nan)
    for t in range(20,len(d8)):w=np.linalg.eigvalsh(np.cov(d8[t-19:t+1].T));z[t]=w[-1]/w.sum()
    o['one theme or many']=two(z);j=5;f=ser(np.abs(d8[:,PAIRS_JPY]));o['yen is the mover']=two(f.rolling(5).mean()/ser(np.abs(d8).mean(1)).rolling(5).mean())
    o['ranking persists day to day']=two(ser([0]+[np.corrcoef(d8[t],d8[t-1])[0,1] if t>1 else 0 for t in range(1,len(d8))]).rolling(5).mean());o['closes near the extreme']=two(ser((np.abs(C_-O_)/(R_+1e-12)).mean(1)).rolling(3).mean())
    rng=np.random.default_rng(5)
    for i in range(3):o[f'(control) random blocks {i}']=np.repeat(rng.integers(0,2,60),5)[:len(d8)]
    return o
CC=sorted({x[:3] for x in PAIRS}|{x[3:6] for x in PAIRS});PAIRS_JPY=int(B1[0]*0+next(B2[i] for i,x in enumerate(PAIRS) if x[3:6]=='JPY'))
def sw(P,s,pick=12):
    r=np.zeros(len(P))
    for m in range(1,10):
        i=np.flatnonzero(MOD==m);tr=np.ones(len(P),bool);tr[max(0,i[0]-9):i[-1]+10]=False
        for q in(0,1):
            a=s==q;x=P[tr&a];k=a&(MOD==m);b=np.argsort(-x.mean(0)/(x.std(0)+1e-9))[:pick];r[k]=P[k][:,b].sum(1)/(x[:,b].sum(1).std()+1e-9)
    return r
if __name__=='__main__':
    SS=st();SS['no switching']=np.zeros(len(MOD),int);out={}
    for t in sys.argv[1:]:
        X=pd.read_pickle(f'{S}/cube_{t}.pkl')[1]
        for k in(1,2):
            P=lev(X,k)
            for n,s in SS.items():
                for pk in(6,12,25):r=sw(P,s,pk);m,wd_,lo=line(r);out[t,k,n,pk]=(r.mean()/r.std()*15.9,int((m>=4).sum()),wd_,lo,m.round(1).tolist())
    c=[t for t in sys.argv[1:] if t!='real']
    for k in(1,2):
        for n in SS:
            for pk in(6,12,25):v=out['real',k,n,pk];print(k,f'{n:44s} {pk:2d} real {v[0]:+.2f} ({v[1]}) day {v[2]:.1f} low {v[3]:.1f} coins',sorted(round(float(out[x,k,n,pk][0]),1) for x in c),v[4] if v[0]>1 else '')

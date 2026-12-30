"""Q2/Q3: when does currency strength persist or revert, and is the move larger than cost? H1, 2026 only."""
import numpy as np,pandas as pd
from base import *
M=mkt();lc=np.log(M.H['c']);v=cur(lc);n=len(v);HT=M.HT;wk=(HT.normalize()-pd.to_timedelta(HT.dayofweek,unit='D')).asi8;vol=np.nanstd(np.diff(v,axis=0),axis=0);half=np.asarray(HT<'2026-05-16')
print('bars',n,HT[0],HT[-1]);U=np.linalg.svd(np.diff(lc,axis=0)/np.diff(lc,axis=0).std(0),compute_uv=False)**2;print('independent bets: top eigen share',(U/U.sum())[:8].round(3),'effective N',round((U.sum()**2)/(U**2).sum(),1))
res=np.diff(lc,axis=0)-(np.diff(v,axis=0)[:,B1]-np.diff(v,axis=0)[:,B2]);print('pair move not explained by the two currencies (share of variance)',(res.var(0)/np.diff(lc,axis=0).var(0)).max().round(4))
def ctest(x,w):
    a=pd.Series(x).groupby(w).sum();return x.mean(),a.sum()/np.sqrt((a**2).sum())
print('\nvariance ratio (1=random, >1 trend) by hours');H=[2,4,8,12,24,48,72,120,240];print(pd.DataFrame({h:[((v[h:]-v[:-h]).var(0)/(h*vol**2))[i] for i in range(8)] for h in H},index=CC).round(2).to_string())
u=v/vol
def gap(L):r=np.full_like(u,np.nan);r[L:]=(u[L:]-u[:-L])/L**.5;return r-np.nanmean(r,1,keepdims=True)
print('\nIC: past strength L (rows, h) vs future relative return F (cols, h): mean corr | weekly t | 1st half/2nd half')
rows={}
for L in (1,4,8,24,48,72,120,240,480):
    g=gap(L);d={}
    for F in (4,24,72,120,240):
        f=np.full_like(u,np.nan);f[:-F]=u[F:]-u[:-F];f=f-np.nanmean(f,1,keepdims=True);ok=~np.isnan(g).any(1)&~np.isnan(f).any(1)&(np.arange(n)%max(1,F//24)==0)
        ic=(g[ok]*f[ok]).sum(1)/np.sqrt((g[ok]**2).sum(1)*(f[ok]**2).sum(1));m,t=ctest(ic,wk[ok]);d[F]=f'{m:+.3f}|{t:+.1f}|{ic[half[ok]].mean():+.2f}/{ic[~half[ok]].mean():+.2f}'
    rows[L]=d
print(pd.DataFrame(rows).T.to_string())
at=np.nanmean(M.AT/M.H['c'],0);co=(M.sp+2*M.sl)/M.H['c'].mean(0);print('\ncost as % of daily range',{p:round(100*x) for p,x in zip(PAIRS,co/at)})

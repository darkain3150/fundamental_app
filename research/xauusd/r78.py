"""78巡目: 値動きのまっすぐさで、建てる量を決める。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r76
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
NS=r76.NS;S=.5;C=[('なし',0)]+[(f,L) for f in('比例','半分') for L in(240,480,960)]
@njit
def play(x,hi,lo,N,m,s):
    n=len(x);o=np.zeros(n);d=0;W=1.;pk=0.;q=0.
    for i in range(n):
        if d and (pk-x[i])*d>=s*W: d=0
        z=0
        if hi[i]==hi[i] and N[i]>0: z=1 if x[i]>hi[i] else -1 if x[i]<lo[i] else 0
        if z and z!=d: d=z;W=N[i];pk=x[i];q=m[i] if m[i]==m[i] else 0.
        elif d and (x[i]-pk)*d>0: pk=x[i]
        if d: o[i]=d*q/W
    return o
def mult(x,c):
    f,L=c
    if not L: return np.ones(len(x))
    e=(x-x.shift(L)).abs()/x.diff().abs().rolling(L).sum();r=e/e.rolling(11500,min_periods=960).median();return (r.clip(0,2) if f=='比例' else r.ge(1).astype(float).where(r.notna())*.5+.5).values
def series(D,c,lag=0):
    j=D['j'];x=pd.Series(D['C'][j]);p=x.shift();m=mult(x,c);r=np.zeros(len(j))
    if lag: m=np.r_[np.full(lag,np.nan),m[:-lag]]
    for n in NS: r+=play(x.values,p.rolling(n).max().values,p.rolling(n).min().values,np.nan_to_num(D['N'][j]),m,S)/len(NS)
    ix=np.searchsorted(j,np.arange(len(D['C'])),side='left')-1;return np.where(ix>=0,r[np.maximum(ix,0)],0.)
def job(a): return round(sh(pnl(D['now'],series(D['now'],*a),DF,'2023-04-01','2026-12-01',200.,False)),3)
def rep(c):
    f=lambda k,w,a,b,z=200.,s=False:round(sh(pnl(D[k],w,DF,a,b,z,s)),2);o,v,w=[series(D[k],c) for k in('old','22','now')]
    return [f('old',o,a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))],{k:f('now',w,'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG},f('now',w,'2023-04-01','2026-12-01',0.),f('22',v,'2021-10-01','2023-01-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    assert np.allclose(series(D['now'],C[0]),r76.series(D['now'],(0.,S,1)))   # 量を変えない形は76巡目と一致
    with ProcessPoolExecutor(3) as E: R=dict(zip(C,E.map(rep,C)))
    for c,r in R.items(): print(c,'以前',r[0],r[1],'費用0',r[2],'21-22',r[3],flush=True)
    k=max(C,key=lambda c:min(R[c][0]));b=R[C[0]];r=R[k];print('選んだ形',k,flush=True)
    if k[1]:
        L=np.unique(np.linspace(20,2000,int(sys.argv[1]) if len(sys.argv)>1 else 600).astype(int)).tolist()
        with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(job,[(k,l) for l in L],chunksize=10)))
        p=float((z<r[1]['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if r[1]['全']>b[1]['全'] and r[3]>b[3] and p>=95 else '通過なし')
    else: print('通過なし(変えない形が選ばれた)')
    print('終了')

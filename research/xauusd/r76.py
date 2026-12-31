"""76巡目: 流れが進んだ分だけ建て増す。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,rb_sig as g
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
NS=(48,192,768,2304,5760);SS=(.5,1.,2.,3.);C=[(0.,s,1) for s in SS]+[(a,s,M) for a in(.25,.5,1.) for s in SS for M in(2,4)]
@njit
def play(x,hi,lo,N,a,s,M):
    n=len(x);o=np.zeros(n);d=0;u=0;W=1.;last=pk=0.;cnt=0;longest=0;t0=0;us=0
    for i in range(n):
        if d and (pk-x[i])*d>=s*W: d=0
        z=0
        if hi[i]==hi[i] and N[i]>0: z=1 if x[i]>hi[i] else -1 if x[i]<lo[i] else 0
        if z and z!=d: d=z;u=1;W=N[i];last=pk=x[i];cnt+=1;t0=i
        elif d:
            if (x[i]-pk)*d>0: pk=x[i]
            while u<M and (x[i]-last)*d>=a*W: last+=d*a*W;u+=1
        if d: o[i]=d*u/M/W;us+=u;longest=max(longest,i-t0)
    return o,cnt,longest,us/max((o!=0).sum(),1)
def series(D,c,info=False):
    j=D['j'];x=pd.Series(D['C'][j]);p=x.shift();r=np.zeros(len(j));I=[]
    for n in NS: o,k,l,u=play(x.values,p.rolling(n).max().values,p.rolling(n).min().values,np.nan_to_num(D['N'][j]),*c);r+=o/len(NS);I.append((k,round(l/46,1),round(u,2)))
    ix=np.searchsorted(j,np.arange(len(D['C'])),side='left')-1;w=np.where(ix>=0,r[np.maximum(ix,0)],0.);return (w,I) if info else w
f=lambda D,w,a,b,c=200.,s=False:round(sh(pnl(D,w,DF,a,b,c,s)),2)
def old(c): w=series(D['old'],c);return min(sh(pnl(D['old'],w,DF,a,b,.0053,True)) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01')))
def rnd(L): return f(D['now'],np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    with ProcessPoolExecutor(3) as E: s=np.array(list(E.map(old,C)))
    def rep(c):
        x,I=series(D['now'],c,True);seg={k:f(D['now'],x,'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f(D['22'],series(D['22'],c),'2021-10-01','2023-01-01');print(c,'以前の小さい方',round(float(s[C.index(c)]),2),seg,'費用0',f(D['now'],x,'2023-04-01','2026-12-01',0.),'21-22',v,'(回数,最長日,段数)',I,flush=True);return seg,v,x
    R={c:rep(c) for c in C};k=C[int(np.argmax(s))];b=(0.,k[1],1);seg,v,W0=R[k];print('選んだ形',k,'相手',b,flush=True);L=np.unique(np.linspace(288,60*276,int(sys.argv[1]) if len(sys.argv)>1 else 3000).astype(int))
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L.tolist(),chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if k[2]>1 and seg['全']>R[b][0]['全'] and v>R[b][1] and seg['全']>=1.5 and v>0 and p>=95 and sum(seg[q]>0 for q in seg if q!='全')>=4 else '通過なし');print('終了')

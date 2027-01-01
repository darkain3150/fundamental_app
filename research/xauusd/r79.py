"""79巡目: 戻りの幅と判定の細かさ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r76
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
C=[(m,s) for m in(5,15,30,60) for s in(.125,.25,.35,.5,.7)];HB=(24,96,384,1152,2880)
def series(D,c,info=False):
    m,s=c;b=D['ms']//(m*60000);j=np.flatnonzero(np.r_[b[1:]!=b[:-1],False]);x=pd.Series(D['C'][j]);p=x.shift();r=np.zeros(len(j));I=[]
    for h in HB:
        n=h*60//m;o,k,l,_=r76.play(x.values,p.rolling(n).max().values,p.rolling(n).min().values,np.nan_to_num(D['N'][j]),0.,s,1);r+=o/len(HB)
        if info:
            e=np.flatnonzero(np.diff(np.r_[0,np.sign(o),0]));q=np.sign(np.r_[o,0])[e[:-1]]!=0;t=(D['ms'][j][np.minimum(e[1:],len(j)-1)]-D['ms'][j][e[:-1]])[q]/3.6e6;I.append((int(q.sum()),round(float(t.max()/24),1),round(float((t<=1).mean()),2)))
    ix=np.searchsorted(j,np.arange(len(D['C'])),side='left')-1;w=np.where(ix>=0,r[np.maximum(ix,0)],0.);return (w,I) if info else w
f=lambda D,w,a,b,c=200.,s=False:round(sh(pnl(D,w,DF,a,b,c,s)),2)
def rep(c):
    o,v=series(D['old'],c),series(D['22'],c);w,I=series(D['now'],c,True)
    return [f(D['old'],o,a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))],{k:f(D['now'],w,'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG},f(D['now'],w,'2023-04-01','2026-12-01',0.),f(D['22'],v,'2021-10-01','2023-01-01'),I
def rnd(L): return f(D['now'],np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')}
    with ProcessPoolExecutor(3) as E: R=dict(zip(C,E.map(rep,C)))
    for c,r in R.items(): print(c,'以前',r[0],r[1],'費用0',r[2],'21-22',r[3],'(回数,最長日,1時間以内)',r[4],flush=True)
    k=max(C,key=lambda c:min(R[c][0]));b,r=R[30,.5],R[k];W0=series(D['now'],k);print('選んだ形',k,flush=True)
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,np.unique(np.linspace(288,60*276,600).astype(int)).tolist(),chunksize=10)))
    p=float((z<r[1]['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if r[1]['全']>b[1]['全'] and r[3]>b[3] and p>=95 else '通過なし');print('終了')

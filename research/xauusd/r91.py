"""91巡目: 77巡目の組の、売りの側の量。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r65,r76
from r61 import SEG
from r64 import pnl,sh
from r72 import light
A0,A2='2015-04-01','2021-07-01';Q=(0.,.5,1.,1.5)
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,dff,a,b,c,s)),2)
    cut=lambda w,q:np.maximum(w,0)+q*np.minimum(w,0);R={}
    for nm,X in(('時刻',U),('流れ',V)):
        for s,h in(('買い',lambda w:np.maximum(w,0)),('売り',lambda w:np.minimum(w,0))): print(nm,s,'以前',[f('old',h(X['old']),a,b,.0053,True) for a,b in((A0,'2018-07-01'),('2018-07-01',A2))],'2023-26',f('now',h(X['now']),'2023-04-01','2026-12-01'),'21-22',f('22',h(X['22']),'2021-10-01','2023-01-01'),flush=True)
    for a1 in Q:
        for a2 in Q:
            W={k:c[0]*cut(U[k],a1)+c[1]*cut(V[k],a2) for k in D};o=[f('old',W['old'],a,b,.0053,True) for a,b in((A0,'2018-07-01'),('2018-07-01',A2))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');R[a1,a2]=(o,seg,v);print('売りの量 時刻',a1,'流れ',a2,'以前',o,seg,'21-22',v,flush=True)
    for nm,key in(('両方の小さい方',lambda k:min(R[k][0])),('前半だけ',lambda k:R[k][0][0])): k=max(R,key=key);print('選んだ',nm,k,R[k],'★' if R[k][1]['全']>1.8 and R[k][2]>0 else '通過なし')
    print('終了')

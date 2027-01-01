"""80巡目: 79巡目の20通りを選ばず平均した流れと、時刻の形の組。口座まで測る。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r65,r79,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG
from r64 import pnl,sh
from r72 import light
from r73 import band
A0,A2='2015-04-01','2021-07-01'
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')};f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,dff,a,b,c,s)),2)
    V={k:sum(r79.series(D[k],c) for c in r79.C)/len(r79.C) for k in D};q=D['old'];j=(q['ms']>=pd.Timestamp(A0).value//10**6)&(q['ms']<pd.Timestamp(A2).value//10**6)&(q['N']>0);m=float(np.abs(V['old'][j]*q['N'][j]).mean())
    X={b:{k:band(V[k],D[k]['N'],D[k]['st'],b*m) if b else V[k] for k in D} for b in(0,.25)};o={b:f('old',x['old'],A0,A2,.0053,True) for b,x in X.items()};b=max(o,key=o.get);V=X[b]
    print('流れ 幅ごとの以前',o,'選んだ幅',b,{k:f('now',V['now'],'2023-04-01' if k in('最後','全') else a,e) for k,a,e in SEG},'21-22',f('22',V['22'],'2021-10-01','2023-01-01'),flush=True)
    U={k:r65.clock(k,t1) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));z={k:c[0]*U[k]+c[1]*V[k] for k in D};s=sd(z['old'])*252**.5;W={k:x/s for k,x in z.items()}
    seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,e) for k,a,e in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');y=pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.)
    print('組 以前',f('old',W['old'],A0,A2,.0053,True),seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,'年ごと',{int(k):round(sh(u),2) for k,u in y.groupby(y.index.year)},flush=True)
    if seg['全']>1.80:
        import r56;w=W['now'];assert len(w)==len(r56.C) and (np.load(g.R+'rb_sig.npz')['ms']==r56.r23.TS).all();r65.init(w)
        with ProcessPoolExecutor(3,initializer=r65.init,initargs=(w,)) as P: Q=np.array(list(P.map(r65.job,range(500),chunksize=5)),float)
        T=r56.table(r65.job(-1),Q);print(T.round(2).to_string());print('口座の条件',(T.通過=='★').sum(),'21-22プラス',v>0)
    print('終了')

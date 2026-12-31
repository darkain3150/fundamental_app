"""77巡目: 近い戻りで閉じる流れの形と、時刻の形の組。口座まで測る。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r65,r76,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG
from r64 import pnl,sh
from r72 import light
A0,A2='2015-04-01','2021-07-01';K=(0.,.5,1)
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')};f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,dff,a,b,c,s)),2)
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],K) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));z={k:c[0]*U[k]+c[1]*V[k] for k in D};s=sd(z['old'])*252**.5;W={k:x/s for k,x in z.items()}
    seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');y=pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.);y0=pnl(D['now'],np.load(g.R+'rb_sig.npz')['w'],dff,'2023-04-01','2026-12-01',200.);yu,yv=[pnl(D['now'],x['now'],dff,'2023-04-01','2026-12-01',200.) for x in(U,V)]
    print('組 以前',f('old',W['old'],A0,A2,.0053,True),seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,'部品の相関',round(float(yu.corr(yv)),2),'今の組との相関',round(float(y.corr(y0)),2),'今の揺れ/以前',round(float(y.std()*252**.5),2),'年ごと',{int(k):round(sh(u),2) for k,u in y.groupby(y.index.year)},flush=True)
    if seg['全']>1.46:
        import r56;w=W['now'];assert len(w)==len(r56.C) and (np.load(g.R+'rb_sig.npz')['ms']==r56.r23.TS).all();r65.init(w)
        with ProcessPoolExecutor(3,initializer=r65.init,initargs=(w,)) as P: X=np.array(list(P.map(r65.job,range(int(sys.argv[1]) if len(sys.argv)>1 else 500),chunksize=5)),float)
        T=r56.table(r65.job(-1),X);print(T.round(2).to_string());print('口座の条件',(T.通過=='★').sum(),'21-22プラス',v>0)
    print('終了')

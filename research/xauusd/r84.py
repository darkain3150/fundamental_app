"""84巡目: 83巡目の「上限」が口座を下回る理由の切り分け。口座の大きさの決まり(余裕に合わせる)を、同じ日ごとの計算に当てる。決めごとは TICK_RESULTS.md"""
import numpy as np,r65,r76,r83
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
from r72 import light
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,r83.A0,r83.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));W={k:c[0]*U[k]+c[1]*V[k] for k in D};y=pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.)/sd(W['old']);np.save(r65.g.R+'r84_y.npy',y.values);M=[x.values for _,x in y.groupby(y.index.to_period('M'))]
    for v in(8,12,16,20,26):
        f=np.clip((r83.G+7)/7,0,1);f=np.where(r83.G>6,np.minimum(f,.5),f);T=v/252**.5*f
        with ProcessPoolExecutor(4) as E: z=np.array(list(E.map(r83.sim,[(i,M,T) for i in range(1000)],chunksize=50)))
        o=r83.run(y.values,T);print('口座の決まり 揺れ',v,'元の並び',[round(float(x),2) for x in o],'並替 年回数',round(z[:,0].mean(),2),'失格/本',round(z[:,1].mean(),3),'-7%割れ',round(float((z[:,2]<-7).mean()),3),flush=True)
    print('終了')

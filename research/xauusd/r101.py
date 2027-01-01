"""101巡目: 100巡目の形を足した組を口座で測る。決めごとは TICK_RESULTS.md"""
import sys,time,numpy as np,pandas as pd,base,r100,r65,r56,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl,sh
if __name__=='__main__':
    dff,D,U,V,W=base.get();S=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();cs=1/sd(S['old']);z={k:W[k]+cs*S[k] for k in D};s=sd(z['old'])*252**.5;w=z['now']/s;print('照合 1.96',round(sh(pnl(D['now'],w,dff,'2023-04-01','2026-12-01',200.)),3),'今の揺れ/以前',round(float(pnl(D['now'],w,dff,'2023-04-01','2026-12-01',200.).std()*252**.5),2),flush=True)
    d=D['now'];np.savez(g.R+'r101_sig.npz',ms=d['ms'],w=w,st=d['st']);assert len(w)==len(r56.C) and (d['ms']==r56.r23.TS).all();r65.init(w);t=time.time()
    with ProcessPoolExecutor(3,initializer=r65.init,initargs=(w,)) as P: X=np.array(list(P.map(r65.job,range(int(sys.argv[1]) if len(sys.argv)>1 else 500),chunksize=5)),float)
    T=r56.table(r65.job(-1),X);print(T.round(2).to_string());print('秒',round(time.time()-t),'口座の条件',(T.通過=='★').sum());print('終了')

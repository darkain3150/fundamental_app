"""77巡目の組と値段の表を1回だけ作って保存する(以後の巡の準備を短くする)。get() -> dff, D, U, V, W"""
import os,pickle,numpy as np,rb_sig as g
P=g.R+'base.pkl';A0,A2='2015-04-01','2021-07-01'
def get():
    if not os.path.exists(P):
        import r65,r76;from r64 import pnl;from r72 import light
        dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')}
        for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
        U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']))
        pickle.dump((dff,D,U,V,{k:c[0]*U[k]+c[1]*V[k] for k in D}),open(P+'.tmp','wb'));os.replace(P+'.tmp',P)
    return pickle.load(open(P,'rb'))
if __name__=='__main__':
    from r64 import pnl,sh
    dff,D,U,V,W=get();print('照合 1.803:',round(sh(pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.)),3))

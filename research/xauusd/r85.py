"""85巡目: ロットの決め方の上限を、折れ線の大きさの表を直接動かして探す。決めごとは TICK_RESULTS.md"""
import numpy as np,r65,r76,r83
from numba import njit,prange,set_num_threads
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
from r72 import light
ND=np.array([-7.,-6,-5,-3.5,-2,-1,0,1.5,3,4.5,6,7,8]);G=np.linspace(-7,8,1501)
@njit(parallel=True)
def ev(R,T):
    """R: 並べ替えた日ごとの損益(本×日)。戻り: 年回数の平均, 失格/本, -7%割れの割合"""
    n,m=R.shape;h=np.zeros(n);b=np.zeros(n);l=np.zeros(n)
    for k in prange(n):
        e=0.
        for t in range(m):
            e+=max(T[int(round((min(max(e,-7.),8.)+7)*100))]*R[k,t],-3.5)
            if e<-7-1e-9: l[k]=1
            if e<=-10: b[k]+=1;e=0.
            elif e>=8: h[k]+=1;e=0.
    return h.mean()/m*252,b.mean(),l.mean()
def mats(y,s,n):
    M=[x.values for _,x in y.groupby(y.index.to_period('M'))];r=np.random.default_rng(s);D=len(y);return np.array([np.concatenate([M[i] for i in r.integers(0,len(M),2*len(M))])[:D] for _ in range(n)])
def search(R,seed):
    r=np.random.default_rng(seed);f=np.clip((ND+7)/7,0,1);p=20/252**.5*np.where(ND>6,np.minimum(f,.5),f);p[0]=0.;best=-1.
    for it in range(1500):
        q=p.copy() if it==0 else p*np.exp(r.normal(0,.3 if it<600 else .12,len(p))*(r.random(len(p))<.3));q=np.clip(q,0,8);a,b,l=ev(R,np.interp(G,ND,q));v=a if b==0 and l<=.005 else -1.
        if v>best: best,p=v,q
    return p,best
if __name__=='__main__':
    set_num_threads(4);dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,r83.A0,r83.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));W={k:c[0]*U[k]+c[1]*V[k] for k in D};s=sd(W['old'])
    Y={'以前':pnl(D['old'],W['old'],dff,r83.A0,r83.A2,.0053,True)/s,'2023-26':pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.)/s,'21-22':pnl(D['22'],W['22'],dff,'2021-10-01','2023-01-01',200.)/s};TE={k:mats(y,999,4000) for k,y in Y.items()}
    f=np.clip((G+7)/7,0,1);T0=20/252**.5*np.where(G>6,np.minimum(f,.5),f);print('口座の決まり(揺れ20)',{k:[round(float(x),3) for x in ev(R,T0)] for k,R in TE.items()},flush=True)
    for src in('以前','2023-26'):
        R=mats(Y[src],1,1000)
        for seed in range(3): p,b=search(R,seed);T=np.interp(G,ND,p);print('求めた期間',src,'種',seed,'求めた値',round(b,2),{k:[round(float(x),3) for x in ev(Q,T)] for k,Q in TE.items()},'表',dict(zip(ND.tolist(),p.round(2).tolist())),flush=True)
    print('終了')

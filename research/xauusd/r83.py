"""83巡目: 82巡目のやり直し。1日の損失が -3.5% で切れる置き方でロットの決め方の上限を測る。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r65,r76
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
from r72 import light
A0,A2='2015-04-01','2021-07-01';LO,HI,DX=-7.,8.,.1;G=np.round(np.arange(LO,HI+DX/2,DX),1);AC=np.r_[0,np.geomspace(.02,8,60)]
def solve(r):
    """r=日ごとの損益%(大きさ1)。1日あたりの到達回数を最大にする大きさの表"""
    v,c=np.unique(np.round(r,3),return_counts=True);p=c/c.sum();wr=-v.min();n=len(G);z=int(np.argmin(abs(G)));P=[]
    for a in AC:
        X=G[:,None]+np.maximum(a*v[None,:],-3.5);ok=G-min(a*wr,3.5)>=LO-1e-9;hit=X>=HI-1e-9;u=(np.clip(X,LO,HI)-LO)/DX;i=np.minimum(np.floor(u+1e-9).astype(int),n-2);f=np.clip(u-i,0,1);M=np.zeros((n,n));R=(hit*p).sum(1);q=np.where(hit,0,1)*p
        for s in range(n): np.add.at(M[s],i[s],q[s]*(1-f[s]));np.add.at(M[s],i[s]+1,q[s]*f[s])
        M[:,z]+=R;P.append((M,R,ok))
    M=np.array([x[0] for x in P]);R=np.array([x[1] for x in P]);ok=np.array([x[2] for x in P]);h=np.zeros(n);g=0.
    for t in range(200000):
        Q=np.where(ok,R+M@h,-np.inf);nh=Q.max(0);d=nh-h;h=.5*h+.5*nh;h-=h[z]
        if t%50==0 and d.max()-d.min()<1e-9: break
    return AC[Q.argmax(0)],float(d.mean()*252)
def run(r,T):
    e=0.;hit=fail=0;lo=0.;worst=0.
    for x in r:
        a=T[min(max(int(round((e-LO)/DX)),0),len(G)-1)];y=max(a*x,-3.5);e+=y;lo=min(lo,e);worst=min(worst,y)
        if y<=-5 or e<=-10: fail+=1;e=0.
        elif e>=HI: hit+=1;e=0.
    return hit/len(r)*252,fail,lo,worst
def sim(a):
    s,M,T=a;q=np.random.default_rng(s).integers(0,len(M),len(M));return run(np.concatenate([M[i] for i in q]),T)
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));W={k:c[0]*U[k]+c[1]*V[k] for k in D};s=sd(W['old'])
    Y=dict(以前=pnl(D['old'],W['old'],dff,A0,A2,.0053,True)/s,now=pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.)/s);Y['22']=pnl(D['22'],W['22'],dff,'2021-10-01','2023-01-01',200.)/s   # 大きさ1=以前の期間の1日の揺れ1%
    for k,y in Y.items(): print(k,'日数',len(y),'シャープ',round(float(y.mean()/y.std()*252**.5),2),'揺れ',round(float(y.std()),2),'最悪日',round(float(y.min()),2),'最良日',round(float(y.max()),2),flush=True)
    for src in('以前','now'):
        T,g=solve(Y[src].values);print('\n求めた期間',src,'理論の年回数',round(g,2),'大きさの表',{float(G[i]):round(float(T[i]),2) for i in range(0,len(G),10)},flush=True)
        for k,y in Y.items():
            M=[x.values for _,x in y.groupby(y.index.to_period('M'))]
            with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(sim,[(i,M,T) for i in range(2000)],chunksize=50)))
            o=run(y.values,T);print('  当てた期間',k,'元の並び',[round(float(x),2) for x in o],'並替 年回数',round(z[:,0].mean(),2),'下位10%',round(float(np.quantile(z[:,0],.1)),2),'失格/本',round(z[:,1].mean(),3),'-7%割れの割合',round(float((z[:,2]<-7).mean()),3),flush=True)
    print('終了')

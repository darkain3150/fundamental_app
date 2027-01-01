"""97巡目: 平均の買値を割った後の投げに売る。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,base,ext2
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
@njit
def one(C,N,cm,M,H):
    n=len(C);w=np.zeros(n);up=0;p=0.;lo=0.;age=0;k=0;hold=0
    for i in range(n-1):
        if i<M*276 or N[i]<=0: continue
        if p<0:
            hold+=1
            if C[i]<lo: lo=C[i];age=0
            else: age+=1
            if age>=H*12 or C[i]>cm[i]: p=0.
        elif C[i]<cm[i] and up>=M*138: p=-1/N[i];lo=C[i];age=0;k+=1
        up=up+1 if C[i]>cm[i] else 0
        w[i+1]=p
    return w,k,hold
def make(d):
    C=d['C'].astype(float);N=np.nan_to_num(d['N']).astype(float);cs=np.r_[0,np.cumsum(C)];S=np.zeros(len(C));K=[]
    for M in(5,10,20):
        m=M*276;cm=np.zeros(len(C));cm[m-1:]=(cs[m:]-cs[:-m])/m
        for H in(6,12,24): w,k,h=one(C,N,cm,M,H);S+=w/9;K.append((M,H,k,round(h/12/max(k,1),1)))
    return S,K
if __name__=='__main__':
    dff,D,U,V,W=base.get();ext2.dff,ext2.D=dff,D;G={k:make(D[k]) for k in D};S={k:G[k][0] for k in D}
    for k in D: print(k,'(M,H,回数,平均の保有時間)',G[k][1],'売っている時間',round(float((S[k]<0).mean()),3))
    sd=lambda w:pnl(D['old'],w,dff,ext2.A0,ext2.A2,.0053,True).std();cu,cv,cs=1/sd(U['old']),1/sd(V['old']),1/sd(S['old'])
    assert np.allclose(W['now'],cu*U['now']+cv*V['now'])
    o,seg,v=ext2.rep('1 単独',S);b=ext2.rep('元の組',W);T2={k:cu*U[k]+cv*np.maximum(V[k],0)+cs*S[k] for k in D};T3={k:W[k]+cs*S[k] for k in D};R={2:ext2.rep('2 流れの売りと入れ替え',T2),3:ext2.rep('3 足す',T3)}
    q=[pnl(D['now'],x,dff,'2023-04-01','2026-12-01',200.) for x in(S['now'],W['now'])];print('1と組の相関',round(float(q[0].corr(q[1])),2));j=max(R,key=lambda i:min(R[i][0]));r=R[j];print('選んだ',j,'★' if r[0][0]>b[0][0] and r[0][1]>b[0][1] and r[1]['全']>b[1]['全'] and r[2]>b[2] else '通過なし')
    ext2.W0=S['now'];L=np.linspace(5*276,250*276,800).astype(int).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(ext2.rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('1 ずらした比較 中央',round(float(np.median(z)),2),'順位',round(p,1),'★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')

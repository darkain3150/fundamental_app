"""2026年の確かめ(残り>0、候補2への差>0、元と5分遅れの両方)を、本当の年率がSの形がどれだけ通るか。2026年は使わない。案2と候補2の 2021-10〜2025年の日ごとの損益から、平均を引いて S を足し、5日の塊で11か月分を引き直す"""
import numpy as np,recent as r
m=r.patch();import case188 as k8
C=[];Y=[[],[]]
for S in'AB':
    d=m.bars(S);g=m.engine.Side(m.engine.W+S+'.npz');B=k8.Base(S,d,g);R=k8.sig(B,2,5);C.append(np.c_[g.c,g.h][g.wk])
    for q in(0,1):
        if q:
            for k in('sg','sd'): R[k]=np.r_[np.zeros(1,R[k].dtype),R[k][:-1]]
        Y[q].append(k8.go(B,R)[0][g.wk])
X=np.concatenate(C);Y=np.c_[np.concatenate(Y[0]),np.concatenate(Y[1])];A=np.c_[np.ones(len(X)),X];b=np.linalg.lstsq(A,Y,rcond=None)[0];E=Y-X@b[1:];E-=E.mean(0);sd=E.std(0);sc,sy=X[:,0].std(),Y.std(0);rng=np.random.default_rng(204);n=237;sh=lambda v:v.mean(0)/v.std(0)*252**.5
print('元と5分遅れの相関',round(float(np.corrcoef(E.T)[0,1]),3),'日',len(X))
i=rng.integers(0,len(X)-5,(20000,n//5+1));i=(i[...,None]+np.arange(5)).reshape(20000,-1)[:,:n]
c=X[i,0];bx=np.einsum('sdk,kq->sdq',X[i],b[1:]);e=E[i]
for S in(0,.5,1,1.5,2,3):
    y=e+S/252**.5*sd;f=lambda v:v.mean(1)/v.std(1);res=y.mean(1)>0;t=c[...,None]/sc+.5*(y+bx)/sy;gn=f(t)>f(c)[:,None];print('本当の年率',S,'通る割合',round(float((res&gn).all(1).mean()),3),'残りだけ',round(float(res.all(1).mean()),3),flush=True)
for z in(1,1.5,2): print('残りの÷誤差',z,'以上なら 力0',round(float(((e.mean(1)/e.std(1)*n**.5)>z).all(1).mean()),3),'年率1.5',round(float((((e+1.5/252**.5*sd).mean(1)/e.std(1)*n**.5)>z).all(1).mean()),3))

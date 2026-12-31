import numpy as np
from numba import njit
# 必要なシャープ: 年3回=平均24%/年。日ごとの正規乱数、余裕に合わせる/一定、失格 日次5%・全体10%
@njit
def go(sr,vol,mode,N,seed):
    np.random.seed(seed);mu=sr*vol/252;sd=vol/252**.5;hit=0;bad=0;days=0
    for _ in range(N):
        B=100.;d=0
        while d<252*20:
            d+=1;f=1. if mode==0 else min(1.,max(0.,(B/100-.93)/.07));x=f*(mu+sd*np.random.normal())
            if x<-5 or B+x<90: bad+=1;break
            B+=x
            if B>=108: hit+=1;break
        days+=d
    return hit/(days/252),bad/N*100,hit/N*100
for sr in(1,1.25,1.5,1.75,2,2.5,3):
    for m in(0,1):
        print(sr,'余裕' if m else '一定',' '.join(f'vol{v}: {a:.1f}回/年 失格{b:.1f}%' for v in(8,10,12,15,20) for a,b,c in[go(sr,v,m,20000,1)]))

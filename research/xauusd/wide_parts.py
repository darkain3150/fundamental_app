"""wide.py の bases と keep(1時間足以外でも読めるように分けたもの。中身は同じ)。"""
import numpy as np,pandas as pd
CUT=['2024-01-01','2024-07-01','2025-01-01','2025-07-01']
def bases(p):
    """値段の水準(終値から離れ過ぎないもの)と、状態の量。どちらも足の確定時点の値だけ。"""
    c=p.b.F['c'];a=p.b.F['a'];k=(p.dn>=0)&p.b.ok;Lv={};Sc={}
    for n,v in p.G.items():
        if not isinstance(v,np.ndarray) or v.shape!=(p.n,) or v.dtype.kind not in 'fib': continue
        v=v.astype(float);x=v[k]
        if np.isnan(x).mean()>.2 or n in('i0','i1','bar','utc','c','um'): continue
        z=np.nanmedian(np.abs(v[k]-c[k])/a[k])
        if z<15: Lv[n]=v
        elif np.nanmedian(np.abs(x))<100 and len(np.unique(x[~np.isnan(x)]))>=5: Sc[n]=v
    return Lv,Sc
def keep(D,p):
    """束ごと・期間ごとの、全部を均等 / 8通りすべて黒字だけ均等。返り値=期間×2×日。選ぶのに使うのは CUT より前だけ"""
    R=np.zeros((4,2,len(p.ds)),np.float32);n=[]
    for k in range(4):
        nd=int((p.ds<pd.Timestamp(CUT[k])).sum());t=D[:,:,:nd].sum(2);z=(t>0).all(1)&((D[:,:,:nd]!=0).sum(2).min(1)>=3*nd/21);n.append(int(z.sum()));R[k,0]=D.mean((0,1))
        if z.any(): R[k,1]=D[z].mean((0,1))
    return R,n

"""週次・日次の外部データから作る値(-1〜1)を、①単独 ②77巡目の組の確度の調整 の2通りで測る(92巡目から共通)"""
import sys,numpy as np,pandas as pd,rb_sig as g,base
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG
from r64 import pnl,sh
A0,A2='2015-04-01','2021-07-01'
def bars(D,Z):
    """Z: 使い始めるセッションの日の名前 → 値。10日より古い値は使わない"""
    d=(g.ny(D['ms'])+pd.Timedelta('7h')).normalize();d=pd.DatetimeIndex(d.tz_localize(None) if d.tz is not None else d);i=np.searchsorted(Z.index.values,d.values,side='right')-1;v=np.where(i>=0,Z.values[np.maximum(i,0)],np.nan);old=(d.values-Z.index.values[np.maximum(i,0)])>np.timedelta64(10,'D');return np.where(old,np.nan,v)
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,dff,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
def rep(nm,W):
    o=[f('old',W['old'],a,b,.0053,True) for a,b in((A0,'2018-07-01'),('2018-07-01',A2))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');print(nm,'以前',o,seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,flush=True);return o,seg,v
def run(Z,fav):
    """Z: 値の列。fav: +1=値の向きに持つ、-1=反対に持つ"""
    global dff,D,W0
    dff,D,U,V,W=base.get();B={k:bars(D[k],Z) for k in D}
    for k in D: b=B[k];print(k,'値なしの割合',round(float(np.isnan(b).mean()),3),'平均',round(float(np.nanmean(b)),2),'0.5超',round(float((b>.5).mean()),2),'-0.5未満',round(float((b<-.5).mean()),2))
    N={k:np.where(D[k]['N']>0,D[k]['N'],np.inf) for k in D};S={k:fav*np.nan_to_num(B[k])/N[k] for k in D}
    rep('逆側(合否に使わない)',{k:-S[k] for k in D});o,seg,v=rep('1 単独',S);W0=S['now'];L=np.linspace(5*276,250*276,800).astype(int).tolist()
    bo,bs,bv=rep('元の組',W);M={k:W[k]*(1-np.maximum(-fav*np.nan_to_num(B[k])*np.sign(W[k]),0)) for k in D};mo,ms,mv=rep('2 確度の調整',M);q=[pnl(D['now'],x,dff,'2023-04-01','2026-12-01',200.) for x in(W0,W['now'])];print('1と組の相関',round(float(q[0].corr(q[1])),2),'2の判定','★' if mo[0]>bo[0] and mo[1]>bo[1] and ms['全']>bs['全'] and mv>bv else '通過なし',flush=True)
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('1 ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1),'★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')

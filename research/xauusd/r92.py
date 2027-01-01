"""92巡目: 先物の建玉の混み具合。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r65,r76,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG
from r64 import pnl,sh
from r72 import light
A0,A2='2015-04-01','2021-07-01'
def crowd():
    x=pd.read_csv(g.R+'cot92.csv',parse_dates=[0]);x.columns=['d','n','oi','l','s'];v=(x.l-x.s)/x.oi;z=((v-v.rolling(156).mean())/v.rolling(156).std()).clip(-2,2)/2;z[(x.d>='2025-09-30')&(x.d<'2026-01-01')]=np.nan
    return pd.Series(z.values,index=x.d+pd.Timedelta('8D'))   # ニューヨーク17時区切りの日の名前。火曜+8日=翌週の火曜18:00から
def bars(D,Z):
    d=(g.ny(D['ms'])+pd.Timedelta('7h')).normalize();d=pd.DatetimeIndex(d.tz_localize(None) if d.tz is not None else d);i=np.searchsorted(Z.index.values,d.values,side='right')-1;v=np.where(i>=0,Z.values[np.maximum(i,0)],np.nan);old=(d.values-Z.index.values[np.maximum(i,0)])>np.timedelta64(10,'D');return np.where(old,np.nan,v)
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,dff,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
def rep(nm,W):
    o=[f('old',W['old'],a,b,.0053,True) for a,b in((A0,'2018-07-01'),('2018-07-01',A2))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');print(nm,'以前',o,seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,flush=True);return o,seg,v
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')};Z=crowd()
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));W={k:c[0]*U[k]+c[1]*V[k] for k in D};B={k:bars(D[k],Z) for k in D}
    for k in D: b=B[k];print(k,'値なしの割合',round(float(np.isnan(b).mean()),3),'混み具合 平均',round(float(np.nanmean(b)),2),'買いに混む(0.5超)',round(float((b>.5).mean()),2),'売りに混む',round(float((b<-.5).mean()),2))
    N={k:np.where(D[k]['N']>0,D[k]['N'],np.inf) for k in D};S={k:-np.nan_to_num(B[k])/N[k] for k in D}
    rep('続く側',{k:-S[k] for k in D});o,seg,v=rep('1 反対側',S);W0=S['now'];L=np.linspace(5*276,250*276,800).astype(int).tolist()
    bo,bs,bv=rep('元の組',W);M={k:W[k]*(1-np.maximum(np.nan_to_num(B[k])*np.sign(W[k]),0)) for k in D};mo,ms,mv=rep('2 確度の調整',M);q=[pnl(D['now'],x,dff,'2023-04-01','2026-12-01',200.) for x in(W0,W['now'])];print('1と組の相関',round(float(q[0].corr(q[1])),2),'2の判定','★' if mo[0]>bo[0] and mo[1]>bo[1] and ms['全']>bs['全'] and mv>bv else '通過なし',flush=True)
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('1 ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1),'★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')

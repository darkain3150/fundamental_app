"""88巡目: 上げの揺れと下げの揺れの差(5分足)。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
def make(D):
    """続く側の大きさ(差の大きい向き)。18時(ニューヨーク)から次の日の17時までを1日として、翌日に持つ"""
    d=(g.ny(D['ms'])+pd.Timedelta('7h')).normalize();u,iv=np.unique(d.values,return_inverse=True);C=D['C'];r=np.r_[0,np.diff(C)];r[np.r_[True,np.diff(D['ms'])>1800000]]=0.   # 休場をまたぐ動きは入れない
    a=pd.Series(np.bincount(iv,np.where(r>0,r*r,0.)));b=pd.Series(np.bincount(iv,np.where(r<0,r*r,0.)));z=0
    for n in(1,5,20):
        x=(a.rolling(n).sum()-b.rolling(n).sum())/(a+b).rolling(n).sum();y=x/x.rolling(250,min_periods=60).std();z=z+np.clip(y,-2,2)/6
    w=np.nan_to_num(z.shift().values)[iv];return np.nan_to_num(w/np.where(D['N']>0,D['N'],np.nan)),len(u)
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,DF,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')};G={k:make(D[k]) for k in D};print('日数',{k:G[k][1] for k in G});R={}
    for nm,s in(('続く側',1),('戻る側(出典の向き)',-1)):
        W={k:s*G[k][0] for k in D};o=[f('old',W['old'],a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');print(nm,'以前',o,seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,flush=True)
    W0=W['now'];i=(D['now']['ms']>=pd.Timestamp('2023-04-01').value//10**6);print('買い・売りの時間',round(float((W0[i]>0).mean()),2),round(float((W0[i]<0).mean()),2))
    q=np.load('/tmp/claude-0/s/775658199698/scratchpad/r77_sig.npz');a=[pnl(D['now'],w,DF,'2023-04-01','2026-12-01',200.) for w in(W0,q['w'])];print('77巡目の組との相関',round(float(a[0].corr(a[1])),2),flush=True)
    L=np.unique(np.linspace(276,60*276,int(sys.argv[1]) if len(sys.argv)>1 else 3000).astype(int)).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')

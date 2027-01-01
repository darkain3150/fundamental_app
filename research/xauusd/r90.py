"""90巡目: 値段の折り返し(方向の変化)で数える時間。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
DS=(.25,.5,1.,2.,4.);SIG='/tmp/claude-0/s/775658199698/scratchpad/r77_sig.npz'
@njit
def dc(C,N,d):
    """d×値幅の折り返しごとに向きを決める。戻り: 続く側の持ち高, 戻る側の持ち高, 折り返しの数"""
    n=len(C);o=np.zeros(n);v=np.zeros(n);s=0;ex=C[0];W=0.;k=0;u=0;ref=C[0]
    for i in range(n):
        if N[i]<=0: continue
        t=d*N[i]
        if s==0: s=1;ex=C[i];W=N[i];ref=C[i]
        if (C[i]-ex)*s>0: ex=C[i]
        if (ex-C[i])*s>=t: s=-s;ex=C[i];ref=C[i];W=N[i];k+=1;u=0      # 折り返しの確定。戻る側はここで閉じる
        while u<3 and (C[i]-ref)*s>=(u+1)*t: u+=1                      # 行き過ぎが d 進むごとに反対へ1段(3段まで)
        o[i]=s/W;v[i]=-s*u/3/W
    return o,v,k
def make(D):
    N=np.nan_to_num(D['N']).astype(float);X=[dc(D['C'],N,d) for d in DS];g=lambda z:np.r_[0.,z[:-1]]   # 足の終わりで決め、次の足の始まりで約定
    return g(sum(x[0] for x in X)/5),g(sum(x[1] for x in X)/5),[x[2] for x in X]
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,DF,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')};G={k:make(D[k]) for k in D};print('折り返しの数',{k:G[k][2] for k in D});q=np.load(SIG)['w'];base=pnl(D['now'],q,DF,'2023-04-01','2026-12-01',200.);R={}
    for nm,i in(('続く側',0),('戻る側(出典の向き)',1)):
        o=[f('old',G['old'][i],a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))];seg={k:f('now',G['now'][i],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',G['22'][i],'2021-10-01','2023-01-01');r=pnl(D['now'],G['now'][i],DF,'2023-04-01','2026-12-01',200.);print(nm,'以前',o,seg,'費用0',f('now',G['now'][i],'2023-04-01','2026-12-01',0.),'21-22',v,'77との相関',round(float(r.corr(base)),2),flush=True);R[i]=(o,seg,v)
    k=max(R,key=lambda i:min(R[i][0]));o,seg,v=R[k];W0=G['now'][k];print('選んだ側',k,flush=True)
    L=np.unique(np.linspace(276,60*276,int(sys.argv[1]) if len(sys.argv)>1 else 1500).astype(int)).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')

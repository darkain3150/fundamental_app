"""T011 箱の全建玉を1本の差し引き持ち高にまとめて売買する。反対向きの建玉のコストが消える。日次シャープ(年率)で比べる。"""
from logics import L
import numpy as np,pandas as pd,os,sys
S=os.environ['XAU_WORK']+'/';g=np.load(S+'grid.npz');o=g['o'];t=pd.DatetimeIndex(g['t']);dp=np.r_[np.diff(o),0.];day=t.normalize();dp[np.r_[np.diff(day.values).astype(np.int64)!=0,True]]=0.   # 日をまたぐ変化は持たない
sg=np.array([1 if x[0]=='B' else -1 for x in L]);ds=pd.factorize(day)[0];D=pd.DatetimeIndex(sorted(set(day)));V=[(tf,v) for tf in(5,15,60) for v in(0,1)]
vol=pd.Series(np.abs(dp)).rolling(96*5,min_periods=96).mean().shift().values   # 値幅でそろえる
def daily(x): return np.bincount(ds,x,len(D))
def pnl(p,cost=.2,band=0.):
    """p=目標持ち高(その足の始値で合わせる)。band=目標との差がこの割合を超えた時だけ動く。"""
    p=np.nan_to_num(p)
    if band:
        u=np.nanstd(p)*band;q=np.zeros(len(p));c=0.
        for i in range(len(p)):
            if p[i]==0 or abs(p[i]-c)>u: c=p[i]
            q[i]=c
        p=q
    return daily(p*dp-np.abs(np.diff(np.r_[0.,p]))*cost)
def sh(x,m): x=x[m];return x.mean()/x.std()*252**.5 if x.std()>0 else np.nan
Y={'23':D.year==2023,'24':D.year==2024,'25':D.year==2025}
def show(nm,p,**k):
    a,b=pnl(p,0.),pnl(p,**k);print(f"{nm:34s} "+' '.join(f"{y} {sh(a,m):+.2f}/{sh(b,m):+.2f}" for y,m in Y.items())+f"  建玉ありの足{(np.abs(np.nan_to_num(p))>0).mean()*100:.0f}% 1日の売買回転{np.abs(np.diff(p)).sum()/np.abs(p).mean()/len(D):.1f}")
if __name__=='__main__':
    print('コスト前/コスト後の年率シャープ');hr=(t.hour>=2)&(t.hour<21)
    show('比較 常に買い(同じ時間帯)',hr/np.nan_to_num(vol,nan=np.inf))
    for tf,v in V:
        M=np.load(S+f'pos_{tf}_{v}.npy')
        for nm,k in(('買',sg>0),('売',sg<0),('差引',sg!=0)):
            p=M[:,k].sum(1);show(f'TF{tf} 版{v} {nm}',p)
            if nm=='差引': show(f'TF{tf} 版{v} {nm} 帯1.0',p,band=1.)
        # 買いの多さが平均より多い時だけ買う/少ない時は売る(上昇への偏りを除いた形)
        p=M.sum(1);e=pd.Series(np.where(hr,p,np.nan)).rolling(96*20,min_periods=500).mean().shift().values;show(f'TF{tf} 版{v} 平均との差',np.where(hr,p-e,0.),band=1.)

"""T002 口座での割引効果が、スコアの時期をずらした偶然の割引より大きいか(探索的)"""
from regime import *
from port import go
import warnings;warnings.simplefilter('ignore')
A=Data('2025-12-31 23:59');D=A.D;f=scores(D);e=signals(A);ix=D.index.get_indexer(pd.DatetimeIndex(A.t[e.ei]).normalize());rng=np.random.default_rng(2)
C=dict(A=dict(risk=(.005,.005,.005,0,0),lock=0.),B=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021))
def m(v,p):
    r=go(A,e,dlim=.03,tlim=.065,mult=pd.Series(np.where(v[ix]*e.d.values<0,.5,1.),e.index),**p);T=r['T'].pnl;return r['m'].mean()*100,r['mdd']*100,T[T>0].sum()/-T[T<0].sum(),r['m'].mean()/r['mdd'],(r['m']>=.02).sum()
for n,p in C.items():
    for c in('L2','TOTAL'):
        v=f[c].values;a=m(v,p);N=np.array([m(np.r_[v[:60],np.roll(v[60:],rng.integers(20,len(v)-80))],p) for _ in range(150)])
        print(n,c,'実際 月平均%.2f DD%.1f PF%.2f 月平均/DD%.3f 達成%d'%a,'| 偶然の中央値 '+' '.join('%.2f'%x for x in np.median(N,0)),'| 実際以上の割合 PF%.3f 月平均/DD%.3f'%((N[:,2]>=a[2]).mean(),(N[:,3]>=a[3]).mean()))

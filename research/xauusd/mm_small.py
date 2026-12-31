"""登録外の追加: 単位を小さくした時、月2%の頻度が上がるか。平均賭け額をそろえた等倍と比べる。"""
import sys
from mm_coin import *
e=float(sys.argv[1]);c=.0103
for u in(.0005,.001,.0015):
    for k,n in((2,'分解MC'),(3,'分解管理MC')):
        r=sim(k,.5-c+e,u,.03,True,8000,1);v=r[7]*u;f=sim(0,.5-c+e,v,.03,True,8000,1)
        for q,a,uu in((n,r,u),('　同額の等倍',f,v)): T=a[5]*100;print(f"優位+{e*100:.0f}% 単位{uu*100:.3f}% {q:8s} 売買不能{a[1]*100:5.1f} 月2%達成{a[2]*100:5.1f} 全月{a[3]*100:4.1f} 連続破棄{a[4]*100:5.1f} | 平均{T.mean():+6.2f} 中央{np.median(T):+6.2f} 下位5%{np.percentile(T,5):+5.1f}")

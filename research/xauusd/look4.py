"""T018 先読みの検査。"""
import warnings;warnings.filterwarnings('ignore')
from feat4 import *
def g(e): A=Data(e);F=feats(A);return F,feats4(A,F)
Fa,Xa=g('2025-12-31 23:59');bad={}
for e in('2024-03-13 15:59','2025-06-19 11:59'):
    Fb,Xb=g(e);n=len(Fb['c'])
    for k in Xb:
        x,y=np.asarray(Xa[k],float)[:n],np.asarray(Xb[k],float);d=~(np.isclose(x,y,atol=1e-6,rtol=1e-9)|(np.isnan(x)&np.isnan(y)))
        if d.any(): bad[k,e]=(int(d.sum()),str(Fa['t'][np.flatnonzero(d)[0]]))
print('状態量',len(Xa),'不一致',bad)

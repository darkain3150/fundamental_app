"""R16 に必要なシャープ(独立な正規分布の楽観的仮定、36か月)。月平均がちょうど2%/3%になるロットとした時に、連続の破棄条件を避けられる確率。"""
import numpy as np
from math import sqrt
rng=np.random.default_rng(0);z=rng.standard_normal((200000,36))
print('年率シャープ: 月次変動 | 連続なし(原文どおり) / 連続なし(混在含む)');
for mu in(.02,.03):
    for S in(2,3,4,5,6,8):
        v=mu*sqrt(12)/S;m=mu+v*z;n=m<0;q=(m>=0)&(m<.01);b=n|q;a=(n[:,1:]&n[:,:-1])|(q[:,1:]&q[:,:-1])
        print(f'平均{mu*100:.0f}% S{S}: {v*100:.2f}% | {(~a.any(1)).mean()*100:5.1f}% / {(~(b[:,1:]&b[:,:-1]).any(1)).mean()*100:5.1f}%')

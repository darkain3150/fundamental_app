"""8.5割に必要なシャープ。日次損益が独立な正規分布という楽観的な仮定(実際は裾が厚い)。月初比2.1%で停止、内部上限-6.5%で停止、+10%で月初に戻す。"""
import numpy as np
rng=np.random.default_rng(0);n=3000;M=36;K=21;SUB=6
print('年率シャープ | 月次変動ごとの 達成率% / 36か月以内に-6.5%到達% / 36か月すべて達成%')
for S in(0,1,2,3,4,5,6,8):
    o=f'{S:3d} |'
    for v in(.01,.015,.02,.03,.04):
        eq=np.zeros(n);dead=np.zeros(n,bool);hit=np.zeros((n,M),bool);z=rng.standard_normal((M,K*SUB,n)).astype(np.float32)
        for m in range(M):
            eq=np.where(eq>=.1,0,eq);s=eq.copy();lk=np.zeros(n,bool)
            for t in range(K*SUB):
                a=~lk&~dead;eq=eq+a*(S/12**.5*v/(K*SUB)+v/(K*SUB)**.5*z[m,t]);dead|=eq<=-.065;lk|=(eq-s)>=.021*(1+s)
            hit[:,m]=lk
        o+=f'  {v*100:.1f}%: {hit.mean()*100:3.0f}/{dead.mean()*100:3.0f}/{hit.all(1).mean()*100:3.0f}'
    print(o)

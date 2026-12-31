"""R15/R16 の判定。"""
import numpy as np
def crit(m):
    m=np.asarray(m,float);n=m<0;z=(m>=0)&(m<.01);p=lambda a,b:int((a[1:]&b[:-1]).sum())
    return dict(rate=(m>=.02).mean(),mean=m.mean(),neg2=p(n,n),low2=p(z,z),mix=p(n|z,n|z))
def txt(m):
    c=crit(m);x=c['neg2']+c['low2'];line=c['rate']==1 or c['rate']>=.85 or c['mean']>=.02
    return f"達成{c['rate']*100:3.0f}% 平均{c['mean']*100:+.2f}% マイナス連続{c['neg2']} 0.x%連続{c['low2']} 混在含む{c['mix']} → {'破棄(連続)' if x else '一考の候補' if line else '破棄(水準未達)'}"

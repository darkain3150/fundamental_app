"""187巡目の追加: 同じ切り替えを主要7組へ。決めごとは ../xauusd/TICK_RESULTS.md"""
import sys,os,numpy as np,pandas as pd
sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../xauusd/mine'];import regime187 as r,mtf184 as M
def job(S):
    d=[M.pair(j,S) for j in range(7)];D=pd.concat([r.daily(q.ms.values,q.c.values) for q in d],axis=1,keys=M.fx.PAIR).dropna();o={}
    for j in range(7):
        p=r.P(S,d[j],(D,D.iloc[:,j]));w=p.at(p.f)
        for t in'tr':
            for i in(0,1): o[j,t,i]=p.go(t,w==i)[1].p.values
    return o
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as Q: R=list(Q.map(job,'AB'))
    for t,k in(('t','トレンド用'),('r','レンジ用')):
        c=lambda o,i,J=range(7): np.concatenate([o[j,t,i] for j in J]);m=[[c(o,i).mean() for i in(1,0)] for o in R];g=1 if t=='t' else -1
        se=[(c(o,1).var()/len(c(o,1))+c(o,0).var()/len(c(o,0)))**.5 for o in R]
        print(k,'回数 続く・行き来',[[len(c(o,i)) for i in(1,0)] for o in R],'1回(N)',[[round(float(x),4) for x in y] for y in m],'切り替えの価値',[round(float((y[0]-y[1])*g),4) for y in m],'誤差(独立と見た時)',[round(float(x),3) for x in se],'組ごと',[[round(float((c(o,1,[j]).mean()-c(o,0,[j]).mean())*g),3) for j in range(7)] for o in R])

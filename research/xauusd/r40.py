"""40巡目: 今の組の配分を前日までの値で変える。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r13,r15,r32
from r26 import *
n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);A,B=r15.day(n(R0)),r15.day(n(grid(r3,b3)[0]));assert (A.index==B.index).all();T=A+B
N=r15.day(np.zeros(len(ts)))*0;v=pd.Series(r13.N,index=pd.DatetimeIndex(pd.to_datetime(M.day.values))).groupby(level=0).first().reindex(N.index,method='ffill')
i1=pd.Series(1.,N.index)
md=v.rolling(250,min_periods=120).median();w1=(v/md).clip(.5,2).fillna(1).shift(1).fillna(1)
half=lambda x,k:pd.Series(np.where(x.rolling(k,min_periods=k).sum()<0,.5,1.),x.index).shift(1).fillna(1)
F={'荒い時に大きく':(w1,w1),'組が悪い時に半分':(half(T,60),)*2,'弱い側を半分':(half(A,120),half(B,120))}
def mix(w,j=0): s=lambda x:x.shift(j).fillna(1);return A*s(w[0])+B*s(w[1])
if __name__=='__main__':
    b=f(T);bs=(sh(cut(T)));print('今の組',b,'日数',len(T))
    for k,w in F.items():
        y=mix(w);g=f(y);X=np.array([(sh(cut(z)),sh(z)) for z in(mix(w,j) for j in range(1,201))]);p=(X[:,0]<sh(cut(y))).mean();ok=all(g[z]>b[z] for z in('選1','選2','全')) and p>=.95 and sum(g[z]>b[z] for z in('確1','確2','最後'))>=2
        print(k,g,'順位',round(p*100,1),round((X[:,1]<sh(y)).mean()*100,1),'重みの平均',[round(x.mean(),2) for x in w],'1でない日',[int((x!=1).sum()) for x in w],'★' if ok else '')
    print('終了')

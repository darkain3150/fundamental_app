"""average pips of winners / losers for the frozen candidate"""
from port import *
M,F,E,X=ctx();m,l=run(M,[sig(M,F,E,X,'unwind',1.8,'none','dip','more')],[MG['tight']]);p=(l[:,2]%28).astype(int);x=l[:,4]/M.pip[p];mo=M.t[l[:,0].astype(int)].month;j=np.array(['JPY' in PAIRS[i] for i in p])
def f(n,k):y=x[k];w,s=y[y>0],y[y<=0];print(f'{n:8s} n {len(y)} win {100*len(w)/len(y):.1f}% avg win {w.mean():+.1f} avg loss {s.mean():+.1f} ratio {-w.mean()/s.mean():.2f} avg {y.mean():+.1f} PF {-w.sum()/s.sum():.2f}')
f('all',x==x);f('JPY',j);f('exJPY',~j)
for i in range(1,10):f(f'{i}',mo==i)

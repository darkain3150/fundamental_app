"""Common decision sets for the execution and exit labs. They are NOT winners: one neutral set plus three characters of moment, so a tool can be judged for the kind of moment it suits."""
from lib3 import *
SETS=dict(neutral=None,breakout=[('break of last swing','b'),('crabel stretch','b'),('williams volatility breakout','b')],reversal=[('rsi14 leaves 30/70','b'),('swing liquidity sweep','b'),('vwap 2sd fade','b')],trendpull=[('kijun bounce','b'),('holy grail adx pullback','b'),('long momentum short pullback','b')])
def decisions(k,n,tail,seed=0):
    "returns q (M5 index of the bar whose open follows the decision), pair, direction"
    rng=np.random.default_rng(seed)
    if SETS[k] is None:q=rng.integers(3000,N-tail,n*2);p=rng.integers(0,28,n*2);d=rng.choice([-1,1],n*2)
    else:
        b=Bars(60);Q=[]
        for nm,_ in SETS[k]:
            s=np.nan_to_num(np.asarray(REG[nm][1](b),float));i,p=np.nonzero(s[:-1]);Q.append(np.c_[b.e[i]+1,p,np.sign(s[i,p])])
        Q=np.vstack(Q).astype(int);Q=Q[(Q[:,0]>3000)&(Q[:,0]<N-tail)];Q=Q[rng.permutation(len(Q))];q,p,d=Q.T
    g=~lv.bad[q]&~np.isnan(AT5[q,p]);q,p,d=q[g][:n],p[g][:n],d[g][:n];o=np.argsort(q);return q[o],p[o],d[o]

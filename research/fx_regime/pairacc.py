"""Same entries as the last candidate, no monthly target. old = pasted rules (0.75 stop, 1.5 trail, 5 days). own = out at the next daily decision where the score gap behind the trade is gone; the 3-day-range stop is only the account's safety line. mixed = holding times dealt to the wrong trades."""
from port7 import *;import lf27
s=lf27.z(-lf27.m(20))+lf27.z(lf27.R3)+lf27.z(-lf27.resid(20)).fillna(0);s=lf27.z0(s.where(lf27.L.notna())).fillna(0);k=np.searchsorted(s.index,pd.DatetimeIndex(lv.ud),side='left')-1
g=np.arange(8,ND-1);q=np.array([D0[i]+np.searchsorted(SM[D0[i]:D1[i]],125) for i in g]);x=s.to_numpy()[k][g];Q,P,D=pick(x,q);gap=x[:,B1]-x[:,B2];at_=np.searchsorted(q,Q);mx=np.zeros(len(Q),int)
for i in range(len(Q)):
    y=np.flatnonzero(D[i]*gap[at_[i]+1:,P[i]]<=0);mx[i]=(q[at_[i]+1+y[0]] if len(y) else N-2)-Q[i]
def run(n,b,rk,show=True):
    r=abc([b],[rk],[.021],target=0.,show_=False);a=r[0][:,-1]*100;v=r[8][(r[7]>0)&~np.isnan(r[8])]
    if show:print(f"{YEAR} {n:6s} r{rk*100:.1f} mean {a.mean():+.2f}% {a.round(1).tolist()} >=2 {(a>=1.99).sum()} neg {(a<0).sum()} pips {v[v>0].mean():+.0f}/{v[v<=0].mean():+.0f} n {len(v)/NMO:.0f} win {(v>0).mean()*100:.0f} day {r[1]*100:.1f} low {r[2]*100:.1f} openrisk {r[5]*100:.2f} | every signal by itself: mean day ranges {b.pips.mean():+.1f} pips",flush=True)
    return a,b.pips.mean()
for rk in(.005,.007):
    run('old',Book('o',Q,P,D,stop=.75,trail=1.5,mx=1360),rk);a,pp=run('own',Book('w',Q,P,D,stop=3.,mx=mx),rk);rng=np.random.default_rng(1);z=[run('',Book('m',Q,P,D,stop=3.,mx=mx[rng.permutation(len(mx))]),rk,False) for _ in range(60)]
    print(f"{YEAR} mixed  r{rk*100:.1f} mean {np.mean([v[0].mean() for v in z]):+.2f}% >=2 {np.mean([(v[0]>=1.99).sum() for v in z]):.1f} all-signal pips {np.mean([v[1] for v in z]):+.1f} | share of mixed as good: account {np.mean([v[0].mean()>=a.mean() for v in z]):.2f} all signals {np.mean([v[1]>=pp for v in z]):.2f} | median hold days {np.median(mx)/272:.0f}",flush=True)

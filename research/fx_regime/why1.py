"""Q1: how much edge is needed for 4% in EVERY month without crossing the lines? (Monte Carlo, 21 days, daily P/L normal; internal lines day -3.5%, total -7%)"""
import numpy as np
r=np.random.default_rng(1);N=40000
print('annual Sharpe, daily vol -> mean month, P(month>=4%), P(all 9 months>=4%), P(internal line touched in a month), P(real line)')
for SR in (0,1,2,3,4,6,8):
    b=None
    for v in (.002,.003,.004,.005,.006,.008,.01):
        x=r.normal(SR/252**.5*v,v,(N,21));e=np.cumsum(x,1);t=(x.min(1)<=-.035)|(e.min(1)<=-.07);T=(x.min(1)<=-.05)|(e.min(1)<=-.1);p=((e[:,-1]>=.04)&~t).mean();q=(p,v,e[:,-1].mean(),t.mean(),T.mean())
        if t.mean()<=.02 and (b is None or q>b):b=q
    p,v,m,t,T=b;print(f'SR {SR}: vol {v:.1%}/day mean {m:+.1%} P4 {p:.0%} all9 {p**9:.1%} internal {t:.1%} real {T:.2%}')

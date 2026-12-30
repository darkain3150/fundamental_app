"""Fade of short-term over-extension. usage: python scan3.py OUT_DIR PART (2024-25 only)"""
import sys,itertools,pandas as pd,numpy as np,data,strat,costs
O,part=sys.argv[1],int(sys.argv[2]);Y=len(sys.argv)>3;A,Z=(24,33) if Y else (1,24)   # any 3rd argument = 2026 instead of the design period
M=data.Mkt(O+'/panel.npz',end='2026-10-01' if Y else '2026-01-01');G=strat.Sig(M);r=[];cheap=M.real&(np.array([costs.SPREAD[p] for p in M.P])<=2.65)
for Ls,n,th,hold,st,sty,add,u in list(itertools.product((1,2,3),(1,2,3),(1.,1.5,2.),(24,72),(.75,1.5),('run','half'),('one','down'),('all','cheap')))[part::4]:
    m,l=strat.run(M,[G.fade(Ls*24,n,th)],[[st,0,1 if add=='one' else -.4,1 if add=='one' else 3,0 if sty=='run' else .5,.5,0,hold,1,12]],A,Z,fri=False,live=cheap if u=='cheap' else None)
    if len(l)<30:continue
    y=m.m.str[:4];r.append(dict(Ls=Ls,n=n,th=th,hold=hold,st=st,sty=sty,add=add,u=u,ret=m.ret.mean(),t=m.ret.mean()/max(m.ret.std(),1e-9)*len(m)**.5,r24=m.ret[y=='2024'].mean(),r25=m.ret[y=='2025'].mean(),pos=(m.ret>0).sum(),**strat.tstat(M,l)))
pd.DataFrame(r).to_pickle(f'{O}/scan3_{part}{"y26" if Y else ""}.pkl')

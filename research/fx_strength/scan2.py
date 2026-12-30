"""Pullback entries in the direction of medium-term strength. usage: python scan2.py OUT_DIR PART (2024-25 only)"""
import sys,itertools,time,pandas as pd,numpy as np
import data,strat
O,part=sys.argv[1],int(sys.argv[2]);Y=len(sys.argv)>3;A,Z=(24,33) if Y else (1,24)   # any 3rd argument = 2026 instead of the design period
M=data.Mkt(O+'/panel.npz',end='2026-10-01' if Y else '2026-01-01');G=strat.Sig(M);r=[];t0=time.time();cache={}
grid=list(itertools.product((5,10,20),(2,3),(1,2),(.25,.5,1.),(None,'ma'),(24,72),(.75,1.5),('run','half'),('one','up','down'),(True,False)))
for g in grid[part::4]:
    Lm,n,Ls,th,f,hold,st,sty,add,fri=g;k=g[:5]
    if k not in cache:cache={k:G.pull(Lm*24,n,Ls*24,th,f)}
    m,l=strat.run(M,[cache[k]],[[st,0,{'one':1,'up':.4,'down':-.4}[add],1 if add=='one' else 3,0 if sty=='run' else .5,.5,0,hold,1,12]],A,Z,fri=fri)
    if len(l)<30:continue
    y=m.m.str[:4];r.append(dict(Lm=Lm,n=n,Ls=Ls,th=th,f=str(f),hold=hold,st=st,sty=sty,add=add,fri=fri,ret=m.ret.mean(),t=m.ret.mean()/max(m.ret.std(),1e-9)*len(m)**.5,r24=m.ret[y=='2024'].mean(),r25=m.ret[y=='2025'].mean(),pos=(m.ret>0).sum(),worst=m.ret.min(),wd=m.wd.min(),**strat.tstat(M,l)))
pd.DataFrame(r).to_pickle(f'{O}/scan2_{part}{"y26" if Y else ""}.pkl');print(part,len(r),round(time.time()-t0,1))

"""usage: python scan.py OUT_DIR PART   design period 2024-01..2025-12 only"""
import sys,itertools,time,pandas as pd,numpy as np
import data,strat
O,part=sys.argv[1],int(sys.argv[2]);Y=len(sys.argv)>3;A,Z=(24,33) if Y else (1,24)   # any 3rd argument = 2026 instead of the design period
M=data.Mkt(O+'/panel.npz',end='2026-10-01' if Y else '2026-01-01');G=strat.Sig(M);r=[];t0=time.time()
grid=list(itertools.product(('short','mid'),(0,1,2),(1,2,3),('none','ma','adx','both'),('run','half','tp'),(1,4),(0,1)))
for h,li,n,flt,sty,N,xm in grid[part::4]:
    L=((24,48,72),(120,240,480))[h=='mid'][li];a=.5 if h=='short' else 1.;tp=0 if sty=='run' else a/2;fr=1 if sty=='tp' else .5
    m,l=strat.run(M,[G.dirs(L,n,flt,1 if h=='short' else 4)],[[a,a if sty!='tp' else 0,a/2,N,tp,fr,xm,0,1,4]],A,Z)
    y=m.m.str[:4];r.append(dict(h=h,L=L//24,n=n,flt=flt,sty=sty,N=N,xm=xm,ret=m.ret.mean(),t=m.ret.mean()/max(m.ret.std(),1e-9)*len(m)**.5,r24=m.ret[y=='2024'].mean(),r25=m.ret[y=='2025'].mean(),pos=(m.ret>0).sum(),worst=m.ret.min(),wd=m.wd.min(),**strat.tstat(M,l)))
pd.DataFrame(r).to_pickle(f'{O}/scan_{part}{"y26" if Y else ""}.pkl');print(part,len(r),round(time.time()-t0,1))

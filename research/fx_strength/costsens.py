"""Is cost the reason? usage: python costsens.py OUT_DIR MULT  (0 = free, 1 = Titan FX Standard)"""
import sys,numpy as np,data,strat,costs
from freeze import SETS
x=float(sys.argv[2])
if x==0:costs.SLIP=0.
M=data.Mkt(sys.argv[1]+'/panel.npz',end='2026-01-01',sp_mult=x);G=strat.Sig(M)
for nm in SETS:
    sg,cf,kw=SETS[nm](G);m,l=strat.run(M,sg,cf,1,24,**kw);print(f'spread x{x:g}',nm,'month %.4f'%m.ret.mean(),{k:round(float(v),3) for k,v in strat.tstat(M,l).items()})

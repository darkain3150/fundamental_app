"""usage: python why.py OUT_DIR MULT|id : results per year with spread x MULT; id = is 'strength difference' new information?"""
import sys,numpy as np,data,strat,costs
from freeze import SETS
O,w=sys.argv[1:3]
if w=='id':
    M=data.Mkt(O+'/panel.npz');G=strat.Sig(M)
    for L in (24,72,120,480):
        x=G.strength(L);d=(x[:,M.b1]-x[:,M.b2])[700:];r=np.full_like(G.lc,np.nan);r[L:]=G.lc[L:]-G.lc[:-L];z=(r/(G.vol*(L/24)**.5))[700:];print(L//24,'d corr(strength difference, the pair\'s own move) %.3f'%np.corrcoef(d.ravel(),z.ravel())[0,1])
else:
    x=float(w)
    if x==0:costs.SLIP=0.
    M=data.Mkt(O+'/panel.npz',sp_mult=x);G=strat.Sig(M)
    for nm in SETS:
        sg,cf,kw=SETS[nm](G);print('spread x%g'%x,nm[:34],{t:'%.4f (%.1f pips)'%(m.ret.mean(),strat.tstat(M,l)['pips']) for t,a,c in (('24-25',1,24),('2026',24,33)) for m,l in [strat.run(M,sg,cf,a,c,k=.03 if nm!='P1+P2' else .06,**kw)]})

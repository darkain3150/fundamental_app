from port import *
F=Data('2026-10-31 23:59');ef=signals(F)
print('1) lookahead: signals from truncated data must equal the prefix of full-data signals')
for cut in ('2023-06-14 15:42','2024-03-14 11:07','2025-04-09 19:33','2026-02-02 09:21'):
    X=Data(cut);ex=signals(X);n=len(X.t);c=['s','ei','d','sl','tr']
    lim=n-61 # entries before the last (incomplete) hour
    a=ex[ex.ei<lim][c].sort_values(['ei','s']).reset_index(drop=True);b=ef[ef.ei<lim][c].sort_values(['ei','s']).reset_index(drop=True)
    print(cut,len(a),len(b),'identical',len(a)==len(b) and (a[['s','ei','d']]==b[['s','ei','d']]).all().all() and np.allclose(a.sl,b.sl))
print('2) random direction, same times/sizes/exits (300 runs), config A total pnl')
kw=dict(risk=(.005,.005,.005,0,0),dlim=.03,tlim=.065)
act=go(F,ef,**kw)['T'].pnl.sum();rng=np.random.default_rng(7);z=[]
for _ in range(300):
    q=ef.copy();q['d']=rng.choice([-1,1],len(q));z.append(go(F,q,**kw)['T'].pnl.sum())
z=np.array(z);print('actual',int(act),'random mean',int(z.mean()),'p95',int(np.quantile(z,.95)),'max',int(z.max()),'share>=actual',(z>=act).mean())
print('2b) long-only at same entry times (is it just gold rising?)')
q=ef.copy();q['d']=1;r=go(F,q,**kw);line(r,'all entries long')
s=go(F,ef,**kw)['T'];print('A by side',s.groupby(['s','d']).pnl.sum().astype(int).to_dict())
print('3) inactivity B');r=go(F,ef,risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021,dlim=.03,tlim=.065)
T=r['T'];a=pd.Series(np.sort(np.r_[F.t[T.i],F.t[T.x]]));g=a.diff();i=g.nlargest(4).index;print([(str(a[j-1]),str(a[j]),str(g[j])) for j in i])
print('4) independent recompute of A pnl from trade prices');T=s;print(np.allclose(T.pnl,T.usd*15000*T.lots),int(T.pnl.sum()))
print('top5 trades share of A profit %.0f%%'%(100*T.pnl.nlargest(5).sum()/T.pnl.sum()), 'min hold minutes',int((T.x-T.i).min()))

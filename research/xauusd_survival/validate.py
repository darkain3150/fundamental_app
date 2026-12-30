"""usage: python validate.py DATA_DIR(with m1.pkl) holdout|causal|stress|mc|starts"""
import sys;R,w=sys.argv[1:3]
import engine as E,logic as G,pandas as pd,numpy as np
pd.set_option('display.width',250);M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));ts=G.signals(M);RK=(.005,.01)
if w=='holdout':
    for n,t in zip('AB',ts):
        h=t[t.ts>='2026-01-01'];print(n,{k:round(float(v),3) for k,v in E.stat(h).items()},'long',round(h.R[h.D>0].mean(),3),'short',round(h.R[h.D<0].mean(),3))
    print(pd.DataFrame([dict(per=p,set=l,**G.run(M,x,risk=r,start=s)[2]) for p,s in (('2026 fresh 10M','2026-01'),('34 months',None)) for l,x in (('A+B',ts),('A',ts[:1]),('B',ts[1:])) for r in RK]).round(3).to_string())
    print(G.run(M,ts,risk=.005)[0].round(4).to_string())
if w=='causal':
    bad=0
    for cut in ('2024-07-10','2025-03-12','2025-11-20','2026-05-06'):
        for full,part in zip(ts,G.signals(E.Mkt(E.load(R,'2024-01-01',cut)))):
            c=full[full.ts<cut].reset_index(drop=True);bad+=not np.allclose(c[['f','x','D','pnl','sl','p']],part[['f','x','D','pnl','sl','p']])
    print('causality mismatches',bad)
    u=M.ts-pd.to_timedelta(G.reset_minute(M.days)[M.dk],unit='m')          # UTC
    for t in ts: assert (u.to_numpy()[t.f.astype(int)].astype('datetime64[D]')==u.to_numpy()[t.x.astype(int)].astype('datetime64[D]')).all()
    print('no position is ever held across 09:00 JST')
if w=='stress':
    rows=[]
    for x in (0,.2,.5,1.):
        q=[t.assign(pnl=t.pnl-x) for t in ts];rows+=[dict(extra_cost_usd=x,avgR=np.mean(np.r_[tuple((t.pnl/t.sl).to_numpy() for t in q)]),**G.run(M,q,risk=r)[2]) for r in RK]
    print(pd.DataFrame(rows).round(3).to_string())
if w=='starts':
    mo=sorted(set(M.month))
    for r in RK:
        a=pd.DataFrame([G.run(M,ts,risk=r,start=m)[2] for m in mo[:-5]]);print(r,'starts',len(a),'breach',int((a.breach_d+a.breach_o>0).sum()),'frozen(<9.1M)',int((a.min_eq<9.1e6).sum()),'lowest eq',round(a.min_eq.min()),'worst day',round(a.worst_day.min(),4))
if w=='mc':
    X=np.zeros((M.nd,2))
    for s,t in enumerate(ts):np.add.at(X[:,s],M.dk[t.f.astype(int)],t.R.to_numpy())
    X=X[60:];rng=np.random.default_rng(7);n=10000
    for lab,adj in (('observed edge',0.),('zero edge',1.)):
        Y=X-adj*np.where(X!=0,X.sum(0)/(X!=0).sum(0),0)
        for r in RK:
            e=np.full(n,1.);lo=e.copy();hits=np.zeros((n,12),bool)
            for m in range(12):
                s0=e.copy();done=np.zeros(n,bool)
                for wk in range(4):
                    k=rng.integers(0,len(Y)-5,n)
                    for d in range(5):
                        room=np.maximum(np.minimum(e*.045,e-.905)/2,0);r1=np.minimum(r*e,room);r2=np.minimum(r*e,np.maximum(room-r1,0))
                        e=np.where(done,e,e+Y[k+d,0]*r1+Y[k+d,1]*r2);lo=np.minimum(lo,e);done|=e>=s0*1.1
                hits[:,m]=done
            print(lab,r,'month hit %.1f%% | 12/12 %.2f%% | touch<9.0M %.2f%% | frozen<9.1M %.1f%% | median 12m %.1f%% | 5pct %.1f%%'%(100*hits.mean(),100*hits.all(1).mean(),100*(lo<.9).mean(),100*(lo<.91).mean(),100*(np.median(e)-1),100*(np.quantile(e,.05)-1)))

from port import *
A=Data('2025-12-31 23:59');e=signals(A)
M=dict(noC4=(1,1,1,0,0),c4half=(1,1,1,.5,0),trend2=(1,2,1,.5,0))
for lk in (0,.021):
  for nm,mix in M.items():
    for sc in (.003,.004,.005,.006,.0075): line(go(A,e,[sc*x for x in mix],dlim=.03,tlim=.065,lock=lk),f'lock{lk} {nm} {sc}')
print('--- bootstrap: 10-day blocks of daily pnl from fixed-size run (2023-25), 4000 paths x 12 months x 26 UTC days')
rng=np.random.default_rng(1)
for nm,mix in M.items():
    r=go(A,e,[.002*x for x in mix],dlim=.9,tlim=.9,cap=.9,reset=False); q=r['q'].copy();q[0]=INIT
    ix=np.r_[1,np.flatnonzero(np.diff(A.ud))+1]; en=np.r_[ix[1:]-1,len(q)-1]; prev=np.r_[INIT,q[en[:-1]]]
    ret=(q[en]-prev)/INIT; low=(np.minimum.reduceat(r['w'][:],ix)-prev)/INIT; low=np.minimum(low,0)
    keep=ret.size; print(nm,'days',keep,'ann Sharpe(daily, all days) %.2f'%(ret.mean()/ret.std()*np.sqrt(keep/3)))
    n=4000;nd=312;b=rng.integers(0,keep-10,(n,nd//10+1));I=(b[:,:,None]+np.arange(10)).reshape(n,-1)[:,:nd]
    dpm=26
    for k in (1.5,2,2.5,3,3.75):
      for lk in (0,.021):
        eq=np.zeros(n);ms=np.zeros(n);locked=np.zeros(n,bool);hit=np.zeros((n,12));in7=np.zeros(n,bool);dq=np.zeros(n,bool);stop=np.zeros(n,bool)
        for t in range(nd):
            if t%dpm==0:
                eq=np.where(eq>=.1,0,eq); ms=eq.copy();locked[:]=False
            act=~locked&~stop; a=ret[I[:,t]]*k;w=low[I[:,t]]*k
            dq|=act&((w<-.05*(1+eq))|(eq+w<-.10)); stop|=act&(eq+w<=-.065); eq=np.where(act,eq+a,eq)
            if lk: locked|=(eq-ms)/(1+ms)>=lk
            if t%dpm==dpm-1: hit[:,t//dpm]=(eq-ms)/(1+ms)>=.02
        print(f'  risk{k*.2:.2f}% lock{lk}: month>=2% {hit.mean()*100:.0f}%  all12 {100*(hit.all(1)).mean():.2f}%  hit internal -6.5% in 1y {100*stop.mean():.1f}%  true DQ {100*dq.mean():.2f}%')

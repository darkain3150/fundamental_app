"""28-pair M5 panel up to 2026-09-30. A pair-year without a file is rebuilt from other pairs (shortest path) and flagged real=False.
usage: python panel.py PKL_DIR OUT_DIR"""
import sys,itertools,pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
CC=['USD','EUR','GBP','AUD','JPY','CAD','CHF','NZD'];ORD=['EUR','GBP','AUD','NZD','USD','CAD','CHF','JPY']
PAIRS=[a+b for a,b in itertools.combinations(ORD,2)];END='2026-10-01'
SPANS=[('2024-01-01','2025-01-01'),('2025-01-01','2026-01-01'),('2026-01-01',END)]
def path(a,b,av):
    q=[(a,[])];seen={a}
    while q:
        x,p=q.pop(0)
        if x==b:return p
        for m in av:
            for y,s in ((m[3:],1),(m[:3],-1)):
                if (m[:3] if s>0 else m[3:])==x and y not in seen:seen.add(y);q.append((y,p+[(m,s)]))
def span(a):
    R,s,e=a;D={}
    for p in PAIRS:
        d=pd.read_pickle(f'{R}/{p}.pkl');d=d[(d.ts>=s)&(d.ts<e)]
        if len(d)>5e4:D[p]=d.set_index('ts')[list('ohlc')]
    ix=sorted(set().union(*[d.index for d in D.values()]));ix=pd.DatetimeIndex(ix);C=pd.DataFrame({p:np.log(d.c.reindex(ix).ffill().bfill()) for p,d in D.items()});out={};err=[]
    for p in PAIRS:
        if p in D:d=D[p]
        else:
            z=np.exp(sum(sg*C[m] for m,sg in path(p[:3],p[3:],list(D))));d=pd.DataFrame(dict(o=z.shift().fillna(z),h=z,l=z,c=z));d['h']=d[['o','c']].max(axis=1);d['l']=d[['o','c']].min(axis=1)
        g=d.groupby(d.index.floor('5min'));out[p]=pd.DataFrame(dict(o=g.o.first(),h=g.h.max(),l=g.l.min(),c=g.c.last()))
    t=ix.floor('5min').unique();A=[]
    for k in 'ohlc':
        c=pd.DataFrame({p:out[p].c.reindex(t).ffill().bfill() for p in PAIRS});A.append(np.where(np.isnan(x:=np.column_stack([out[p][k].reindex(t) for p in PAIRS])),c.to_numpy(),x))
    return t,A,[p in D for p in PAIRS]
if __name__=='__main__':
    R,O=sys.argv[1:3]
    with ProcessPoolExecutor(3) as e:Z=list(e.map(span,[(R,)+s for s in SPANS]))
    t=np.concatenate([z[0].to_numpy() for z in Z]);A=[np.vstack([z[1][k] for z in Z]) for k in range(4)];real=np.vstack([np.tile(z[2],(len(z[0]),1)) for z in Z])
    np.savez(O+'/panel.npz',t=t,o=A[0],h=A[1],l=A[2],c=A[3],real=real);print(A[0].shape,t[0],t[-1],[sum(z[2]) for z in Z],'bad',(A[1]<np.maximum(A[0],A[3])-1e-12).sum(),np.isnan(A[3]).sum())
    r=np.abs(np.diff(np.log(A[3]),axis=0)).max(0);print({p:round(x*1e4) for p,x in zip(PAIRS,r)})

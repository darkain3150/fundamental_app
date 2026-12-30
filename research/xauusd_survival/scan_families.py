import sys,warnings;warnings.filterwarnings('ignore');R,T,job=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
import engine as E,swing as W,pandas as pd,numpy as np,ast
d=E.load(R,'2024-01-01','2026-01-01')
if job:
    src=open('scan_features.py').read();a=src.index('def null');exec(src[a:src.index('def scan')]);d=null(d,job)
M=E.Mkt(d);C=W.Ctx(M,T);out=[]
for fam,par,D,sl,tp,kw in W.families(C):
    R_,_=C.run(D,sl,tp,**kw);g=W.gstat(R_,M)
    if g is None or len(g[0])<30:continue
    q,mr=g;out.append(dict(T=T,fam=fam,par=par,n=len(q),avgR=q.R.mean(),t=q.R.mean()/q.R.std()*len(q)**.5,mR=mr.mean(),msr=mr.mean()/mr.std(),mpos=(mr>0).mean(),L=q.R[q.D>0].mean(),S=q.R[q.D<0].mean(),nS=(q.D<0).sum(),hrs=(q.x-q.f).median()/60,legs=q.legs.mean(),h=[round(mr.iloc[i:i+6].mean(),1) for i in (0,6,12,18)]))
pd.DataFrame(out).to_pickle(f'{R}/fam_{T}_{job}.pkl')

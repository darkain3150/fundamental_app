"""One-shot test of the FROZEN v4 / v8 on 2019-2021, data never used before. No parameter is chosen here.
usage: python holdout.py OLD_DATA_DIR main | hyp | cost | null | causal"""
import sys,warnings;warnings.filterwarnings('ignore')
import engine as E,v7,v8,pandas as pd,numpy as np
from v7 import row
ST='2019-01-01';EN='2022-01-01';V4,V8=v8.SETS['v4'],v8.SETS['v4+HSX']
CF=(('v4',V4,.07),('v8',V8,.05))
PER=(('2019',0,12),('2020',12,24),('2021',24,36),('36m',0,36))
def tst(x):x=np.asarray(x,float);return x.mean()/x.std(ddof=1)*len(x)**.5
if __name__=='__main__':
    R,w=sys.argv[1:3];pd.set_option('display.width',240)
    if w=='main':
        b=v8.make(R,EN,start=ST);print(pd.DataFrame([dict(set=n,k=k,per=l,**row(b,S,k,a,c)) for n,S,k in CF for l,a,c in PER]).drop(columns='avg_start').round(4).to_string())
        for n,S,k in CF:
            p=b.path(S,k=k);print(n,'t(monthly) %.2f'%tst(p.ret),'days<-3.5%%: %d min_eq %.4f open_risk %.4f'%((p.worst_day<-.035).sum(),p.min_eq.min(),p.open_risk.max()),p.set_index('m').ret.round(3).to_dict());print(b.trades(36,True).round(1).to_string())
            a=[b.path(S,k=k,i0=i,i1=i+12).ret.mean() for i in range(25)];print('25 start months, 12m mean: avg %.4f worst %.4f best %.4f >=5%%: %d'%(np.mean(a),min(a),max(a),sum(x>=.05 for x in a)))
        # signal level, independent of account sizing
        M=b.M;yr=M.ts.dt.year.to_numpy();r=[]
        for i,n in enumerate(b.names):
            L=b.L[b.ls==i];q=L[:,3]/L[:,4];y=yr[L[:,0].astype(int)];r.append(dict(s=n,n=len(q),win=(q>0).mean(),R=q.mean(),t=tst(q),pips=L[:,3].mean()*10,gross_pips=L[:,3].mean()*10+4,**{f'R{k}':q[y==k].mean() for k in (2019,2020,2021)},long=q[L[:,2]>0].mean(),short=q[L[:,2]<0].mean()))
        print(pd.DataFrame(r).round(3).to_string())
    if w=='hyp':      # the two hypotheses written down before this data arrived
        b=v7.make(R,EN,start=ST);o=v7.o
        for n,S in (('v4',V4),('filter D,E only',o('A C Df Ef')),('Dv (SAR exit)',o('A C Dv E')),('both',o('A C Dvf Ef')),('filter all',v7.SETS['filter'])):print(n,{k:round(float(v),4) for k,v in row(b,S,.07,0,36).items() if k in('mean','hit4','win','pips','per_month','min_eq','worst_day')})
        t=b.sig
        for c in 'ACDE':print(c,{('kept' if g else 'skipped'):(len(y),round((y.R>0).mean(),3),round(y.R.mean(),3)) for g,y in t[t.s==c].groupby(t.bad<=1)})
        for n in ('D','Dv'):
            L=b.L[b.ls==b.names.index(n)];g=pd.Series(L[:,3]/L[:,4]*1.).groupby(L[:,7]).sum();print(n,len(g),'R %.3f t %.2f'%(g.mean(),tst(g)))
    if w=='cost':
        for x in (-.2,.2,.5):
            b=v8.make(R,EN,extra=x,start=ST);print('extra cost $%.1f'%x,{n:round(b.path(S,k=k).ret.mean(),4) for n,S,k in CF})
    if w=='null':
        for sd in (31,32,33):
            b=v8.make(R,EN,seed=sd,start=ST);print('null',sd,{n:round(b.path(S,k=k).ret.mean(),4) for n,S,k in CF})
    if w=='causal':
        F=v8.make(R,EN,start=ST);c=v8.make(R,'2020-09-03',start=ST);N=len(c.M.o);bad=m=0
        for n in F.names:
            x=F.L[F.ls==F.names.index(n)];z=c.L[c.ls==c.names.index(n)];x=x[x[:,1]<N-8000];z=z[z[:,1]<N-8000];m+=len(x);bad+=x.shape!=z.shape or not np.allclose(x[:,:7],z[:,:7])
        print('causality mismatches',bad,'legs',m)

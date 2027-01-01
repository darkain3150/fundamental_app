"""89巡目: 77巡目の組を指値で約定させる。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r60,r59,r65,r76
from numba import njit
from r61 import SEG,load,rates
from r64 import pnl,sh
from r72 import light
A0,A2='2015-04-01','2021-07-01'
@njit
def lim(w,O,H,L,C,ST,cost,fin,m):
    """m: 待つ足の数(0=成行)。cost: 片道。指値は中値±cost*.75、約定は中値が更に同じ幅を越えた時"""
    n=len(C);r=np.zeros(n);p=0.;last=0.;pr=0.;age=0;q=np.zeros(4)
    for i in range(n):
        r[i]=p*(O[i]-C[i-1])-max(p,0.)*fin[i] if i else 0.
        t=w[i]
        if ST[i]: t=np.sign(p)*min(abs(p),abs(t)) if t*p>0 else 0.
        d=t-p
        if d!=0.:
            h=cost[i]*.75;s=1. if d>0 else -1.
            if i==0 or t!=last or age<0: age=0;pr=O[i]-s*h
            if age>=m: r[i]-=cost[i]*abs(d)+p*(O[i]-O[i]);p=t;r[i]+=p*(C[i]-O[i]);q[1]+=abs(d);age=-1
            elif (L[i]<=pr-h if s>0 else H[i]>=pr+h): r[i]+=p*(C[i]-O[i])+d*(C[i]-pr);p=t;q[0]+=abs(d);age=-1
            else: r[i]+=p*(C[i]-O[i]);age+=1
        else: r[i]+=p*(C[i]-O[i]);age=-1
        last=t
    return r,q
def go(D,w,a,b,m,c=200.,scaled=False):
    i=(D['ms']>=pd.Timestamp(a).value//10**6)&(D['ms']<pd.Timestamp(b).value//10**6);nt,rt,_=r59.nights(D['ms'][i],dff);O,C=D['O'][i],D['C'][i];fin=np.r_[0,(C*rt)[:-1]]*nt/36500
    r,q=lim(w[i].astype(float),O,np.maximum(D['H'][i],O),np.minimum(D['L'][i],O),C,D['st'][i],c*np.nan_to_num(D['N'][i]) if scaled else np.full(i.sum(),c),fin,m);return r60.daily(r,D['ms'][i]),q
if __name__=='__main__':
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','22','now')}
    for k,d in D.items(): F=load(k)[0];d['H'],d['L']=F.mh.values.astype(float),F.ml.values.astype(float);d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));W={k:c[0]*U[k]+c[1]*V[k] for k in D}
    a=pnl(D['now'],W['now'],dff,'2023-04-01','2026-12-01',200.);b=go(D['now'],W['now'],'2023-04-01','2026-12-01',0)[0];assert np.allclose(a,b),float(np.abs(a-b).max());print('照合 一致',round(sh(a),3))
    f=lambda k,m,a,b,c=200.,s=False:round(sh(go(D[k],W[k],a,b,m,c,s)[0]),2);R={}
    for m in(0,1,3,6,12,24):
        o=[f('old',m,x,y,.0053,True) for x,y in((A0,'2018-07-01'),('2018-07-01',A2))];seg={k:f('now',m,'2023-04-01' if k in('最後','全') else x,y) for k,x,y in SEG};v=f('22',m,'2021-10-01','2023-01-01');q=go(D['now'],W['now'],'2023-04-01','2026-12-01',m)[1];wide=f('now',m,'2023-04-01','2026-12-01',400.)
        R[m]=(o,seg,v);print('待つ',m*5,'分 以前',o,seg,'21-22',v,'指値の割合',round(q[0]/q.sum(),2),'片道4pipsなら',wide,flush=True)
    k=max(R,key=lambda m:min(R[m][0]));print('選んだ',k*5,'★' if k and R[k][1]['全']>R[0][1]['全'] and R[k][2]>0 else '通過なし');print('終了')

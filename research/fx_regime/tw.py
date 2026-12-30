"""weekly sums of the technical yardstick per method, so that selection can leave a month out"""
import sys,labs0
from LT import *
def go(part):
    RB=base();W=np.unique(lv.wkid);wq=np.searchsorted(W,lv.wkid);BB={k:Bars(v) for k,v in TF.items()};o={}
    for n,t in [(n,t) for n,(f,_,tf) in REG.items() for t in(tf if set(tf)<=set('abc') else 'abc')][part::4]:
        b=BB[t];s=np.nan_to_num(np.asarray(REG[n][1](b),float));i,p=np.nonzero(s[:-1]);d=np.sign(s[i,p]).astype(np.int8);q=b.e[i]+1;k=q<N-1;k&=~lv.bad[np.minimum(q,N-1)];q,p,d=q[k],p[k],d[k]
        if len(q)<100:continue
        w,pu,_=RB[1];x=w[q,p];g=x!=0;y=((x*d>0)-np.where(d>0,pu[q,p],1-pu[q,p]))*g;o[n,t]=(np.bincount(wq[q],y,len(W)),np.bincount(wq[q],g,len(W)),q.astype(np.int32),p.astype(np.int8),d)
    pd.to_pickle(o,f'{S}/tw_{part}.pkl')
go(int(sys.argv[1]))

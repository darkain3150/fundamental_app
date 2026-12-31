"""62巡目: 形Cで、今の組の売買の時刻だけを決める。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r60
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r61 import *
@njit
def wait(w,c,mode,mx):
    o=np.zeros(len(w));p=0.;k=0
    for i in range(len(w)):
        d=w[i]-p
        if d!=0:
            red=abs(w[i])<abs(p) and w[i]*p>=0
            if c[i]*d<0 and k<mx and not(mode==2 and red): k+=1
            else: p=w[i];k=0
        else: k=0
        o[i]=p
    return o
def setup():
    global D
    dff=rates();F,ms,w,st=load('now');D=(F,ms,w,st,dff,sig(F,r60.width(F)))
def sel(a):
    m,j=a;F,ms,w,st,dff,c=D;x=wait(w,np.r_[np.zeros(j),c[:len(c)-j]] if j else c,m,36);y=pd.concat([one(F,ms,x,st,dff,p,q) for _,p,q in SEG[:2]]);return sh(y)
if __name__=='__main__':
    setup();F,ms,w,st,dff,c=D;T=lambda x,cost=200.:{k:sh(one(F,ms,x,st,dff,a,b,cost)) for k,a,b in SEG};t0=T(w);print('今の組',t0,'費用0',T(w,0.)['全'],'月の売買',round(float((np.diff(w)!=0).sum()/47)));X=[(w,c,F,ms,st)]
    Y=[]
    for k,a,b in(('22','2021-10-01','2023-01-01'),('old','2015-04-01','2021-07-01')): F2,m2,w2,s2=load(k);c2=sig(F2,r60.width(F2));Y.append((k,F2,m2,w2,s2,c2,a,b))
    with ProcessPoolExecutor(4,initializer=setup) as P:
        for m in(1,2):
            x=wait(w,c,m,36);t=T(x);q=np.array(list(P.map(sel,[(m,j) for j in [0]+[288*d for d in range(5,105)]],chunksize=9)));r=(q[1:]<q[0]).mean()*100
            old={k:(sh(one(F2,m2,w2,s2,dff,a,b)),sh(one(F2,m2,wait(w2,c2,m,36),s2,dff,a,b))) for k,F2,m2,w2,s2,c2,a,b in Y}
            ok=all(t[k]>t0[k] for k in('選1','選2','全')) and sum(t[k]>t0[k] for k in('確1','確2','最後'))>=2 and r>=95 and all(b>a for a,b in old.values())
            print('待つ',{1:'すべて',2:'増やす時だけ'}[m],t,'費用0',T(x,0.)['全'],'月の売買',round(float((np.diff(x)!=0).sum()/47)),'\n  選1+選2',q[0],'ずらし中央',np.median(q[1:]),'順位',r,'以前(元,後)',old,'★' if ok else '',flush=True)
    print('終了')

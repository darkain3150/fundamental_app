"""33巡目: 元の組+32巡目の③を、28・29巡目の口座の計算に通す。決めごとは TICK_RESULTS.md"""
import itertools,sys,numpy as np,pandas as pd,r32
import r28,r29
from r28 import *
def books3(h):
    R0,W0,o0=base();r,b,o,k=r32.go(3);R1,_=grid(r,b);s0,s1=cut(r15.day(R0)).std(),cut(r15.day(R1)).std();v=cut(r15.day(h*R0/s0+(1-h)*R1/s1)).std()*252**.5;i=np.searchsorted(ts,TS,side='right')-1
    return h*np.where(i>=0,o0[np.maximum(i,0)],0)/s0/v,(1-h)*o/s1/v
BK={h:books3(h) for h in(.5,.33)}
@njit
def seq(A,B,O,H,L,C,LV,ST,U,NG,t,fl,rate,floor,fee):
    i=0;n=0;b=0;q=0;w=0.;lo=100.;m=0.
    while i<len(C):
        r,e,wd,mn,mo,nt,ng=acct(A,B,O,H,L,C,LV,ST,U,NG,i,t,fl,rate,2.1,.035,fee);w=min(w,wd);lo=min(lo,mn);m=min(m,mo)
        if r==1: n+=1
        elif r==-1: b+=1
        if mn<=floor: q+=1
        i=e+1
        while i<len(C) and U[i]==U[min(e,len(C)-1)]: i+=1
    return n,b,q,w*100,lo-100,m
J=[(h,fee,rate,fl,t) for h in BK for fee,rate in((200.,0.),(200.,.03),(200.,.06),(350.,0.),(350.,.03)) for fl in(0.,.2) for t in range(12,28,2)]
def job(s):
    out={}
    for h,(a,b) in BK.items(): r29.A,r29.B=a,b;out[h]=r29.hist(s)
    return [seq(*out[h],float(t),fl,rate,93.,fee) for h,fee,rate,fl,t in J]
if __name__=='__main__':
    z=job(-1)
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(job,range(500),chunksize=10)),float)
    T=pd.DataFrame([dict(元の割合=j[0],片道pips=j[1]/100,スワップ=j[2],下限=j[3],揺れ=j[4],元の並び年回数=z[k][0]/3.92,失格=z[k][1],七に届く=z[k][2],最悪日=z[k][3],最低=z[k][4],含み損=z[k][5],並替年回数=X[:,k,0].mean()/3.92,下位10=np.quantile(X[:,k,0],.1)/3.92,並替失格=X[:,k,1].mean(),並替七=X[:,k,2].mean()) for k,j in enumerate(J)])
    T['通過']=np.where((T.元の並び年回数>=3)&(T.失格==0)&(T.並替年回数>=3)&(T.並替失格+T.並替七<=.05),'★','');print(T.round(2).to_string());print('通過',(T.通過=='★').sum());print('終了')

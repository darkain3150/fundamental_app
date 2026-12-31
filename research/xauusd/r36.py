"""36巡目: 32巡目の③の揺れを減らす4つの変え方。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r9,r15,r23,r25,r32,r33
from r26 import *
import r29
dd9=r9.d;pc=dd9.c.shift();TRd=(np.maximum(dd9.h,pc)-np.minimum(dd9.l,pc));N5=np.nan_to_num(np.maximum(TRd.rolling(20).mean(),TRd.rolling(5).mean()).shift().reindex(r23.SD).ffill().values)
R0,W0b,o0=base();i_=np.searchsorted(ts,r23.TS,side='right')-1;dr=np.where(i_>=0,np.sign(o0)[np.maximum(i_,0)],0)
l,s,nt=r32.legs();x=r32.prev(s);d=np.where(nt,1.,np.minimum(x,0));w3=d[l]
def aligned(w): c=np.append(True,w[1:]!=w[:-1]);g=np.maximum.accumulate(np.where(c,np.arange(len(w)),0));return w*np.where(dr*w<0,.5,1.)[g]
wd=r23.ny.dayofweek.values;w6=w3.copy();w6[((wd==4)&(mn>=1015))|((wd==6)&(mn<1110))]=0
go=lambda w,n=NN:sim(w,O,H,L,C,ST,n,200.)
F={'③':(w3,NN),'荒い時に小さく':(w3,N5),'流れに合わせる':(aligned(w3),NN),'週末を持たない':(w6,NN),'1と2':(aligned(w3),N5)}
def book(o,R1,h=.5):
    s0,s1=cut(r15.day(R0)).std(),cut(r15.day(R1)).std();v=cut(r15.day(h*R0/s0+(1-h)*R1/s1)).std()*252**.5;return h*np.where(i_>=0,o0[np.maximum(i_,0)],0)/s0/v,(1-h)*o/s1/v
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();ref=None;ok=[]
    for nm,(w,N_) in F.items():
        r,b,o,k=go(w,N_);R1=grid(r,b)[0];g=f(r25.day(r));t=f(r15.day(n(R0)+n(R1)));print(nm,'建てた',k,g,'\n   組',t)
        if ref is None: ref=(g,t)
        else:
            p=all(g[z]>ref[0][z] for z in('選1','選2','全')) and sum(t[z]>ref[1][z] for z in('確1','確2','最後'))>=2;print('   ★進む' if p else '   -')
            if p: ok.append((nm,o,R1))
    J=[(fl,rate,t) for rate in(0.,.03,.06) for fl in(0.,.2) for t in range(12,28,2)]
    for nm,o,R1 in ok:
        r33.BK={.5:book(o,R1),.33:book(o,R1,.33)};r33.J=[(h,200.,rate,fl,t) for h in r33.BK for rate in(0.,.03,.06) for fl in(0.,.2) for t in range(12,28,2)];z=r33.job(-1)
        with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(r33.job,range(500),chunksize=10)),float)
        T=pd.DataFrame([dict(割合=j[0],スワップ=j[2],下限=j[3],揺れ=j[4],元年回数=z[k][0]/3.92,失格=z[k][1],最悪日=z[k][3],最低=z[k][4],並替年回数=X[:,k,0].mean()/3.92,下位10=np.quantile(X[:,k,0],.1)/3.92,並替失格=X[:,k,1].mean(),並替七=X[:,k,2].mean()) for k,j in enumerate(r33.J)]);T['通過']=np.where((T.元年回数>=3)&(T.失格==0)&(T.並替年回数>=3)&(T.並替失格+T.並替七<=.05),'★','');print('##',nm);print(T.round(2).to_string(),flush=True)
    print('終了')

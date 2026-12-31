"""29巡目: 28巡目の口座を、月を並べ替えた500本の履歴に通す。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r28
from r28 import *
Mo=(pd.to_datetime(UD,unit='D').year-2023)*12+pd.to_datetime(UD,unit='D').month-1;G=[np.where(Mo==m)[0] for m in range(47)]
A,B=books()
def hist(s):
    g=np.random.default_rng(s).integers(0,47,47) if s>=0 else np.arange(47);J=np.concatenate([G[m] for m in g]);cum=0.;X=[];U=[];u0=0
    for m in g: k=G[m];X.append(np.full(len(k),cum-O[k[0]]));cum+=C[k[-1]]-O[k[0]];d=UD[k]-UD[k[0]];U.append(d+u0);u0+=d[-1]+1
    X=np.concatenate(X);NGs=NG[J].copy();NGs[np.cumsum([0]+[len(G[m]) for m in g[:-1]])]=1
    return A[J],B[J],O[J]+X,H[J]+X,L[J]+X,C[J]+X,C[J],ST[J],np.concatenate(U),NGs
@njit
def seq(A,B,O,H,L,C,LV,ST,U,NG,t,fl,rate,floor):
    i=0;n=0;b=0;q=0
    while i<len(C):
        r,e,wd,mn,mo,nt,ng=acct(A,B,O,H,L,C,LV,ST,U,NG,i,t,fl,rate,2.1,.035)
        if r==1: n+=1
        elif r==-1: b+=1
        if mn<=93.: q+=1
        i=e+1
        while i<len(C) and U[i]==U[min(e,len(C)-1)]: i+=1
    return n,b,q
def job(s): h=hist(s);return [seq(*h,float(t),fl,rate,7.) for rate,fl,t in J]
J=list(itertools.product((0.,.03,.06),(0.,.2),range(14,28,2)))
if __name__=='__main__':
    print('元の並び',[x for x in zip(J,job(-1))][:7])
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(job,range(500),chunksize=10)),float)
    T=pd.DataFrame([dict(スワップ=r,下限=f_,揺れ=t,年回数の平均=X[:,k,0].mean()/3.92,年3回以上の履歴=(X[:,k,0]/3.92>=3).mean()*100,年回数の下位10=np.quantile(X[:,k,0],.1)/3.92,失格の平均=X[:,k,1].mean(),失格のある履歴=(X[:,k,1]>0).mean()*100,七に届いた平均=X[:,k,2].mean()) for k,(r,f_,t) in enumerate(J)]);print(T.round(2).to_string());print('終了')

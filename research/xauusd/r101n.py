"""101巡目: 100巡目の形の、隣の設定。選び直さない"""
import numpy as np,pandas as pd,base,ext2
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
from r100 import days
@njit
def walk(C,N,nd,sh,ok,a,b):
    n=len(C);w=np.zeros(n);p=0.;e=pk=u=0.;age=0
    for i in range(n):
        if nd[i]:
            if p>0:
                age+=1
                if age>=30 or not ok[i]: p=0.
            elif sh[i]>0 and N[i]>0: p=sh[i]/N[i];e=pk=C[i-1];u=N[i];age=0
        w[i]=p
        if p>0:
            pk=max(pk,C[i])
            if C[i]<=e-a*u or C[i]<=pk-b*u: p=0.
    return w
def make(c):
    a,b,K,B=c;S={k:0. for k in D};y=np.log(s)
    for L in(5,10,20):
        d=y.ewm(span=L,adjust=False).mean().diff();z=((d-d.rolling(B).mean())/d.rolling(B).std()).clip(-3,3);p=.6*(z+3)/6+.4*(s>s.shift(K)).where(s.shift(K).notna());q=pd.DataFrame({'sh':((p-.5)/.5).where((p>=.52)&(d>0),0.).clip(0,1),'ok':(1-p<=.5)}).where(p.notna(),0.).shift()
        for k in D: A=q.reindex(X[k]);nd=np.r_[False,X[k][1:]!=X[k][:-1]]&(X[k].dayofweek.values<5)&A.sh.notna().values;S[k]=S[k]+walk(D[k]['C'].astype(float),np.nan_to_num(D[k]['N']).astype(float),nd,np.nan_to_num(A.sh.values.astype(float)),np.nan_to_num(A.ok.values.astype(float))>0,a,b)/3
    f=lambda k,w,x,y,c=200.,sc=False:round(ext2.sh(pnl(D[k],w,dff,x,y,c,sc)),2);H=(('old','2015-04-01','2018-07-01',.0053,True),('old','2018-07-01','2021-07-01',.0053,True),('22','2021-10-01','2023-01-01'),('now','2023-04-01','2026-12-01'));cs=1/pnl(D['old'],S['old'],dff,ext2.A0,ext2.A2,.0053,True).std()
    return c,[f(h[0],S[h[0]],*h[1:]) for h in H],[f(h[0],W[h[0]]+cs*S[h[0]],*h[1:]) for h in H]
dff,D,U,V,W=base.get();X,s=days(D)
if __name__=='__main__':
    G=[(2,1.5,50,250),(1.5,1.5,50,250),(3,1.5,50,250),(2,1,50,250),(2,2,50,250),(2,3,50,250),(2,1.5,25,250),(2,1.5,100,250),(2,1.5,50,125),(2,1.5,50,500)]
    with ProcessPoolExecutor(3) as E:
        for r in E.map(make,G): print('損切り・追う・勢い・平均の日数',r[0],'単独 以前2つ・21-22・2023-26',r[1],'組',r[2],flush=True)
    print('終了')

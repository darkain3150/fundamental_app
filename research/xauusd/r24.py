"""24巡目: 抜けの組に、選ぶ区間だけで選んだ動きの違う形を足す。決めごとは TICK_RESULTS.md。使い方: r24.py r10"""
import itertools,numpy as np,pandas as pd,r13,r14,r15,r18,r20,r21,r22,r23,acct11 as a,port9
from concurrent.futures import ProcessPoolExecutor
SG=port9.SEG;sh=port9.sh;S2=(SG['選1'],SG['選2']);cut=lambda y:pd.concat([y[q:v] for q,v in S2]);f=lambda y:{s:round(float(sh(y[q:v])),2) for s,(q,v) in SG.items()}
def acct(P,D):
    T=pd.DataFrame(P.map(r21.cell,[(D.r.values,D.l.values,D.index,t,fl,1,3.5) for fl,t in itertools.product((0.,.2,.35),(12,15,20,25))]));print(T.to_string());print('通過',(T.通過=='★').sum(),flush=True)
if __name__=='__main__':
    R0,W0=r22.total(r22.bases());b=r15.day(R0);b/=cut(b).std();E={}
    K,R,W=a.build(port9.load())
    for i,k in enumerate(K): E['旧・'+k]=(R[:,i],W[:,i])
    for m in(r13,r14,r18,r20):
        for k,n,w in m.rules(): r,l,_=r13.pnl(np.nan_to_num(np.asarray(w,float)));E[f'{k} {n}']=(r,l)
    print('調べた形',len(E),'元の組',f(b));c={k:r15.day(v[0]) for k,v in E.items()};ok=[]
    for k,y in c.items():
        q=[float(sh(y[p:v])) for p,v in S2];co=cut(b).corr(cut(y))
        if min(q)>0 and abs(co)<.3: ok.append(k);print('  選んだ',k,'元との相関',round(co,2),f(y))
    if ok:
        for h in(.5,.25):   # 足す側の重み
            A=sum(E[k][0]/cut(c[k]).std() for k in ok);Z=sum(E[k][1]/cut(c[k]).std() for k in ok);s=cut(r15.day(A)).std();b0=cut(r15.day(R0)).std();R=(1-h)*R0/b0+h*A/s;W=(1-h)*W0/b0+h*Z/s;y=r15.day(R);print('== 足す側の重み',h,f(y),'選ぶ区間',round(float(sh(cut(b))),2),'→',round(float(sh(cut(y))),2))
            with ProcessPoolExecutor(4) as P: acct(P,a.day(R[:,None],W[:,None],np.ones(1)/(cut(y).std()*252**.5)))
    # 23巡目の②(5分ごとに判断)の口座。途中の最悪は5分足の終値で見る
    R=0
    for n in r23.NS: h,l,e=r23.levels(n);R=R+r23.sim(r23.O,r23.H,r23.L,r23.C,e,np.nan_to_num(h),np.nan_to_num(l),r23.ST,2,200.)/r23.NN/len(r23.NS)
    g=pd.Series(np.where(np.isfinite(R),R,0)).groupby(r23.UD);D=pd.DataFrame(dict(r=g.sum(),l=np.minimum(g.cumsum().groupby(r23.UD).min(),0)))[:'2026-11-30'];y=D.r[D.index.weekday<5];print('== 5分ごとに判断',f(y))
    with ProcessPoolExecutor(4) as P: acct(P,D/(cut(y).std()*252**.5))
    print('終了')

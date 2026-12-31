"""26巡目: 夜に買い昼に売る形の組み直し・時刻の比較・元の組との口座。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r9,r13,r15,r21,r22,r23,r25,acct11 as a,port9
from numba import njit
from concurrent.futures import ProcessPoolExecutor
M=r9.M;ts=M.ts.values;O,H,L,C,ST,NN,TE=r23.O,r23.H,r23.L,r23.C,r23.ST,np.nan_to_num(r23.NN),r23.TE;mn=r23.ny.hour.values*60+r23.ny.minute.values;SG=port9.SEG;sh=port9.sh
f=lambda y:{s:round(float(sh(y[q:v])),2) for s,(q,v) in SG.items()};cut=r25.cut
@njit
def sim(want,O,H,L,C,ST,NN,cost):
    n=len(C);r=np.zeros(n);b=np.zeros(n);o=np.zeros(n);pos=0.;u=1.;prev=9.;k=0
    for i in range(n):
        g=0.
        if i and pos!=0: g=pos*(O[i]-C[i-1])/u
        if want[i]!=prev:
            if pos!=0: g-=cost/u
            prev=want[i];pos=0. if (ST[i] or NN[i]<=0) else want[i]
            if pos!=0: u=NN[i];g-=cost/u;k+=1
        w=(L[i]-O[i] if pos>0 else (O[i]-H[i] if pos<0 else 0.))/u
        r[i]=g+pos*(C[i]-O[i])/u;b[i]=min(g+w,r[i]);o[i]=pos/u
    return r,b,o,k
def want(j=0,buy=1.,sell=-1.): return np.where((mn-500-5*j)%1440<310,sell,buy)
def run(j=0,buy=1.,sell=-1.,cost=200.): return sim(want(j,buy,sell),O,H,L,C,ST,NN,cost)
def grid(r,b):
    """5分足 → 30分の節目の (損益, 途中の最悪)"""
    n=np.searchsorted(ts,TE);g=n<len(ts);D=pd.DataFrame(dict(n=n,r=r,b=b))[g];c=D.r.groupby(D.n).cumsum();x=(c-D.r+D.b).groupby(D.n).min().reindex(range(len(ts))).fillna(0).values;return D.r.groupby(D.n).sum().reindex(range(len(ts))).fillna(0).values,np.minimum(x,0)
dd=np.append(0,np.diff(M.day.values).astype('timedelta64[D]').astype(int));CL=M.p.values
def swap(o,rate): return -np.maximum(np.append(0,o[:-1]),0)*CL*dd/365*rate   # o: 節目の後の持ち高(値幅あたり)
def off(j): y=r25.day(run(j)[0]);return sh(cut(y)),sh(y)
def base():
    B=r22.bases();U=pd.Series(r13.N).ffill().values;R=W=X=0
    for b in B: r,w,_=r13.pnl(b);z=r22.sd(r15.day(r));o=r13.hold(np.where(np.isfinite(r13.N)&(r13.N>0),b,0).astype(float),r13.stop)/np.where(U>0,U,np.inf);R=R+r/z;W=W+w/z;X=X+o/z
    return R,W,X
if __name__=='__main__':
    r,b,o,k=run();y=r25.day(r);z=r25.day(r25.path(r25.ideas()['夜に買い昼に売る'])[0]);print('組み直し 入った',k,f(y),'\n r25',f(z),'日ごとの相関',round(y.corr(z),4))
    for nm,q in(('夜の買いだけ',(0,1.,0.)),('昼の売りだけ',(0,0.,-1.)),('ずっと買い',(0,1.,1.))): print(nm,f(r25.day(run(*q)[0])))
    with ProcessPoolExecutor(4) as P: T=np.array(list(P.map(off,range(288),chunksize=12)))
    print('時刻の順位 選ぶ',round((T[1:,0]<T[0,0]).mean()*100,1),'全期間',round((T[1:,1]<T[0,1]).mean()*100,1),'全通りの中央',np.median(T,0).round(2),'最高',T.max(0).round(2));print('前後30分(5分刻み) 選ぶ',T[range(-6,7),0].round(2),'全',T[range(-6,7),1].round(2),'\n2時間ごと 全',{f'{(500+5*j)//60%24}:{(500+5*j)%60:02d}':round(T[j,1],2) for j in range(0,288,24)})
    R1,W1=grid(r,b);j=np.minimum(np.searchsorted(TE,ts,side='right')-1,len(o)-1);o1=o[j];R0,W0,o0=base();s0,s1=cut(r15.day(R0)).std(),cut(r15.day(R1)).std();print('節目にまとめた値',f(r15.day(R1)))
    with ProcessPoolExecutor(4) as P:
        for h,rate in itertools.product((.25,.5),(0,.03,.06)):
            c0,c1=swap(o0,rate),swap(o1,rate);R=(1-h)*(R0+c0)/s0+h*(R1+c1)/s1;W=(1-h)*(W0+c0)/s0+h*(W1+c1)/s1;y=r15.day(R);D=a.day(R[:,None],W[:,None],np.ones(1)/(cut(r15.day((1-h)*R0/s0+h*R1/s1)).std()*252**.5));print('== 夜昼の重み',h,'スワップ年',rate,f(y))
            X=pd.DataFrame(P.map(r21.cell,[(D.r.values,D.l.values,D.index,t,fl,1,3.5) for fl,t in itertools.product((0.,.2,.35),(12,15,20,25))]));print(X.to_string());print('通過',(X.通過=='★').sum(),flush=True)
    print('終了')

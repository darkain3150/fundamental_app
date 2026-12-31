"""21巡目: 19巡目の通過した3つの持ち方の等分の組で、ロットの決め方だけを変える。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r13,r15,r19,acct11 as a,port9
from numba import njit
from concurrent.futures import ProcessPoolExecutor
@njit
def race(r,l,rows,fl,near,kill):
    B=100.;wd=0.
    for n in range(len(rows)):
        i=rows[n];f=min(1.,max(fl,(B-93.)/7.))
        if near and B>106.: f=min(f,.5)
        x=l[i]*f;b=r[i]*f
        if x<-kill*B/100: x=b=-kill*B/100-.1   # 閉じる時の滑り0.1%は Claude の仮定
        wd=min(wd,x/B*100)
        if x/B<-.05 or B+x<90: return -1,n+1,wd
        B+=b
        if B>=108: return 1,n+1,wd
    return 0,len(rows),wd
def cell(x):
    r,l,ix,t,fl,near,kill=x;r=r*t;l=l*t;s=np.searchsorted(ix,pd.date_range('2023-01-01','2026-11-01',freq='MS'));h=[race(r,l,np.arange(i,len(r)),fl,near,kill) for i in s];c=np.array([v[0] for v in h])
    def seq(i):
        n=b=0
        while i<len(r): v=race(r,l,np.arange(i,len(r)),fl,near,kill);n+=v[0]==1;b+=v[0]==-1;i+=v[1]
        return n,b
    n,b=seq(0);m=(ix.year-2023)*12+ix.month-1;G=[np.where(m==j)[0] for j in np.unique(m)];g=np.random.default_rng(1);z=[race(r,l,np.concatenate([G[j] for j in g.integers(0,len(G),120)]),fl,near,kill) for _ in range(5000)];q=np.array([v[0] for v in z]);tm=np.array([v[1] for v in z])/25.9
    Y=n/3.92;return dict(揺れ=round(t,2),下限=fl,ゴール前に減らす=near,閉じる線=kill,到達=(c==1).sum(),失格=(c==-1).sum(),年回数=round(Y,2),やり直し失格=b,並替失格=round((q==-1).mean()*100,1),並替中央月=round(np.median(tm[q==1]),1),通過='★' if (c==-1).sum()==0 and b==0 and Y>=3 else '')
if __name__=='__main__':
    R=W=0
    for k,n,w in r19.rules():
        if (k,n) in(('長さをならす','ドルと円'),('そろった時だけ','ドル'),('荒い時に減らす','ドル')): r,b,_=r13.pnl(np.asarray(w,float));y=r15.day(r);s=pd.concat([y[q:v] for q,v in(port9.SEG['選1'],port9.SEG['選2'])]).std()*252**.5;R=R+r/s;W=W+b/s
    y=r15.day(R);print('組',{s:round(float(port9.sh(y[q:v])),2) for s,(q,v) in port9.SEG.items()});s=pd.concat([y[q:v] for q,v in(port9.SEG['選1'],port9.SEG['選2'])]).std()*252**.5
    D=a.day(R[:,None],W[:,None],np.ones(1)/s);J=[(D.r.values,D.l.values,D.index,t,f,n,k) for f,n,k,t in itertools.product((0.,.2,.35),(0,1),(2.5,3.5),(12,15,20,25))]
    with ProcessPoolExecutor(4) as P: T=pd.DataFrame(P.map(cell,J))
    print(T.to_string());print('通過',(T.通過=='★').sum());print('終了')

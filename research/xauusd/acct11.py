"""11巡目: 買いと売りを1つの決まりにした組を、日ごとの損益と途中の最安で口座に通す。使い方: acct11.py r10"""
import numpy as np,pandas as pd,r7,port9
from numba import njit
M=port9.M;e=M.e.values;hi=M.hi.values;lo=M.lo.values;ts=port9.ts;ix=pd.to_datetime(port9.dayu*port9.DAY,unit='ms')
def path(z):
    """節目ごとの、損益Rの累計の変化 r と、その30分の最悪(前の節目の値からの差)w。"""
    r=np.zeros(len(M));w=np.zeros(len(M))
    for ti,to,q,d,S in z[['ti','to','q','d','S']].itertuples(index=False,name=None):
        i,x=np.searchsorted(ts,ti),np.searchsorted(ts,to);v=d*(e[i:x+1]-e[i])-200.;v[-1]=q;p=np.append(0,v[:-1]);b=(lo[i:x+1]-e[i] if d>0 else e[i]-hi[i:x+1])-400.;b[0]=v[0];b[-1]=max(b[-1],q) if q<=-S+1 else min(b[-1],q);r[i:x+1]+=(v-p)/S;w[i:x+1]+=np.minimum(0,np.minimum(b,v)-p)/S
    return r,w
def day(R,W,u):
    """節目の列を、日ごとの (損益%, 途中の最悪%) にする。"""
    g=pd.Series(R@u).groupby(ix);c=g.cumsum();low=(c-(R@u)+(W@u)).groupby(ix).min();o=pd.DataFrame(dict(r=g.sum(),l=np.minimum(low,0)));return o[:'2026-11-30']
@njit
def race(r,l,rows,mode,k):
    B=100.;wd=0.;mn=0.
    for n in range(len(rows)):
        i=rows[n];f=1. if mode==0 else min(1.,max(0.,(B/100-.93)/.07));a=l[i]*f;b=r[i]*f
        if k and a<-3.5*B/100: a=b=-3.5*B/100-.1   # その場で全部閉じる。滑りとして0.1%を足す(Claude の仮定)
        wd=min(wd,a/B*100);mn=min(mn,B+a-100)
        if a/B<-.05 or B+a<90: return -1,n+1,wd,mn
        B+=b
        if B>=108: return 1,n+1,wd,mn
    return 0,len(rows),wd,mn
def many(D,mode,k):
    r,l=D.r.values,D.l.values;s=np.searchsorted(D.index,pd.date_range('2023-01-01','2026-11-01',freq='MS'));h=[race(r,l,np.arange(i,len(r)),mode,k) for i in s];c=np.array([x[0] for x in h])
    def seq(a):
        n=b=0;i=a
        while i<len(r):
            x=race(r,l,np.arange(i,len(r)),mode,k);n+=x[0]==1;b+=x[0]==-1;i+=x[1]
        return n,b
    i2=np.searchsorted(D.index,pd.Timestamp('2024-07-01'));N,Bd=seq(0);N2,B2=seq(i2)
    return dict(到達=(c==1).sum(),失格=(c==-1).sum(),中央月=round(np.median([x[1] for x in h if x[0]==1])/25.9,1) if (c==1).any() else None,最悪日=round(min(x[2] for x in h),1),年回数=round(N/3.92,2),やり直し失格=Bd,後半の年回数=round(N2/2.42,2),後半の失格=B2)
def boot(D,mode,k,N=5000,H=120):
    m=(D.index.year-2023)*12+D.index.month-1;G=[np.where(m==j)[0] for j in np.unique(m)];g=np.random.default_rng(1);r,l=D.r.values,D.l.values
    x=[race(r,l,np.concatenate([G[j] for j in g.integers(0,len(G),H)]),mode,k) for _ in range(N)];c=np.array([a[0] for a in x]);t=np.array([a[1] for a in x])/25.9;return dict(並替到達=round((c==1).mean()*100,1),並替失格=round((c==-1).mean()*100,1),並替中央月=round(np.median(t[c==1]),1),四か月内=round(((c==1)&(t<=4)).mean()*100,1))
def build(Z):
    P={k:path(z) for k,z in Z.groupby('k',sort=False)};K=list(P);return K,np.column_stack([P[k][0] for k in K]),np.column_stack([P[k][1] for k in K])
SELD=lambda x:pd.concat([x[a:b] for a,b in(port9.SEG['選1'],port9.SEG['選2'])])
if __name__=='__main__':
    Z=port9.load();K,R,W=build(Z);X=pd.DataFrame(R,index=ix,columns=K).groupby(level=0).sum()[:'2026-11-30'];X=X[X.index.weekday<5];sh=port9.sh;pk=[k for k in K if all(sh(X[k][a:b])>0 for a,b in(port9.SEG['選1'],port9.SEG['選2']))]
    print('決まり',len(K),'選んだ',len(pk),pk);sd=SELD(X).std();u0=np.array([1/sd[k] if k in pk else 0. for k in K])
    def seg(u): y=X@u;return {s:round(sh(y[a:b]),2) for s,(a,b) in port9.SEG.items()}
    print('組',seg(u0));Y=SELD(X)@u0;v=Y.std()*252**.5
    for k in pk: q=u0.copy();q[K.index(k)]=0;print('  抜く',k,seg(q),'単独',{s:round(sh(X[k][a:b]),2) for s,(a,b) in port9.SEG.items()})
    T=[]
    for t in(8,10,12,15):
        D=day(R,W,u0*t/v)
        for mode in(0,1):
            for kill in(0,1): T.append(dict(揺れ=t,ロット='余裕' if mode else '一定',日次で閉じる=kill,**many(D,mode,kill),**boot(D,mode,kill,2000)))
    print(pd.DataFrame(T).to_string())

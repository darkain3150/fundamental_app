"""X: 決済だけを学習するモデル。資料が省略した更新式は AdaNormalHedge(公開手法)で代用。完了した取引だけで学習し、乱択は期待値で評価。"""
import sys
from base3 import *
@njit(cache=True)
def learn(X,V,B,K):
    """X[i,k]: 正規化した途中決済の相対価値(k=1..K、終了後は0)。V: 途中決済のR、B: 元の決済のR。"""
    n=len(X);pi=np.zeros(K+1);pi[0]=.5+.5/(K+1)
    for k in range(1,K+1): pi[k]=.5/(k*(k+1))
    Rg=np.zeros((n,K+1));C=np.zeros((n,K+1));out=np.zeros(n);pb=np.zeros(n);last=np.zeros(K+1)
    for i in range(n):
        p=np.zeros((i+1,K+1));tot=0.
        for s in range(i+1):
            r0=1./((s+1)*(s+2))
            for a in range(K+1):
                c=3*(C[s,a]+1);w=.5*(np.exp(max(Rg[s,a]+1,0)**2/c)-np.exp(max(Rg[s,a]-1,0)**2/c));p[s,a]=r0*pi[a]*w;tot+=p[s,a]
        if i==0 or tot<=0: p[:]=0;p[0,0]=1.;tot=1.
        p/=tot;m=np.zeros(K+1)
        for s in range(i+1): m+=p[s]
        xb=0.;o=0.
        for a in range(K+1):
            xb+=m[a]*(X[i,a] if a>0 else 0.);o+=m[a]*(V[i,a] if a>0 else B[i])
        out[i]=o;pb[i]=m[0];last=m
        for s in range(i+1):
            for a in range(K+1):
                r=(X[i,a] if a>0 else 0.)-xb;Rg[s,a]+=r;C[s,a]+=abs(r)
    return out,pb,last
if __name__=='__main__':
    A,e=load();f=lambda x:f'{x.mean():+.3f}';sh=lambda d,x:pd.Series(x).groupby(pd.DatetimeIndex(d).normalize()).sum().pipe(lambda v:v.mean()/v.std()*(len(v)/3)**.5)
    print('監視間隔 | 件数 | 平均R 元→学習 (差のt) 設計 / 2025 | シャープ(3年) 元→学習 | 最後に「任せる」確率、最有力の途中決済')
    for s in('C1','C3','C4','C2L','C2'):
        z=e[e.s==s];q=A.bt(z.ei,z.d,z.sl,tr=z.tr,xi=z.xi)
        for dl in((240,120,480) if s=='C2L' else(30,15,60)):
            hold=(q.x-q.ei).values;K=int((hold-1).max()//dl);n=len(q);V=np.zeros((n,K+1));G=np.zeros((n,K+1))
            for i,(ei,x,d,sl,R) in enumerate(zip(q.ei,q.x,q.d,q.sl,q.R)):
                en=A.o[ei]+(.35 if d>0 else -.05);k=np.arange(1,K+1);j=ei+k*dl;live=j<x;px=A.o[np.minimum(j,len(A.o)-1)]+(-.05 if d>0 else .35);v=d*(px-en)/sl
                V[i,1:]=np.where(live,v,R);G[i,1:]=np.where(live,v-R,0)
            b=np.abs(G).max(1,keepdims=True);X=np.divide(G,b,out=np.zeros_like(G),where=b>0)
            o,pb,last=learn(X,V,q.R.values.astype(float),K);y=pd.DatetimeIndex(q.t).year.values;df=o-q.R.values;t=lambda m:df[m].mean()/df[m].std()*m.sum()**.5
            a=y<2025;c=y==2025;k=int(np.argmax(last[1:]))+1
            print(f"{nm(s):4s}{dl:4d}分 | {n:4d} | 設計 {f(q.R.values[a])}→{f(o[a])}(t{t(a):+.1f}) 2025 {f(q.R.values[c])}→{f(o[c])}(t{t(c):+.1f}) | {sh(q.xt,q.R.values):.2f}→{sh(q.xt,o):.2f} | {last[0]*100:.0f}% {k*dl}分後({last[k]*100:.0f}%)",flush=True)

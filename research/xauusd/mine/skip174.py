"""174巡目: 時刻ごとの1分の値幅で建てる・見送る。決めごとは TICK_RESULTS.md。使い方: skip174.py A|B"""
import sys,numpy as np
from numba import njit
import size171 as z
from size171 import Side,W,M,band
@njit(cache=True)
def gate(w,stop,b):
    """stop の節目では、持ち高を増やす・向きを変える注文を出さない。減らす注文は通す"""
    o=np.zeros(len(w));p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        t=w[i]
        if stop[i]:
            if t*p<=0: t=0.
            elif abs(t)>abs(p): t=p
        o[i]=p=t
    return o
def main(q):
    s=Side(W+q+'.npz');a,zz,r,k=z.table(s);n=len(s.x);sd=np.array([x[2] for x in z.FORM])[k];D=np.load(M+f'min1_{q}.npz');K=[x for x in D.files if x.startswith('分|') and ('直前30分' in x or '直前4時間の比' in x or 'Tokyo' in x)];assert len(K)==7,K
    sc=1/np.abs(z.hold_(a,zz,sd/s.N[a],n)*s.N).mean();bk=lambda m:s.whole(s.net(band(z.hold_(a,zz,m[a]*sd/s.N[a],n)*sc,s.N,s.st,s.b,.25)));net=lambda w:s.whole(s.net(band(w,s.N,s.st,s.b,.1)));c0=net(s.c2);one=np.ones(n);assert abs(net(gate(s.c2,np.zeros(n,bool),s.b))-c0)<1e-9
    print(q,'候補2 元',round(c0,3),'160形 元',round(bk(one),3),flush=True);R=np.random.default_rng(174).choice(np.arange(20,401),40,replace=False)
    dd=s.ms//86400000;ud,di=np.unique(dd,return_inverse=True);tod=(s.ms%86400000)//1800000;G=np.full((len(ud),48),-1);G[di,tod]=np.arange(n)
    def shift(v,L): j=G[(di-L)%len(ud),tod];return np.where(j>=0,v[np.maximum(j,0)],np.nan)
    for x in K:
        v=D[x]
        for nm,f in(('静か',lambda u:u<.8),('普段',lambda u:(u>=.8)&(u<=1.25)),('荒い',lambda u:u>1.25)):
            m=f(v);y=[(bk(f(u).astype(float)),net(gate(s.c2,f(u),s.b))-c0) for u in(shift(v,L) for L in R)];y=np.array(y);e,g=bk(m.astype(float)),net(gate(s.c2,m,s.b))-c0;t=m[a]
            print(q,x[2:],nm,'割合',round(float(m.mean()),2),'| 160形だけ建てる',round(e,3),'相手95%',round(float(np.quantile(y[:,0],.95)),3),'一回 買い・売り',[round(float(r[t&(sd==h)].mean()),4) for h in(1,-1)],'| 候補2 見送り差',round(g,3),'相手 中央・95%',[round(float(np.quantile(y[:,1],h)),3) for h in(.5,.95)],'★' if (e>0 and e>np.quantile(y[:,0],.95)) or (g>=.05 and g>np.quantile(y[:,1],.95)) else '',flush=True)
if __name__=='__main__': main(sys.argv[1])

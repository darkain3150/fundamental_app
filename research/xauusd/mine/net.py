"""106巡目: 選んだます目を1つの持ち高にまとめ、差し引きの注文で費用を引く。使い方: net.py 世界の数 組(0=短,1=中)"""
import sys,os,time,numpy as np,rb_path,cells,hold3
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from score import Box,walk
M=rb_path.M;SC=1e4;COST=float(sys.argv[3]) if len(sys.argv)>3 and sys.argv[0].endswith('net.py') else 200.
@njit(cache=True)
def band(w,N,ST,b,m):
    o=np.zeros(len(w));p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        if N[i]>0 and not ST[i]:
            h=m/N[i]
            if p<w[i]-h: p=w[i]-h
            elif p>w[i]+h: p=w[i]+h
        o[i]=p
    return o
def job(a):
    t,c=a;B=cells.B;EX=[(h,x,y,z) for h in hold3.HC[c] for x in(0.,1.) for y in(0.,1.) for z in(0,1)];rs=np.flatnonzero(IX//202==t);O=np.zeros((len(rs),len(B.x)),'f2');G=np.zeros((len(rs),B.nd),'f4');K=G.copy();w=np.zeros(len(B.x))
    for e,q in enumerate(rs):
        s,f=divmod(IX[q]%202,101);f-=1;k=B.all if f<0 else B.F[f];sig=B.T[t]&k;u=np.zeros(len(w));g=np.zeros(B.nd);v=np.zeros(B.nd);n=0
        for h,x,y,z in EX:
            if f<0 and z: continue
            walk(sig,k if z else B.all,1.-2*s,h,x,y,B.x,B.N,B.st,B.b,w);u+=w;n+=1;cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,COST,g,v)
        O[e]=u/n*SC;G[e]=g/n;K[e]=v/n
    return O,G,K
def run(f,late=False):
    """f: 日ごとの符号。戻り: [足し算か, 費用を見るか, 幅, 期間]"""
    R=np.zeros((2,2,2,3));T=np.zeros(2)
    for a in(0,1):
        s=cells.sh(G*f-(K if a else 0),D)
        for i in range(3):
            j=[q for q in range(3) if q!=i];P=hold3.pick(s[:,j].min(1))
            for m,k in((0,P[0]),(1,P[2])):
                r=np.flatnonzero(B.b==i);r0,r1=r[0],r[-1]+1;w=(W[k,r0:r1].astype('f4')*Z[k,None]).sum(0).astype(float)/SC;N=B.N[r0:r1];av=np.abs(w*N).mean()
                for h in(0,1):
                    x=band(w,N,B.st[r0:r1],B.b[r0:r1],.25*av) if h else w;g=np.zeros(B.nd);c=np.zeros(B.nd);cells.parts(x,(LO if late else B.dO)[r0:r1],B.fin[r0:r1],N,B.sc[r0:r1],B.b[r0:r1],B.mu,B.di[r0:r1],COST,g,c);d=np.flatnonzero((B.db==i)&B.wk);y=g[d]*ff(f)[D[i]]-c[d];R[m,a,h,i]=y.mean()/y.std()*252**.5
                    if f is ONE and i==2 and not late: print('   ',('ます目','足し算')[m],'費用見る' if a else '見ない','幅',h*.25,'選んだ形の費用÷まとめた費用',round(float((K[k][:,D[i]]*Z[k,None]).sum()/c[d].sum()),2),'費用0',round(float(g[d].mean()/g[d].std()*252**.5),2),flush=True)
    return R
ff=lambda f:np.ones(G.shape[1]) if np.isscalar(f) else f
def null(seed): return run(np.random.default_rng(9000+seed).choice(np.array([-1,1],'f4'),G.shape[1])).mean(3)
if __name__=='__main__':
    t=time.time();n,c=int(sys.argv[1]),int(sys.argv[2]);B=cells.B=Box(M+'select.npz');IX=np.load(M+'cells.npz')['ix'];hold3.TI=IX//202*2+(IX%202)//101;hold3.SI=IX%202;hold3.NT=len(B.T)*2;cnt=np.bincount(hold3.TI,minlength=hold3.NT);hold3.NC=np.maximum(cnt,1);hold3.OKT=cnt>=30;ONE=np.float32(1)
    W=np.zeros((len(IX),len(B.x)),'f2');G=np.zeros((len(IX),B.nd),'f4');K=G.copy();e=0
    with ProcessPoolExecutor(2) as P:
        for o,g,k in P.map(job,[(q,c) for q in range(len(B.T))]): W[e:e+len(o)]=o;G[e:e+len(o)]=g;K[e:e+len(o)]=k;e+=len(o)
    assert e==len(IX);wk=B.wk;G,K=G[:,wk],K[:,wk];db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];Z=1/(G-K).std(1);print('組',c,'秒',round(time.time()-t),flush=True)
    # 照合: まとめる前の1つのます目を、保存した持ち高から計算し直して一致するか
    q=1234;g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(W[q].astype(float)/SC,B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,COST,g,k);print('照合 相関',round(float(np.corrcoef(g[wk],G[q])[0,1]),5),'大きさの比',round(float(g[wk].std()/G[q].std()),4))
    import feat,base;dff,DD,*_=base.get();LO=np.zeros(len(B.ms))
    F=np.concatenate([DD[k]['ms'] for k in('old','22','now')]);V=np.concatenate([DD[k]['O'] for k in('old','22','now')]);u,ui=np.unique(F,return_index=True);V=V[ui];i=np.searchsorted(u,B.ms);assert (u[i]==B.ms).all() and (V[i]==B.O).all();L=V[np.minimum(i+1,len(V)-1)];same=np.r_[B.b[1:]==B.b[:-1],False];LO=np.where(same,np.r_[L[1:],0]-L,0.)
    a=run(ONE);l=run(ONE,True);print('後ろの期間の秒',round(time.time()-t),flush=True)
    with ProcessPoolExecutor(2) as P: U=np.array(list(P.map(null,range(n),chunksize=5)))
    np.savez(M+f'net{c}_{COST}.npz',a=a,l=l,U=U);A=a.mean(3)
    for m in(0,1):
        for s in(0,1):
            for h in(0,1): print(('短','中')[c],('ます目','足し算')[m],'費用見る' if s else '見ない','幅',h*.25,'A',A[m,s,h].round(2),'3つ',a[m,s,h].round(2),'5分遅れ',l[m,s,h].mean().round(2),'位置%',round((U[:,m,s,h]<A[m,s,h]).mean()*100,1),'中央',np.median(U[:,m,s,h]).round(2))
    print('この組の最高',A.max().round(2),'位置%',round((U.max((1,2,3))<A.max()).mean()*100,1),'秒',round(time.time()-t))

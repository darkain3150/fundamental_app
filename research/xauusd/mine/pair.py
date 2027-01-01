"""113巡目: 長く持つ形×場面2つ。決めごとは TICK_RESULTS.md。使い方: pair.py 組の数 世界の数"""
import sys,time,numpy as np,rb_path,cells,judge
from concurrent.futures import ProcessPoolExecutor
from score import Box,walk,HOLD
M=rb_path.M;C=.0086;EX=[(h,x,y,z) for h in HOLD[4:] for x in(0.,1.) for y in(0.,1.) for z in(0,1)]
def one(q,dO,late=False):
    t,s,a,b=q;k=B.F[a]&B.F[b];sig=B.T[t]&k;w=np.zeros(len(B.x));e0=np.flatnonzero(sig)
    if len(e0)<90 or np.bincount(B.b[e0],minlength=B.nb).min()<30: return None
    g=np.zeros(B.nd);v=np.zeros(B.nd);walk(sig,B.all,1.-2*s,4,0.,0.,B.x,B.N,B.st,B.b,w);h=(w!=0)&np.r_[True,w[1:]!=w[:-1]]
    if np.bincount(B.b[h],minlength=B.nb).min()<30: return None
    for h,x,y,z in EX: walk(sig,k if z else B.all,1.-2*s,h,x,y,B.x,B.N,B.st,B.b,w);cells.parts(w,dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,C,g,v)
    return g[B.wk]/len(EX),v[B.wk]/len(EX)
def job(Q):
    o=[(i,one(q,B.dO)) for i,q in Q];o=[(i,*r) for i,r in o if r];return [x[0] for x in o],np.array([x[1] for x in o],'f4').reshape(len(o),int(B.wk.sum())),np.array([x[2] for x in o],'f4').reshape(len(o),int(B.wk.sum()))
def sh1(y): return y.mean(-1)/y.std(-1)*252**.5
def up(Y): return np.stack([sh1(Y[:,d]+yc[d])-base[i] for i,d in enumerate(D)],1)
def pick(s):
    v=np.zeros(len(s))
    for c,n in((Q[:,0]*2+Q[:,1],162),): v+=(np.bincount(c,s,n)/np.maximum(np.bincount(c,minlength=n),1))[c]
    f=np.r_[Q[:,2]+100*Q[:,1],Q[:,3]+100*Q[:,1]];m=np.bincount(f,np.r_[s,s],200)/np.maximum(np.bincount(f,minlength=200),1);v+=m[f].reshape(2,-1).sum(0);return np.argsort(-s)[:100],np.argsort(-v)[:100]
def run(f=None):
    Y=(G if f is None else G*f)*S[:,None]-K*S[:,None];s=up(Y);R=np.zeros((2,3));P=[]
    for i in range(3):
        for m,k in enumerate(pick(s[:,[a for a in range(3) if a!=i]].min(1))): R[m,i]=mixed(Y[k],i);P.append((m,i,k))
    return (R,P) if f is None else R.mean(1)
def mixed(y,i): y=y.mean(0);o=np.concatenate([D_[a] for a in range(3) if a!=i]);y=y*.5/y[o].std();return sh1(y[D[i]]+yc[D[i]])-base[i]
def null(x): return run(np.random.default_rng(13000+x).choice(np.array([-1,1],'f4'),G.shape[1]))
if __name__=='__main__':
    t=time.time();n,nw=int(sys.argv[1]),int(sys.argv[2]);B=cells.B=Box(M+'select.npz');r=np.random.default_rng(113);A=np.unique(np.c_[r.integers(0,len(B.T),n),r.integers(0,2,n),np.sort(r.integers(0,100,(n,2)),1)],axis=0);A=A[A[:,2]!=A[:,3]];J=[[(i,tuple(A[i])) for i in range(a,min(a+200,len(A)))] for a in range(0,len(A),200)]
    with ProcessPoolExecutor(4) as P: O=list(P.map(job,J))
    Q=A[np.concatenate([o[0] for o in O]).astype(int)];G=np.concatenate([o[1] for o in O]);K=np.concatenate([o[2] for o in O]);del O;S=(.5/(G-K).std(1)).astype('f4');print('組',len(A),'回数が足りる',len(Q),'秒',round(time.time()-t),flush=True)
    g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);yc=((g-k)[B.wk]).astype('f4');yc/=yc.std();db=B.db[B.wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];D_=[np.flatnonzero(db==i) for i in range(3)];base=[sh1(yc[d]) for d in D];print('候補2',np.round(base,2));a,P=run();LO=np.load(M+'late.npy');L=np.zeros((2,3))
    for m,i,k in P: z=[one(tuple(Q[q]),LO) for q in k];L[m,i]=mixed(np.array([(x[0]-x[1])*S[q] for x,q in zip(z,k)]),i)
    print('本物の秒',round(time.time()-t),flush=True)
    for m in(0,1): print(('上位100','足し算')[m],'上がり幅',a[m].mean().round(3),'3つ',a[m].round(2),'5分遅れ',L[m].mean().round(3),flush=True)
    if nw:
        t=time.time();U=np.array([null(x) for x in range(nw)]);mx=U.max(1);j=int(np.argmax(a.mean(1)));v=a[j].mean();p=(mx<v).mean()*100;np.savez(M+'pair.npz',a=a,L=L,U=U,Q=Q);print('最高',v.round(3),'95%点',np.percentile(mx,95).round(3),'位置%',round(p,1),'★線を越えた' if p>=95 and v>=.2 and L[j].mean()>=.2 else '線に届かない','世界',nw,'秒',round(time.time()-t))

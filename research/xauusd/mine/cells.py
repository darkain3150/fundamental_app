"""104巡目: ます目(きっかけ×向き×場面)ごとに終わり方56通りを平均し、選び方の力を無作為の世界と比べる"""
import sys,json,time,numpy as np,rb_path
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from score import Box,walk,HOLD
M=rb_path.M;EX=[(h,a,b,z) for h in HOLD for a in(0.,1.) for b in(0.,1.) for z in(0,1)]
@njit(cache=True)
def parts(w,dO,fin,N,sc,b,mu,di,cost,g,k):
    p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        t=w[i]
        if t!=p: k[di[i]]+=(cost*N[i] if cost<1 else .0053*N[i] if sc[i] else cost)*abs(t-p)
        if t!=0.:
            g[di[i]]+=t*(dO[i]-mu[b[i]]*N[i])
            if t>0: k[di[i]]+=t*fin[i]
        p=t
def job(t):
    G=np.zeros((202,B.nd),'f4');K=np.zeros((202,B.nd),'f4');C=np.zeros((202,B.nb),int);w=np.zeros(len(B.x))
    for s,sd in enumerate((1.,-1.)):
        for f in range(-1,100):
            k=B.all if f<0 else B.F[f];sig=B.T[t]&k;g=np.zeros(B.nd);c=np.zeros(B.nd);r=s*101+f+1
            for h,a,b,z in EX:
                if f<0 and z: continue
                walk(sig,k if z else B.all,sd,h,a,b,B.x,B.N,B.st,B.b,w);parts(w,B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,200.,g,c)
                if h==HOLD[0] and not(a or b or z): e=(w!=0)&np.r_[True,w[1:]!=w[:-1]];C[r]=np.bincount(B.b[e],minlength=B.nb)
            n=len(EX) if f>=0 else len(EX)//2;G[r]=g/n;K[r]=c/n
    return G,K,C
def sh(Y,D): return np.stack([Y[:,m].mean(1)/(Y[:,m].std(1)+1e-12)*252**.5 for m in D],1)
def A(Y,D,Z,top=100):
    """Z: ます目の揺れの逆数。2期間で選び、残りで測る。戻り: 平均, 3つの値, 3期間の最高点, 上位100の平均点"""
    s=sh(Y,D);o=[]
    for i in range(3):
        j=[q for q in range(3) if q!=i];k=np.argsort(-s[:,j].min(1))[:top];y=(Y[k][:,D[i]]*Z[k,None]).mean(0);o.append(y.mean()/y.std()*252**.5)
    m=s.min(1);return np.r_[np.mean(o),o,m.max(),np.sort(m)[-top:].mean()]
def null(seed): f=np.random.default_rng(5000+seed).choice(np.array([-1,1],'f4'),G.shape[1]);X=G*f;return A(X-K,D,Z),A(X,D,Z)
def main():
    global B,G,K,D,Z
    B=Box(M+'select.npz');t=time.time()
    with ProcessPoolExecutor(4) as P: R=list(P.map(job,range(len(B.T))))
    G=np.concatenate([r[0] for r in R]);K=np.concatenate([r[1] for r in R]);C=np.concatenate([r[2] for r in R]);ok=C.min(1)>=30;ix=np.flatnonzero(ok);print('ます目',len(ok),'回数が足りる',ok.sum(),'秒',round(time.time()-t),flush=True)
    wk=B.wk;G,K=G[ok][:,wk],K[ok][:,wk];db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];Z=1/(G-K).std(1);np.savez(M+'cells.npz',G=G,K=K,ix=ix,db=db)
    a,a0=A(G-K,D,Z),A(G,D,Z);n=int(sys.argv[1]) if len(sys.argv)>1 else 1000
    with ProcessPoolExecutor(3) as P: N=list(P.map(null,range(n),chunksize=5))
    for nm,v,q in(('費用後',a,np.array([x[0] for x in N])),('費用0',a0,np.array([x[1] for x in N]))): print(nm,'A・3つの値・最高点・上位100の平均',v.round(2),'位置%',((q<v).mean(0)*100).round(1),'無作為の中央',np.median(q,0).round(2),'95%点',np.percentile(q,95,axis=0).round(2),flush=True)
    print('★選び方に力あり' if (np.array([x[0][0] for x in N])<a[0]).mean()>=.95 and a[0]>=.5 else '線に届かない','秒',round(time.time()-t))
    P_=json.load(open(rb_path.HERE+'/parts.json'));s=sh(G-K,D);k=np.argsort(-s.min(1))[:15]
    for q in k: c=ix[q];t_,r=divmod(c,202);sd,f=divmod(r,101);print('  ',('買い','売り')[sd],P_['T'][t_][0],'|',P_['F'][f-1][0] if f else '場面なし',s[q].round(2))
    json.dump([int(ix[q]) for q in np.argsort(-s.min(1))[:100]],open(M+'cells_top.json','w'))
if __name__=='__main__': main()

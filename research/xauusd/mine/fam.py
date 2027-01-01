"""108巡目: きっかけの種類ごとに、短・中の形をまとめて測る。使い方: fam.py 世界の数 組(0/1) 費用の割合"""
import sys,json,time,numpy as np,rb_path,cells,hold3,net
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M
def run(f,late=False):
    R=np.zeros((len(FN),3));s=cells.sh(G*f-K,D);ff=f if np.ndim(f) else np.ones(G.shape[1])
    for i in range(3):
        j=[q for q in range(3) if q!=i];s2=s[:,j].min(1);tr=np.bincount(hold3.TI,s2,hold3.NT)/hold3.NC;sc=np.bincount(hold3.SI,s2,202)/np.maximum(np.bincount(hold3.SI,minlength=202),1);v=tr[hold3.TI]+sc[hold3.SI];r=np.flatnonzero(B.b==i);a,b=r[0],r[-1]+1;d=np.flatnonzero((B.db==i)&B.wk)
        for q in range(len(FN)):
            k=np.flatnonzero(FC==q);k=k[np.argsort(-v[k])[:max(1,round(len(k)*.3))]];w=(W[np.sort(k),a:b].astype('f4')*Z[np.sort(k),None]).sum(0).astype(float);g=np.zeros(B.nd);c=np.zeros(B.nd);cells.parts(w,(LO if late else B.dO)[a:b],B.fin[a:b],B.N[a:b],B.sc[a:b],B.b[a:b],B.mu,B.di[a:b],net.COST,g,c);y=g[d]*ff[D[i]]-c[d];R[q,i]=y.mean()/(y.std()+1e-12)*252**.5
    return R
def null(seed): return run(np.random.default_rng(9000+seed).choice(np.array([-1,1],'f4'),G.shape[1])).mean(1)
if __name__=='__main__':
    t=time.time();n,c=int(sys.argv[1]),int(sys.argv[2]);B=cells.B=Box(M+'select.npz');IX=net.IX=np.load(M+'cells.npz')['ix'];hold3.TI=IX//202*2+(IX%202)//101;hold3.SI=IX%202;hold3.NT=len(B.T)*2;cnt=np.bincount(hold3.TI,minlength=hold3.NT);hold3.NC=np.maximum(cnt,1);net.COST=float(sys.argv[3])
    P_=json.load(open(rb_path.HERE+'/parts.json'));FN=sorted({x[1] for x in P_['T']});FC=np.array([FN.index(P_['T'][q][1]) for q in IX//202]);W=np.zeros((len(IX),len(B.x)),'f2');G=[];K=[];e=0
    with ProcessPoolExecutor(2) as P:
        for o,g,k in P.map(net.job,[(q,c) for q in range(len(B.T))]): W[e:e+len(o)]=o/net.SC*1e4;G.append(g);K.append(k);e+=len(o)
    wk=B.wk;G=np.concatenate(G)[:,wk];K=np.concatenate(K)[:,wk];db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];Z=1e-4/(G-K).std(1);LO=np.load(M+'late.npy')
    a,l=run(1.),run(1.,True);net.COST=1e-9;K0=K;z=run(1.);net.COST=float(sys.argv[3]);print('組',c,'秒',round(time.time()-t),flush=True)
    with ProcessPoolExecutor(2) as P: U=np.array(list(P.map(null,range(n),chunksize=5)))
    np.savez(M+f'fam{c}.npz',a=a,l=l,U=U)
    for q in np.argsort(-a.mean(1)): print(('短','中')[c],FN[q],'ます目',int((FC==q).sum()),'A',a[q].mean().round(2),'3つ',a[q].round(2),'5分遅れ',l[q].mean().round(2),'費用0',z[q].mean().round(2),'位置%',round((U[:,q]<a[q].mean()).mean()*100,1))
    print('この組の最高',a.mean(1).max().round(2),'秒',round(time.time()-t))

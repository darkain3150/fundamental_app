"""109巡目: 候補2に足した時の上がり幅で選ぶ。使い方: add2.py 世界の数 組(0/1/2) 費用の割合"""
import sys,time,numpy as np,rb_path,cells,hold3,net,judge
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M
def up(Y):
    """Y: 揺れを候補2の半分にそろえた損益。期間ごとの上がり幅"""
    return np.stack([(Y[:,D[i]]+yc[D[i]]).mean(1)/(Y[:,D[i]]+yc[D[i]]).std(1)*252**.5-base[i] for i in range(3)],1)
def run(f,late=False):
    R=np.zeros((2,3));ff=f if np.ndim(f) else np.ones(G.shape[1],'f4');s=up(G*ff*S[:,None]-K*S[:,None])
    for i in range(3):
        j=[q for q in range(3) if q!=i];P=hold3.pick(s[:,j].min(1));r=np.flatnonzero(B.b==i);a,b=r[0],r[-1]+1;d=np.flatnonzero((B.db==i)&B.wk)
        for m,k in((0,np.sort(P[0])),(1,np.sort(P[2]))):
            h=.5*yc.std()/((G[k][:,TR[i]]*ff[TR[i]]-K[k][:,TR[i]])*S[k,None]).sum(0).std()
            w=(W[k,a:b].astype('f4')*(S[k,None]*h)).sum(0).astype(float)/net.SC;g=np.zeros(B.nd);c=np.zeros(B.nd);cells.parts(w,(LO if late else B.dO)[a:b],B.fin[a:b],B.N[a:b],B.sc[a:b],B.b[a:b],B.mu,B.di[a:b],net.COST,g,c);y=g[d]*ff[D[i]]-c[d]+yc[D[i]];R[m,i]=y.mean()/y.std()*252**.5-base[i]
    return R
def null(seed): return run(np.random.default_rng(11000+seed).choice(np.array([-1,1],'f4'),G.shape[1])).mean(1)
if __name__=='__main__':
    t=time.time();n,c=int(sys.argv[1]),int(sys.argv[2]);net.COST=float(sys.argv[3]);B=cells.B=Box(M+'select.npz');IX=net.IX=np.load(M+'cells.npz')['ix'];hold3.TI=IX//202*2+(IX%202)//101;hold3.SI=IX%202;hold3.NT=len(B.T)*2;cnt=np.bincount(hold3.TI,minlength=hold3.NT);hold3.NC=np.maximum(cnt,1);hold3.OKT=cnt>=30
    w2=judge.cand2(B);g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w2,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,net.COST,g,k);wk=B.wk;yc=((g-k)[wk]).astype('f4');yc/=yc.std();db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];TR=[np.flatnonzero(db!=i) for i in range(3)];base=[yc[q].mean()/yc[q].std()*252**.5 for q in D];print('候補2(同じ費用)',np.round(base,2),flush=True)
    W=np.zeros((len(IX),len(B.x)),'f2');G=[];K=[];e=0
    with ProcessPoolExecutor(2) as P:
        for o,g,k in P.map(net.job,[(q,c) for q in range(len(B.T))]): W[e:e+len(o)]=o;G.append(g);K.append(k);e+=len(o)
    G=np.concatenate(G)[:,wk];K=np.concatenate(K)[:,wk];S=(.5/(G-K).std(1)).astype('f4');LO=np.load(M+'late.npy');a,l=run(1.),run(1.,True);print('秒',round(time.time()-t),flush=True)
    U=np.array([null(s) for s in range(n)]);np.savez(M+f'add{c}.npz',a=a,l=l,U=U)
    for m in(0,1): print(('短','中','長')[c],('ます目','足し算')[m],'上がり幅',a[m].mean().round(3),'3つ',a[m].round(2),'5分遅れ',l[m].mean().round(3),'位置%',round((U[:,m]<a[m].mean()).mean()*100,1),'無作為の中央',np.median(U[:,m]).round(3))
    print('秒',round(time.time()-t))

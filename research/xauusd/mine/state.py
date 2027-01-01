"""112巡目: 候補2の状態を場面にして、足した時の上がり幅で選ぶ。使い方: state.py 世界の数 組(0/1/2) 費用の割合"""
import sys,time,numpy as np,rb_path,cells,hold3,net,judge
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M
NM=('大きい買い','大きい売り','小さい','とても大きい','1日負け','1日勝ち','20日負け','20日勝ち','向きが入れ替わった')
def fields(B,w):
    """場面を候補2の状態に置き換え、回数が足りるます目の番号を返す。値は1つ前の節目まで"""
    from score import walk
    n=len(w);e=w*B.N;f=np.zeros((9,n),bool);y=w*B.dO;same=lambda i,k:(i>=k)&(B.b[np.maximum(i-k,0)]==B.b[i])
    for q in range(B.nb):
        r=np.flatnonzero(B.b==q);x=e[r];m=np.cumsum(np.abs(x))/np.arange(1,len(r)+1);z=np.r_[0,(x/np.maximum(m,1e-12))[:-1]];cs=np.r_[0,np.cumsum(y[r])]                 # cs[i]: 節目 i の値段までに確定した損益
        p=np.arange(len(r));d=lambda k:np.where(p>=k,cs[p]-cs[np.maximum(p-k,0)],0.);flip=np.r_[False,np.sign(z[1:])*np.sign(z[:-1])<0];c=np.cumsum(flip);f[:,r]=[z>.5,z<-.5,np.abs(z)<=.5,np.abs(z)>1.5,d(46)<0,d(46)>0,d(920)<0,d(920)>0,(c-c[np.maximum(p-46,0)])>0];f[:,r[:920]]=False
    F=np.zeros((100,n),bool);F[:9]=f;B.F=F;print('場面の割合',dict(zip(NM,f.mean(1).round(2))));o=[];t=np.zeros(n)
    for a in range(len(B.T)):
        for s in(0,1):
            for k in range(9):
                walk(B.T[a]&F[k],B.all,1.-2*s,4,0.,0.,B.x,B.N,B.st,B.b,t);h=(t!=0)&np.r_[True,t[1:]!=t[:-1]]
                if np.bincount(B.b[h],minlength=B.nb).min()>=30: o.append(a*202+s*101+k+1)
    print('ます目',len(o),flush=True);return np.array(o)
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
    t=time.time();n,c=int(sys.argv[1]),int(sys.argv[2]);net.COST=float(sys.argv[3]);B=cells.B=Box(M+'select.npz');w2=judge.cand2(B);IX=net.IX=fields(B,w2);hold3.TI=IX//202*2+(IX%202)//101;hold3.SI=IX%202;hold3.NT=len(B.T)*2;cnt=np.bincount(hold3.TI,minlength=hold3.NT);hold3.NC=np.maximum(cnt,1);hold3.OKT=cnt>=30
    g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w2,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,net.COST,g,k);wk=B.wk;yc=((g-k)[wk]).astype('f4');yc/=yc.std();db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];TR=[np.flatnonzero(db!=i) for i in range(3)];base=[yc[q].mean()/yc[q].std()*252**.5 for q in D];print('候補2(同じ費用)',np.round(base,2),flush=True)
    W=np.zeros((len(IX),len(B.x)),'f2');G=[];K=[];e=0
    with ProcessPoolExecutor(2) as P:
        for o,g,k in P.map(net.job,[(q,c) for q in range(len(B.T))]): W[e:e+len(o)]=o;G.append(g);K.append(k);e+=len(o)
    G=np.concatenate(G)[:,wk];K=np.concatenate(K)[:,wk];S=(.5/(G-K).std(1)).astype('f4');LO=np.load(M+'late.npy');a,l=run(1.),run(1.,True);print('秒',round(time.time()-t),flush=True)
    U=np.array([null(s) for s in range(n)]);np.savez(M+f'state{c}.npz',a=a,l=l,U=U)
    for m in(0,1): print(('短','中','長')[c],('ます目','足し算')[m],'上がり幅',a[m].mean().round(3),'3つ',a[m].round(2),'5分遅れ',l[m].mean().round(3),'位置%',round((U[:,m]<a[m].mean()).mean()*100,1),'無作為の中央',np.median(U[:,m]).round(3))
    print('秒',round(time.time()-t))

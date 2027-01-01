"""105巡目: 持つ長さの組3×選び方3。無作為の世界の最高と比べる。使い方: hold3.py 世界の数"""
import sys,json,time,numpy as np,rb_path,cells
from concurrent.futures import ProcessPoolExecutor
from score import Box,walk,HOLD
M=rb_path.M;HC=(HOLD[:2],HOLD[2:4],HOLD[4:])
def job(a):
    t,c=a;B=cells.B;EX=[(h,x,y,z) for h in HC[c] for x in(0.,1.) for y in(0.,1.) for z in(0,1)];G=np.zeros((202,B.nd),'f4');K=np.zeros((202,B.nd),'f4');w=np.zeros(len(B.x))
    for s,sd in enumerate((1.,-1.)):
        for f in range(-1,100):
            k=B.all if f<0 else B.F[f];sig=B.T[t]&k;g=np.zeros(B.nd);q=np.zeros(B.nd);r=s*101+f+1;n=0
            for h,x,y,z in EX:
                if f<0 and z: continue
                walk(sig,k if z else B.all,sd,h,x,y,B.x,B.N,B.st,B.b,w);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,200.,g,q);n+=1
            G[r]=g/n;K[r]=q/n
    return G,K
def pick(s2):
    """s2: ます目ごとの点(2期間の悪い方)。3つの選び方の重み"""
    tr=np.bincount(TI,s2,NT)/NC;sc=np.bincount(SI,s2,202)/np.maximum(np.bincount(SI,minlength=202),1);o=[np.argsort(-s2)[:100]];v=np.where(OKT,tr,-9);b=np.argsort(-v)[:10];o.append(np.flatnonzero(np.isin(TI,b)));o.append(np.argsort(-(tr[TI]+sc[SI]))[:100]);return o
def A(Y,Z):
    s=cells.sh(Y,D);R=np.zeros((3,3))
    for i in range(3):
        j=[q for q in range(3) if q!=i]
        for m,k in enumerate(pick(s[:,j].min(1))): y=(Y[k][:,D[i]]*Z[k,None]).mean(0);R[m,i]=y.mean()/y.std()*252**.5
    return R
def null(a): seed,c=a;G,K,Z=X[c];f=np.random.default_rng(7000+seed).choice(np.array([-1,1],'f4'),G.shape[1]);return seed,c,A(G*f-K,Z).mean(1)
if __name__=='__main__':
    t=time.time();B=cells.B=Box(M+'select.npz');n=int(sys.argv[1]);ix=np.load(M+'cells.npz')['ix'];TI=ix//202*2+(ix%202)//101;SI=ix%202;NT=len(B.T)*2;cnt=np.bincount(TI,minlength=NT);NC=np.maximum(cnt,1);OKT=cnt>=30;wk=B.wk;db=B.db[wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];X=[]
    with ProcessPoolExecutor(4) as P:
        for c in range(3): R=list(P.map(job,[(q,c) for q in range(len(B.T))]));G=np.concatenate([r[0] for r in R])[ix][:,wk];K=np.concatenate([r[1] for r in R])[ix][:,wk];X.append((G,K,1/(G-K).std(1)))
    print('ます目',len(ix),'きっかけ×向き',OKT.sum(),'秒',round(time.time()-t),flush=True);a=[A(G-K,Z) for G,K,Z in X];a0=[A(G,Z) for G,K,Z in X]
    U=np.zeros((n,3,3))
    with ProcessPoolExecutor(3) as P:
        for s,c,v in P.map(null,[(s,c) for s in range(n) for c in range(3)],chunksize=6): U[s,c]=v
    V=np.array([x.mean(1) for x in a]);NM=('短','中','長');S=('ます目','きっかけ','足し算')
    for c in range(3):
        for m in range(3): print(NM[c],S[m],'A',V[c,m].round(2),'3つ',a[c][m].round(2),'費用0',a0[c][m].mean().round(2),'位置%',round((U[:,c,m]<V[c,m]).mean()*100,1),'無作為の中央',np.median(U[:,c,m]).round(2))
    mx=U.max((1,2));p=(mx<V.max()).mean()*100;print('最高',V.max().round(2),'無作為の最高の中央',np.median(mx).round(2),'95%点',np.percentile(mx,95).round(2),'位置%',round(p,1),'★選び方に力あり' if p>=95 and V.max()>=.5 else '線に届かない','秒',round(time.time()-t));np.save(M+'hold3.npy',V)
    P_=json.load(open(rb_path.HERE+'/parts.json'))
    for c in range(3):
        G,K,Z=X[c];s=cells.sh(G-K,D).min(1);tr=np.where(OKT,np.bincount(TI,s,NT)/NC,-9);print(NM[c],'きっかけの上位(3期間)',[(('買い','売り')[q%2]+P_['T'][q//2][0],round(tr[q],2)) for q in np.argsort(-tr)[:8]])

"""56巡目: 1つにまとめた今の組を、政策金利込みで口座に通す。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r15,r25,r28,r29,r33
from r51 import *
A0,B0=b0(),n3();s0,s3=cut(r15.day(grid(A0[0],A0[1])[0])).std(),cut(r15.day(grid(B0[0],B0[1])[0])).std();SM=A0[2]/s0+B0[2]/s3
R_=walk(SM,O,H,L,C,ST,200.);P1=SM/(cut(r15.day(grid(R_[0],R_[1])[0])).std()*252**.5);UD,Mo,G=r28.UD,r29.Mo,r29.G
def hist(s,add,W=P1):
    g=np.random.default_rng(s).integers(0,47,47) if s>=0 else np.arange(47);J=np.concatenate([G[m] for m in g]);cum=0.;X=[];U=[];u0=0
    for m in g: k=G[m];X.append(np.full(len(k),cum-O[k[0]]));cum+=C[k[-1]]-O[k[0]];d=UD[k]-UD[k[0]];U.append(d+u0);u0+=d[-1]+1
    X=np.concatenate(X);N=NT[J].copy();N[np.cumsum([0]+[len(G[m]) for m in g[:-1]])]=1;return W[J]/2,W[J]/2,O[J]+X,H[J]+X,L[J]+X,C[J]+X,C[J]*(RT[J]+add)/100,ST[J],np.concatenate(U),N
TG=range(12,28,2);JJ=list(itertools.product((0.,1.,2.),(0.,.2),TG))
def job(s): h={a:hist(s,a) for a in(0.,1.,2.)};return [r33.seq(*h[a],float(t),fl,1.,93.,200.) for a,fl,t in JJ]
def table(z,X):
    T=pd.DataFrame([dict(上乗せ=j[0],下限=j[1],揺れ=j[2],元の並び年回数=z[k][0]/3.92,失格=z[k][1],七に届く=z[k][2],最悪日=z[k][3],最低=z[k][4],含み損=z[k][5],並替年回数=X[:,k,0].mean()/3.92,下位10=np.quantile(X[:,k,0],.1)/3.92,並替失格=X[:,k,1].mean(),並替七=X[:,k,2].mean()) for k,j in enumerate(JJ)]);T['通過']=np.where((T.元の並び年回数>=3)&(T.失格==0)&(T.並替年回数>=3)&(T.並替失格+T.並替七<=.05),'★','');return T
if __name__=='__main__':
    print('まとめた組',f(r15.day(grid(R_[0]+carry(R_[2]),R_[1])[0])))
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(job,range(500),chunksize=10)),float)
    T=table(job(-1),X);print(T.round(2).to_string());print('通過',(T.通過=='★').sum());print('終了')

"""155巡目: 151・152巡目の選び方を、無作為に選んだ1,000通りと比べる。決めごとは TICK_RESULTS.md。使い方: rand155.py 200 1"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'conc147.py');s_=open(p_,encoding='utf-8').read();exec(compile(s_[:s_.index("if __name__=='__main__'")].replace("os.path.join(os.path.dirname(os.path.abspath(__file__)),'long144.py')","os.path.join(os.path.dirname(p_),'long144.py')"),p_,'exec'))
def ujob(a):
    for u in range(a,min(a+10,len(UE))):
        for e in UE[u][1]: pos(*UE[u][0],e);PU[u]+=(W_/len(UE[u][1])).astype('f4')
        g,k=gk(PU[u].astype(float));YU[u]=(g-k)[B.wk]
def units():
    global PU,YU
    PU=share((len(UE),len(B.x)),'f4');YU=share((len(UE),int(B.wk.sum())),'f4')
    with mp.get_context('fork').Pool(4) as P: P.map(ujob,range(0,len(UE),10))
    return PU,YU
n_=lambda B_,w:one_(B_,w)
def one_(B_,w): g=np.zeros(B_.nd);k=np.zeros(B_.nd);cells.parts(w,B_.dO,B_.fin,B_.N,B_.sc,B_.b,np.zeros(3),B_.di,C,g,k);return g,k
def band_(B_,w,h=.25):
    o=np.zeros(len(w))
    for i in range(3): m=B_.b==i;o[m]=net.band(w[m],B_.N[m],B_.st[m],B_.b[m],h*np.abs(w[m]*B_.N[m]).mean())
    return o
if __name__=='__main__':
    t0=time.time();L_=np.array([(t,s,e) for t in KT for s in(0,1) for e in EL]);BB=B;okB=run7()[2].copy();W0=(W_,NO);cB=judge.cand2(BB);switch();okA=run7()[2].copy();BA=B;L2=L_[okA&okB];tk=L2[:,0]*2+L2[:,1];UE=[((int(u//2),int(u%2)),[int(e) for e in L2[tk==u,2]]) for u in np.unique(tk) if (tk==u).sum()>=5];sd=np.array([u[0][1] for u in UE]);print('単位',len(UE),flush=True)
    P5=np.load(M+'past_05.npz');cA=P5['W'][np.searchsorted(P5['ms'],BA.ms)];UA=units();B=cells.B=BB;W_,NO=W0;UB=units();print('持ち高の表 秒',round(time.time()-t0),flush=True);iN=lambda B_:np.where(B_.N>0,1/np.where(B_.N>0,B_.N,1),0.)
    def setup(B1,U1,c1,B2,U2,c2):
        f=lambda B_,w:(lambda z:(z[0]-z[1])[B_.wk])(one_(B_,w));X=np.stack([np.ones(int(B1.wk.sum())),f(B1,c1),f(B1,iN(B1))],1);Y=U1[1].astype(float);Y=np.array(Y)
        for s in(0,1): Y[sd==s]-=Y[sd==s].mean(0)
        R=Y-(X[:,1:]@np.linalg.lstsq(X,Y.T,rcond=None)[0][1:]).T;top=np.argsort(-sr(R))[:len(UE)//10];M1,M2=[[U[0][sd==s].mean(0).astype(float) for s in(0,1)] for U in(U1,U2)];v1=one_(B1,c1)[0][B1.wk].std();base=sr(f(B2,band_(B2,c2)))
        def diff(i):
            b=(sd[i]==1).mean();w1,w2=[U[0][i].mean(0).astype(float)-(1-b)*m[0]-b*m[1] for U,m in((U1,M1),(U2,M2))];h=(w1*B1.N).mean();w1=w1-h*iN(B1);w2=w2-h*iN(B2);q=.5*v1/one_(B1,w1)[0][B1.wk].std();return sr(f(B2,band_(B2,c2+q*w2)))-base
        return top,diff
    SU=[setup(BA,UA,cA,BB,UB,cB),setup(BB,UB,cB,BA,UA,cA)];real=[d(t) for t,d in SU];print('本物の差(151・152巡目の値は 0.065・0.048)',np.round(real,3),flush=True)
    def draw(j): r=np.random.default_rng([155,j]);return [d(r.choice(len(UE),len(t),replace=False)) for t,d in SU]
    with mp.get_context('fork').Pool(4) as P: U=np.array(P.map(draw,range(1000),chunksize=5))
    for n,v,u in(('前半→後半',real[0],U[:,0]),('後半→前半',real[1],U[:,1]),('2方向の平均',np.mean(real),U.mean(1))): print(n,'差',round(float(v),3),'無作為の中央',np.median(u).round(3),'95%点',np.percentile(u,95).round(3),'位置%',round((u<v).mean()*100,1))
    print('秒',round(time.time()-t0))

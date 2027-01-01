"""117巡目: 全部の入り方を平均した1つの持ち高で、量の変え方7つを比べる。決めごとは TICK_RESULTS.md"""
import time,numpy as np,rb_path,cells,judge,lexrun as m
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M;C=.0086;NM=('追う1','半分利確','3分割利確','建て増し','買い下がり','5日','損切り1')
@njit(cache=True)
def walk3(sig,side,md,x,N,st,b,out):
    """out に持ち高(量×向き/値幅)を足し込む"""
    n=len(x);q=0.;a=c=0;e=pk=u=av=0.
    for i in range(n):
        if i and b[i]!=b[i-1]: q=0.
        if q>0:
            a+=1;v=x[i]*side;pk=max(pk,v);z=a>=230
            if md<=3 and pk-v>=u: z=True
            if md==4 and (v-av>=.5*u or e-v>=1.5*u): z=True
            if md==6 and e-v>=u: z=True
            if z: q=0.
            elif md==1 and c==0 and v-e>=.5*u: q=.5;c=1
            elif md==2:
                if c==0 and v-e>=.5*u: q-=1/3;c=1
                if c==1 and v-e>=u: q-=1/3;c=2
            elif md==3 and c<2 and v-e>=.5*u*(c+1) and not st[i]: q+=1/3;c+=1
            elif md==4 and c<2 and e-v>=.5*u*(c+1) and not st[i]: av=(av*(c+1)+v)/(c+2);q+=1/3;c+=1
        if q<=1e-9 and sig[i] and not st[i] and N[i]>0: u=N[i];e=pk=av=x[i]*side;a=c=0;q=1/3 if md in(3,4) else 1.
        if q>0: out[i]+=q*side/u
def job(k):
    o=np.zeros((7,len(B.x)))
    for t in KT[k::4]:
        for s in(1.,-1.):
            for d in range(7): walk3(B.T[t],s,d,B.x,B.N,B.st,B.b,o[d])
    return o
sh=lambda y:y.mean(-1)/y.std(-1)*252**.5
def parts(w,dO):
    g=np.zeros(B.nd);k=np.zeros(B.nd);h=np.zeros(B.nd);cells.parts(w,dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,C,g,k);cells.parts(w,dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,h,np.zeros(B.nd));return g[B.wk],(k-(h-g))[B.wk],k[B.wk]
def ups(Y):
    """Y: 形×日。全体の揺れを候補2の半分にそろえて足した上がり幅"""
    Y=Y*.5/Y.std(1)[:,None];return np.stack([sh(Y[:,d]+yc[d])-sh(yc[d]) for d in D],1)
def run(f,G,K):
    u=ups(G*f-K);r=[];c=[]
    for p in range(3): o=[a for a in range(3) if a!=p];k=int(u[:,o].min(1).argmax());c.append(k);r.append(u[k,p])
    return np.array([r,u.mean(0)]),c,u
if __name__=='__main__':
    t0=time.time();B=cells.B=Box(M+'lex_tmp.npz');KT=np.load(M+'lex_eff.npz')['KT']
    # 手で追える点検
    x=np.array([10.,10,10.5,11,11.5,10.5,10.4]);n=len(x);s=np.zeros(n,bool);s[1]=True;z=np.zeros(n,bool)
    for d in range(7): o=np.zeros(n);walk3(s,1.,d,x,np.ones(n),z,np.zeros(n,int),o);print(NM[d],o.round(2))
    o=np.zeros(n);walk3(s,1.,4,20-x,np.ones(n),z,np.zeros(n,int),o);print('買い下がり(逆行)',o.round(2))
    with ProcessPoolExecutor(4) as P: W=sum(P.map(job,range(4)))/len(KT)/2
    assert abs(W[5]).max()<1e-9;W=np.delete(W,5,0);NM=NM[:5]+NM[6:]                # 5日だけは買いと売りが同じ時に建って同じ時に閉じ、差し引き0
    db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);yc=(g-k)[B.wk];yc/=yc.std();R=[parts(w,B.dO) for w in W];G,K,KC=[np.array([r[i] for r in R]) for i in range(3)];a,c,u=run(1.,G,K);LO=np.load(M+'late.npy');L=[parts(w,LO) for w in W];ul=ups(np.array([l[0]-l[1] for l in L]));late=[np.mean([ul[c[p],p] for p in range(3)]),ul.mean()]
    print('候補2',[round(float(sh(yc[d])),2) for d in D],'秒',round(time.time()-t0))
    for d in range(6): y=G[d]-K[d];print(NM[d],'売りの割合',round(float((W[d]<0).mean()),2),'相関',round(float(np.corrcoef(y,yc)[0,1]),2),'単独 費用後',[round(float(sh(y[q])),2) for q in D],'上げ下げを引いた費用前',[round(float(sh(G[d][q])),2) for q in D],'費用の重さ',[round(float(KC[d][q].mean()/G[d][q].std()*252**.5),2) for q in D],'上がり幅',u[d].round(2))
    r=np.random.default_rng(117);U=np.array([run(r.choice([-1.,1.],G.shape[1]),G,K)[0].mean(1) for _ in range(2000)]);v=a.mean(1);j=int(v.argmax());p=(U.max(1)<v[j]).mean()*100
    print('選んだ形',[NM[q] for q in c],'上がり幅',a[0].round(2),v[0].round(3),'6つの平均',a[1].round(2),v[1].round(3),'5分遅れ',np.round(late,3),'位置%',round(p,1),'95%点',np.percentile(U.max(1),95).round(3),'★線を越えた' if p>=95 and v[j]>=.2 and late[j]>=.2 else '線に届かない','秒',round(time.time()-t0))

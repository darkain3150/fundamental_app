"""152巡目: 151巡目を逆向きに当てる(2015〜2024年で選び、2006〜2014年で確かめる)。決めごとは TICK_RESULTS.md。使い方: alpha152.py 200 1"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'long144.py');s_=open(p_,encoding='utf-8').read();i_0=s_.index("if __name__=='__main__'");exec(compile(s_[:i_0],p_,'exec'))
import net
sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5
def pos(t,s,e):
    if e<NQ: qt=B.Q[2*e+s];P=(230,0.,0.,0.,0.)
    else: qt=NO;P=tuple(map(float,PX[e-NQ][1:6]))
    return walk2(B.T[t],qt,1.-2*s,*P,B.x,B.N,B.st,B.b,W_)
def gk(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);return g,k
def job7(a):
    for i in range(a,min(a+SZ,len(L_))):
        t,s,e=L_[i];pos(t,s,e);en=(W_!=0)&np.r_[True,W_[1:]!=W_[:-1]]
        if np.bincount(B.b[en],minlength=3).min()<30: continue
        g,k=gk(W_);G[i]=g[B.wk];K[i]=k[B.wk];OK[i]=1
def run7():
    global G,K,OK
    nd=int(B.wk.sum());G=share((len(L_),nd),'f2');K=share((len(L_),nd),'f2');OK=share((len(L_),),'u1')
    with mp.get_context('fork').Pool(4) as P: P.map(job7,range(0,len(L_),SZ))
    return G,K,OK.astype(bool)
def wsum(a):
    o=np.zeros(len(B.x))
    for t,s,e,c in CH[a::4]: pos(t,s,e);o+=W_*c
    return o
def total():
    with mp.get_context('fork').Pool(4) as P: return sum(P.map(wsum,range(4)))
def bd(w,h=.25):
    o=np.zeros(len(w))
    for i in np.unique(B.b): m=B.b==i;o[m]=net.band(w[m],B.N[m],B.st[m],B.b[m],h*np.abs(w[m]*B.N[m]).mean())
    return o
def dm(Y,gr): Y=Y.copy();[Y.__setitem__(gr==q,Y[gr==q]-Y[gr==q].mean(0)) for q in np.unique(gr)];return Y
CD={}
if __name__=='__main__':
    L_=np.array([(t,s,e) for t in KT for s in(0,1) for e in EL]);BB=B;GB,KB,okB=run7();dbB=BB.db[BB.wk];cB=judge.cand2(BB);switch();GA,KA,okA=run7();BA=B;P5=np.load(M+'past_05.npz');z_=np.searchsorted(P5['ms'],B.ms);assert (P5['ms'][z_]==B.ms).all();cA=P5['W'][z_];k=np.flatnonzero(okA&okB);L2=L_[k];GA,KA,GB,KB=[np.array(v[k],'f4') for v in(GA,KA,GB,KB)];GA,KA,GB,KB=GB,KB,GA,KA;BA,BB=BB,BA;ca,cb=cB,cA;B=cells.B=BA;W_=np.zeros(len(B.x));NO=np.zeros(len(B.x),bool);dbB=BB.db[BB.wk];gr=L2[:,1]*100+L2[:,2];print('形',len(L_),'両方で回数が足りる',len(k),'有限',all(np.isfinite(v).all() for v in(GA,KA,GB,KB)),flush=True)
    a,b=dm(GA,gr),dm(GB,gr);a/=a.std(1,keepdims=True);b/=b.std(1,keepdims=True);za,zb=a.mean(1)*252**.5,b.mean(1)*252**.5;rng=np.random.default_rng(147);n=1000;cc=lambda x,y:np.corrcoef(x,y)[0,1];fa,fb=[rng.choice(np.array([-1,1],'f4'),(v.shape[1],n)) for v in(a,b)];ua,ub=a@fa,b@fb;U=np.array([cc(ua[:,i],ub[:,i]) for i in range(n)]);v=cc(za,zb);print('残り方',round(v,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'大きさの比',round(float(np.polyfit(za,zb,1)[0]),3),flush=True);del a,b,ua,ub
    c_=ca;n_=lambda w:(lambda z:(z[0]-z[1])[B.wk])(gk(w));X_=np.stack([np.ones(int(B.wk.sum())),n_(c_),n_(np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.))],1);Y_=dm(GA-KA,gr);tk=L2[:,0]*2+L2[:,1];u_,iv_,ct_=np.unique(tk,return_inverse=True,return_counts=True);S_=np.zeros((len(u_),Y_.shape[1]));np.add.at(S_,iv_,Y_);S_=S_/ct_[:,None];bt=np.linalg.lstsq(X_,S_.T,rcond=None)[0];R_=S_-(X_[:,1:]@bt[1:]).T;q_=np.flatnonzero(ct_>=5);tp=q_[np.argsort(-sr(R_[q_]))[:len(q_)//10]];i=np.flatnonzero(np.isin(iv_,tp));print('単位',len(q_),'選んだ単位',len(tp),'選んだ側の除いた力',sr(R_[tp].mean(0)).round(2));del S_,R_,Y_;ug,iv,sz=np.unique(gr,return_inverse=True,return_counts=True);cw=-(np.bincount(iv[i],minlength=len(ug))/len(i)/sz)[iv];cw[i]+=1/len(i);print('重みの合計',cw.sum().round(6));CH=[(*map(int,x),float(c)) for x,c in zip(L2,cw)];nm=J_['Q']+[x[0] for x in PX];u,ct=np.unique(L2[i][:,2],return_counts=True);print('選んだ数',len(i),'考え方',nc(L2[i][:,0],'T'),'売りの割合',L2[i][:,1].mean().round(2),'終わり方',sorted([(int(c),nm[q]) for q,c in zip(u,ct)],reverse=True)[:8])
    wA=total();m_=float((wA*B.N).mean());iN=lambda B:np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.);wA=wA-m_*iN(B);print('除いたずっと買いの量',round(m_,4));r=.5*gk(ca)[0][B.wk].std()/gk(wA)[0][B.wk].std();g,kk=gk(wA);print('前半 単独 費用前・後',sr(g[B.wk]).round(2),sr((g-kk)[B.wk]).round(2));B=cells.B=BB;W_=np.zeros(len(B.x));NO=np.zeros(len(B.x),bool);wB0=total();wB=wB0-m_*iN(B);D_=[B.wk&(B.db==i) for i in range(3)]+[B.wk];F=lambda v:[float(sr(v[p]).round(2)) for p in D_]
    print('検査(費用前が別々の合計と一致)',F(gk(wB0)[0]),[float(sr(dm(GB,gr)[i].mean(0)[dbB==p]).round(2)) for p in range(3)])
    for t,w in(('幅なし',wB),('幅0.25',bd(wB))): g,kk=gk(w);print('ⓐ',t,'費用前',F(g),'費用後',F(g-kk))
    f=lambda w:(lambda z:z[0]-z[1])(gk(w));a0,a1,c0=f(bd(cb)),f(bd(cb+r*wB)),f(cb);print('候補2',F(c0),'相関',cc(c0[B.wk],f(wB)[B.wk]).round(2))
    for t,p in zip(('s1','s2','s3','全部'),D_): X_,Y_=a0[p],a1[p];m=len(X_)//5;u,v=X_[:m*5].reshape(m,5),Y_[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));d=sr(v[i].reshape(2000,-1))-sr(u[i].reshape(2000,-1));print('ⓑ',t,sr(X_).round(3),'→',sr(Y_).round(3),'差',(sr(Y_)-sr(X_)).round(3),'0以下%',round((d<=0).mean()*100,1),'誤差',d.std().round(3))
    bh=f(np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.));print('買いの時間',(wB>0).mean().round(3),'売りの時間',(wB<0).mean().round(3),'平均の持ち高(値幅単位)',(wB*B.N).mean(),'大きさ',np.abs(wB*B.N).mean(),'ずっと買いとの相関',cc(bh[B.wk],f(wB)[B.wk]).round(2))
    for h in (.5,1.): g,kk=gk(bd(wB,h));print('参考 幅',h,'費用前',F(g),'費用後',F(g-kk))
    np.savez(M+'alpha152.npz',wA=wA,wB=wB,ca=ca,cb=cb,r=r);print('終了')

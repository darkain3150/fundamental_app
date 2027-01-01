"""149巡目: 148巡目からずっと買いを除いた残りを候補2に足す。決めごとは TICK_RESULTS.md"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'late148.py');s_=open(p_,encoding='utf-8').read();exec(compile(s_[:s_.index("B=open_(")],p_,'exec'))
inv=lambda B:np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.);net_=lambda B,w:(lambda z:z[0]-z[1])(run(B,w))
A=open_('lex_past.npz');m=float((wA*A.N).mean());ra=wA-m*inv(A);q=.5*run(A,V['ca'])[0][A.wk].std()/run(A,ra)[0][A.wk].std();pa=[A.wk&(A.db==i) for i in range(3)]+[A.wk];d=net_(A,bd(A,V['ca']+q*ra));e=net_(A,bd(A,V['ca']));print('前半 候補2(幅あり)',[round(float(sr(e[p])),2) for p in pa],'足した後',[round(float(sr(d[p])),2) for p in pa],'重さ',round(float(q),2))
B=open_('lex_select.npz');c=V['cb'];rb=wB-m*inv(B);P=[B.wk&(B.db==i) for i in range(3)]+[B.wk];c0=net_(B,c);print('検査 候補2',[round(float(sr(c0[p])),2) for p in P],'残りとの相関',[round(float(cc(c0[p],net_(B,bd(B,rb))[p])),2) for p in P])
a0,a1=net_(B,bd(B,c)),net_(B,bd(B,c+q*rb));rng=np.random.default_rng(149)
for t,p in zip(('s1','s2','s3','全部'),P): X,Y=a0[p],a1[p];n=len(X)//5;u,v=X[:n*5].reshape(n,5),Y[:n*5].reshape(n,5);i=rng.integers(n,size=(3000,n));s=lambda y:y.mean(1)/y.std(1)*252**.5;D=s(v[i].reshape(3000,-1))-s(u[i].reshape(3000,-1));print(t,round(float(sr(X)),3),'→',round(float(sr(Y)),3),'差',round(float(sr(Y)-sr(X)),3),'0以下%',round((D<=0).mean()*100,1),'誤差',round(float(D.std()),3))
os.remove(M+'late148_tmp.npz')

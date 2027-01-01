"""148巡目の続き: 5分遅れと、ずっと買いの分を除いた残り。決めごとは TICK_RESULTS.md"""
import numpy as np,rb_path,cells,net,judge
from score import Box
M=rb_path.M
def open_(p):
    Z=np.load(M+p);L=len(Z['x']);t={k:Z[k] for k in Z.files if k!='Q'};[t.__setitem__(k,np.zeros((1,L),'u1')) for k in('T','F')];np.savez(M+'late148_tmp.npz',**t);return Box(M+'late148_tmp.npz')
V=np.load(M+'conc148.npz');wB,wA=V['wB'],V['wA'];sr=lambda y:y.mean()/(y.std()+1e-12)*252**.5;cc=lambda a,b:np.corrcoef(a,b)[0,1]
def run(B,w,dO=None): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO if dO is None else dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g,k
def bd(B,w,h=.25):
    o=np.zeros(len(w))
    for i in np.unique(B.b): m=B.b==i;o[m]=net.band(w[m],B.N[m],B.st[m],B.b[m],h*np.abs(w[m]*B.N[m]).mean())
    return o
B=open_('lex_select.npz');LO=np.load(M+'late.npy').astype(float);assert len(LO)==len(B.x);P=[B.wk&(B.db==i) for i in range(3)]+[B.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];inv=lambda B:np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.)
c=judge.cand2(B);g,k=run(B,c);print('検査 候補2',F(g-k))
g,k=run(B,bd(B,wB));print('148巡目 遅れなし',F(g),F(g-k));g,k=run(B,bd(B,wB),LO);print('5分遅れ 費用前・後',F(g),F(g-k))
A=open_('lex_past.npz');m=float((wA*A.N).mean());mb=float((wB*B.N).mean());print('平均の持ち高(値幅単位) 前半',round(m,4),'後半',round(mb,4),'前半の買いの時間',(wA>0).mean().round(3))
for t,B_,w in(('前半',A,wA),('後半',B,wB)):
    PP=[B_.wk&(B_.db==i) for i in range(3)]+[B_.wk];FF=lambda v:[round(float(sr(v[p])),2) for p in PP];h=m*inv(B_);r=w-h
    for n,x in(('ずっと買い(前半の平均の量)',h),('残り(幅なし)',r),('残り(幅0.25)',bd(B_,r))): g,k=run(B_,x);print(t,n,'費用前',FF(g),'費用後',FF(g-k))
    gh=run(B_,h);gw=run(B_,w);print(t,'ずっと買いとの相関',round(float(cc((gh[0]-gh[1])[B_.wk],(gw[0]-gw[1])[B_.wk])),2))
B=open_('lex_select.npz');a=1.31;rho=cc((lambda z:z[0]-z[1])(run(B,c))[B.wk],(lambda z:z[0]-z[1])(run(B,bd(B,wB)))[B.wk]);print('足す価値の境目(W164)',round(a*((1.25+rho)**.5-1)/.5,2),'相関',round(rho,2))

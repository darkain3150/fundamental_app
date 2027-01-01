"""154巡目: どの時間帯の動きが、どの時間帯へつながるか。決めごとは TICK_RESULTS.md"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'late148.py');s_=open(p_,encoding='utf-8').read();exec(compile(s_[:s_.index("B=open_(")],p_,'exec'))
import pandas as pd,feat
FM=np.array([(t,a,g,h) for t in range(0,46,2) for a in(2,4,8) for g in range(0,37,2) for h in(2,4,8,16)])
def grid(B):
    q=pd.DatetimeIndex(feat.g.ny(B.ms));q=q.tz_localize(None) if q.tz is not None else q;d=(q+pd.Timedelta('6h')).normalize();sl=np.asarray(((q-d)+pd.Timedelta('6h'))//pd.Timedelta('30min')).astype(int);key=pd.factorize(pd.MultiIndex.from_arrays([d,B.b]))[0];nd=key.max()+1;ok=(sl>=0)&(sl<46);f=key*46+sl;r=np.zeros(nd*46+100);r[f[ok]]=np.where(B.N[ok]>0,B.dO[ok]/np.where(B.N[ok]>0,B.N[ok],1),0);seg=np.zeros(nd,int);seg[key]=B.b;wd=np.zeros(nd,int);wd[key]=d.dayofweek
    return r,f,ok,nd,seg,wd
def pnl(B):
    r,f,ok,nd,seg,wd=grid(B);c=np.r_[0,np.cumsum(r)];u=np.flatnonzero((wd<5)&(np.r_[seg[1:],-1]==seg));Y=np.zeros((len(FM),len(u)),'f4');S=np.zeros_like(Y)
    for k,(t,a,g,h) in enumerate(FM): z=u*46+t;s=np.sign(c[z+a]-c[z]);Y[k]=s*(c[z+a+g+h]-c[z+a+g]);S[k]=s
    return Y,S,u,seg[u]
A=open_('lex_past.npz');YA,SA,uA,_=pnl(A);B=open_('lex_select.npz');YB,SB,uB,gB=pnl(B);Z=lambda Y:Y.mean(1)/(Y.std(1)+1e-12)*252**.5;za,zb=Z(YA),Z(YB);rng=np.random.default_rng(154);n=2000;v=cc(za,zb)
na,nb=[((Y/(Y.std(1,keepdims=True)+1e-12))@rng.choice(np.array([-1,1],'f4'),(Y.shape[1],n)))/Y.shape[1] for Y in(YA,YB)];U=np.array([cc(na[:,i],nb[:,i]) for i in range(n)]);print('形',len(FM),'日',YA.shape[1],YB.shape[1],'残り方',round(float(v),3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'大きさの比',round(float(np.polyfit(za,zb,1)[0]),3),'前半の範囲',za.min().round(2),za.max().round(2))
k=np.argsort(-np.abs(za))[:len(FM)//10];o=np.sign(za[k]);cl=lambda s:f'{(18*60+s*30)%1440//60:02d}:{s*30%60:02d}';print('選んだ数',len(k),'続く側の割合',(o>0).mean().round(2));[print('  ','合図',cl(FM[i][0]),'+',FM[i][1]/2,'h 持つ',cl(FM[i][:3].sum()),'+',FM[i][3]/2,'h','続く' if za[i]>0 else '逆',za[i].round(2),'後半',(zb[i]*np.sign(za[i])).round(2)) for i in k[:12]]
print('選んだ形の後半の平均(符号をそろえた年率)',(zb[k]*o).mean().round(3),'プラスの割合',(zb[k]*o>0).mean().round(2))
def pos(B,S,u):
    r,f,ok,nd,seg,wd=grid(B);D=np.zeros(nd*46+200)
    for i,q in zip(k,o): t,a,g,h=FM[i];z=u*46+t+a+g;np.add.at(D,z,S[i]*q);np.add.at(D,z+h,-S[i]*q)
    e=np.cumsum(D)/len(k);w=np.zeros(len(B.x));w[ok]=e[f[ok]];return np.where(B.N>0,w/np.where(B.N>0,B.N,1),0.)
wa,wb=pos(A,SA,uA),pos(B,SB,uB);P=[B.wk&(B.db==i) for i in range(3)]+[B.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];g,c_=run(A,wa);print('前半 費用前・後',round(float(sr(g[A.wk])),2),round(float(sr((g-c_)[A.wk])),2))
for t,w in(('幅なし',wb),('幅0.25',bd(B,wb))): g,c_=run(B,w);print('②',t,'費用前',F(g),'費用後',F(g-c_))
net_=lambda w:(lambda z:z[0]-z[1])(run(B,w));cb=V['cb'];q=.5*run(A,V['ca'])[0][A.wk].std()/run(A,wa)[0][A.wk].std();c0=net_(cb);lg=net_(np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.));y=net_(bd(B,wb));print('検査 候補2',F(c0),'候補2との相関',round(float(cc(c0[B.wk],y[B.wk])),2),'買いの時間',(wb>0).mean().round(2),'ずっと買いとの相関',round(float(cc(lg[B.wk],y[B.wk])),2));a0,a1=net_(bd(B,cb)),net_(bd(B,cb+q*wb))
for t,p in zip(('s1','s2','s3','全部'),P): X,Y=a0[p],a1[p];m=len(X)//5;u_,v_=X[:m*5].reshape(m,5),Y[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));s=lambda y:y.mean(1)/y.std(1)*252**.5;d=s(v_[i].reshape(2000,-1))-s(u_[i].reshape(2000,-1));print('③',t,round(float(sr(X)),3),'→',round(float(sr(Y)),3),'差',round(float(sr(Y)-sr(X)),3),'0以下%',round((d<=0).mean()*100,1),'誤差',round(float(d.std()),3))
os.remove(M+'late148_tmp.npz')

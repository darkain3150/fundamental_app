"""156巡目: 残ると分かった4つの源を1つの持ち高にまとめ、候補2に足す。決めごとは TICK_RESULTS.md"""
import os
H_=os.path.dirname(os.path.abspath(__file__))
def part(f,end,G): p=os.path.join(H_,f);s=open(p,encoding='utf-8').read();exec(compile(s[:s.index(end)],p,'exec'),G);return G
G=part('link154.py',"\nA=open_(",dict(__file__=os.path.join(H_,'link154.py')));globals().update({k:G[k] for k in('np','open_','run','bd','sr','cc','FM','grid','pnl','M','judge')})
K=part('mkt142.py',"\ns=lambda y",dict(__file__=os.path.join(H_,'mkt142.py')))
A,B=open_('lex_past.npz'),open_('lex_select.npz');P5=np.load(M+'past_05.npz');cA=P5['W'][np.searchsorted(P5['ms'],A.ms)];cB=judge.cand2(B);inv=lambda X:np.where(X.N>0,1/np.where(X.N>0,X.N,1),0.);Z=lambda Y:Y.mean(1)/(Y.std(1)+1e-12)*252**.5
V1,V2=np.load(M+'alpha151.npz'),np.load(M+'alpha152.npz')
def trig(rev): return (V2['wA'],V2['wB']) if rev else (V1['wA'],V1['wB'])
def link(tr,te):
    Y,S,u,_=pnl(tr);z=Z(Y);k=np.argsort(-np.abs(z))[:len(FM)//10]
    def pos(X):
        r,f,ok,nd,seg,wd=grid(X);_,S,u,_=pnl(X);D=np.zeros(nd*46+200)
        for i in k: t,a,g,h=FM[i];q=u*46+t+a+g;v=S[i]*np.sign(z[i]);np.add.at(D,q,v);np.add.at(D,q+h,-v)
        w=np.zeros(len(X.x));w[ok]=(np.cumsum(D)/len(k))[f[ok]];return w*inv(X)
    return pos(tr),pos(te)
TF=np.array([(t,h) for h in(2,4,8,16) for t in range(0,46,2)])
def clock(tr,te):
    r,f,ok,nd,seg,wd=grid(tr);c=np.r_[0,np.cumsum(r)];u=np.flatnonzero((wd<5)&(np.r_[seg[1:],-1]==seg));Y=np.array([c[u*46+t+h]-c[u*46+t] for t,h in TF])
    for h in(2,4,8,16): Y[TF[:,1]==h]-=Y[TF[:,1]==h].mean(0)
    z=Z(Y);k=np.argsort(-np.abs(z))[:max(1,len(TF)//10)];print('  時刻',[(f'{(18*60+t*30)%1440//60:02d}時',h/2,'買' if v>0 else '売') for (t,h),v in zip(TF[k],z[k])])
    def pos(X):
        r,f,ok,nd,seg,wd=grid(X);u=np.flatnonzero((wd<5)&(np.r_[seg[1:],-1]==seg));D=np.zeros(nd*46+200)
        for i in k:
            s=np.sign(z[i]);t,h=TF[i];np.add.at(D,u*46+t,s);np.add.at(D,u*46+t+h,-s)
            for t2 in range(0,46,2): np.add.at(D,u*46+t2,-s/23);np.add.at(D,u*46+t2+h,s/23)
        w=np.zeros(len(X.x));w[ok]=(np.cumsum(D)/len(k))[f[ok]];return w*inv(X)
    return pos(tr),pos(te)
def mkt(rev):
    z=K['dem'](K['WB'],0) if rev else K['dem'](K['WA'],1);s=np.sign(Z(z));nm=K['nm'];i=np.searchsorted(nm,A.ms);assert (nm[i]==A.ms).all() and (K['B'].ms==B.ms).all();a,b=(s@K['WA']/32)[i],s@K['WB']/32;return (b,a) if rev else (a,b)
net_=lambda X,w:(lambda z:(z[0]-z[1]))(run(X,w));OUT=[];rng=np.random.default_rng(156)
for rev,(tr,te,c1,c2) in enumerate(((A,B,cA,cB),(B,A,cB,cA))):
    print('== 後半→前半' if rev else '== 前半→後半');P=[te.wk&(te.db==i) for i in range(3)]+[te.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];print('検査 候補2',F(net_(te,c2)));bk=dict(きっかけ=trig(rev),時刻=clock(tr,te),市場=mkt(rev),つながり=link(tr,te));s1=s2=0;g2={}
    for n,(a,b) in bk.items():
        m=float((a*tr.N).mean()) if n!='きっかけ' else 0.;a,b=a-m*inv(tr),b-m*inv(te);v=run(tr,a)[0][tr.wk].std();s1=s1+a/v;s2=s2+b/v;g,k=run(te,b);g2[n]=g[te.wk];print(' ',n,'選ぶ側 費用前',round(float(sr(run(tr,a)[0][tr.wk])),2),'確かめる側 費用前',F(g),'費用後',F(g-k),'除いた買い',round(m,3))
    print('  互いの相関',np.corrcoef(list(g2.values())).round(2).tolist());c0=net_(te,c2)
    for h in(0.,.25,.5,1.): y=bd(te,s2,h) if h else s2;g,k=run(te,y);print('まとめ 幅',h,'費用前',F(g),'費用後',F(g-k),'候補2との相関',round(float(cc((g-k)[te.wk],c0[te.wk])),2),'買いの時間',round(float((y>0).mean()),2))
    q=.5*run(tr,c1)[0][tr.wk].std()/run(tr,s1)[0][tr.wk].std()
    for h in(.25,.5,1.):
        a0,a1=net_(te,bd(te,c2,h)),net_(te,bd(te,c2+q*s2,h));R=[]
        for p in P: X,Y=a0[p],a1[p];m=len(X)//5;u_,v_=X[:m*5].reshape(m,5),Y[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));s=lambda y:y.mean(1)/y.std(1)*252**.5;d=s(v_[i].reshape(2000,-1))-s(u_[i].reshape(2000,-1));R.append((round(float(sr(X)),3),round(float(sr(Y)),3),round(float(sr(Y)-sr(X)),3),round((d<=0).mean()*100,1),round(float(d.std()),3)))
        print('候補2に足す 幅',h,'(元,後,差,0以下%,誤差)',R)
        if h==.25: OUT.append((sr(a1[te.wk])-sr(a0[te.wk]),R[3][4]))
from math import erf
d,e=np.array(OUT,float).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print('2方向 差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1))

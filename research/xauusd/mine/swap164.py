"""164巡目: 候補2の時刻の部分を、強くそろった時だけ建てる形に入れ替える。決めごとは TICK_RESULTS.md"""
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
import base as _b
def tpart(X):
    _,D,U,V,_w=_b.get();_s=__import__('r64').pnl;c=1/_s(D['old'],U['old'],__import__('pickle').load(open(_b.P,'rb'))[0],_b.A0,_b.A2,.0053,True).std();w=np.full(len(X.ms),np.nan)
    for k in D: z=c*U[k];i=np.searchsorted(D[k]['ms'],X.ms);ok=(i<len(z))&np.isnan(w);ok[ok]=D[k]['ms'][i[ok]]==X.ms[ok];w[ok]=z[i[ok]]
    assert np.isfinite(w).all();return w
tA=P5['T'][np.searchsorted(P5['ms'],A.ms)];tB=tpart(B);print('時刻の部分の揺れ÷候補2',[round(float(run(X,t)[0][X.wk].std()/run(X,c)[0][X.wk].std()),2) for X,t,c in((A,tA,cA),(B,tB,cB))],'相関',[round(float(cc(run(X,t)[0][X.wk],run(X,c)[0][X.wk])),2) for X,t,c in((A,tA,cA),(B,tB,cB))])
net_=lambda X,w:(lambda z:(z[0]-z[1]))(run(X,w));OUT=[];rng=np.random.default_rng(156)
for rev,(tr,te,c1,c2) in enumerate(((A,B,cA,cB),(B,A,cB,cA))):
    print('== 後半→前半' if rev else '== 前半→後半');P=[te.wk&(te.db==i) for i in range(3)]+[te.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];print('検査 候補2',F(net_(te,c2)));bk=dict(きっかけ=trig(rev),時刻=clock(tr,te),市場=mkt(rev),つながり=link(tr,te));s1=s2=0;g2={}
    for n,(a,b) in bk.items():
        m=float((a*tr.N).mean()) if n!='きっかけ' else 0.;a,b=a-m*inv(tr),b-m*inv(te);v=run(tr,a)[0][tr.wk].std();s1=s1+a/v;s2=s2+b/v;g,k=run(te,b);g2[n]=g[te.wk];print(' ',n,'選ぶ側 費用前',round(float(sr(run(tr,a)[0][tr.wk])),2),'確かめる側 費用前',F(g),'費用後',F(g-k),'除いた買い',round(m,3))
    print('  互いの相関',np.corrcoef(list(g2.values())).round(2).tolist());c0=net_(te,c2)
    def gate(X,z,u):
        t=z*X.N;ok=X.N>0;w=np.zeros(len(t));p=0.
        for n in range(len(t)):
            if ok[n]:
                x=t[n]
                if x>=u: p=1.
                elif x<=-u: p=-1.
                elif p*x<0: p=0.
                w[n]=p/X.N[n]
        return w
    t1_,t2_=(tB,tA) if rev else (tA,tB);U=float(np.percentile(np.abs(s1*tr.N)[tr.N>0],90));yt,y=gate(tr,s1,U),gate(te,s2,U);q=run(tr,t1_)[0][tr.wk].std()/run(tr,yt)[0][tr.wk].std()
    a0=net_(te,bd(te,c2,.25));r0=bd(te,c2-t2_,.25);z0=net_(te,r0);a1=net_(te,bd(te,c2-t2_,.25)+q*y);X,Y=a0[te.wk],a1[te.wk];m=len(X)//5;i=rng.integers(m,size=(2000,m));s=lambda y:y.mean(1)/y.std(1)*252**.5;f=lambda v:v[:m*5].reshape(m,5)[i].reshape(2000,-1);d=s(f(Y))-s(f(X));e=s(f(Y))-s(f(z0[te.wk]));R=(float(sr(Y)-sr(X)),float(d.std()));R2=(float(sr(Y)-sr(z0[te.wk])),float(e.std()))
    print('元',F(a0),'時刻だけ 費用後',F(net_(te,t2_)),'時刻を外す',F(z0),'入れ替え',F(a1),'差(元と)',round(R[0],3),'誤差',round(R[1],3),'0以下%',round((d<=0).mean()*100,1),'差(外しただけと)',round(R2[0],3),'誤差',round(R2[1],3),'0以下%',round((e<=0).mean()*100,1))
    OUT.append((R,R2))
from math import erf
for n,t in enumerate(('元と','外しただけと')):
    d,e=np.array([o[n] for o in OUT]).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print('2方向',t,'ならした差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1))

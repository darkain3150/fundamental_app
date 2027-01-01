"""159巡目: 4つの源を、候補2の注文の時刻を決めるためだけに使う。決めごとは TICK_RESULTS.md"""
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
def late(X,w,sg,H):
    """幅0.25 の注文を、源が反対向きの間だけ最大H節目待つ"""
    o=np.zeros(len(w));N,ST,b=X.N,X.st,X.b
    for s_ in np.unique(b):
        j=np.flatnonzero(b==s_);m=.25*np.abs(w[j]*N[j]).mean();p=0.;c=0
        for i in j:
            if N[i]>0 and not ST[i]:
                h=m/N[i];q=w[i]-h if p<w[i]-h else w[i]+h if p>w[i]+h else p
                if q==p: c=0
                elif (q-p)*sg[i]<0 and c<H: c+=1
                else: p=q;c=0
            o[i]=p
    return o
net_=lambda X,w:(lambda z:(z[0]-z[1]))(run(X,w));OUT=[];rng=np.random.default_rng(156)
for rev,(tr,te,c1,c2) in enumerate(((A,B,cA,cB),(B,A,cB,cA))):
    print('== 後半→前半' if rev else '== 前半→後半');P=[te.wk&(te.db==i) for i in range(3)]+[te.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];print('検査 候補2',F(net_(te,c2)));bk=dict(きっかけ=trig(rev),時刻=clock(tr,te),市場=mkt(rev),つながり=link(tr,te));s1=s2=0;g2={}
    for n,(a,b) in bk.items():
        m=float((a*tr.N).mean()) if n!='きっかけ' else 0.;a,b=a-m*inv(tr),b-m*inv(te);v=run(tr,a)[0][tr.wk].std();s1=s1+a/v;s2=s2+b/v;g,k=run(te,b);g2[n]=g[te.wk];print(' ',n,'選ぶ側 費用前',round(float(sr(run(tr,a)[0][tr.wk])),2),'確かめる側 費用前',F(g),'費用後',F(g-k),'除いた買い',round(m,3))
    print('  互いの相関',np.corrcoef(list(g2.values())).round(2).tolist());c0=net_(te,c2)
    base=bd(te,c2,.25);a0=net_(te,base);chk=late(te,c2,s2,0);assert np.abs(chk-base).max()<1e-9*np.abs(base).max();R={}
    for n,sg in(('源の向き',s2),('逆の向き',-s2)):
        for H in(4,8,16,32):
            y=late(te,c2,sg,H);g,k=run(te,y);a1=g-k;X,Y=a0[te.wk],a1[te.wk];m=len(X)//5;u_,v_=X[:m*5].reshape(m,5),Y[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));f=lambda y:y.mean(1)/y.std(1)*252**.5;d=f(v_[i].reshape(2000,-1))-f(u_[i].reshape(2000,-1));R[n,H]=(float(sr(Y)-sr(X)),float(d.std()))
            print(' ',n,'上限',H/2,'時間 費用前',F(g),'費用後',F(a1),'差',[round(float(sr(a1[p])-sr(a0[p])),3) for p in P],'0以下%',round(float((d<=0).mean()*100),1),'誤差',round(R[n,H][1],3))
    OUT.append(R)
from math import erf
for n in('源の向き','逆の向き'):
    b=[max((4,8,16,32),key=lambda h:OUT[1-j][n,h][0]) for j in(0,1)];d,e=np.array([OUT[j][n,b[j]] for j in(0,1)]).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print(n,'選んだ上限(時間)',[x/2 for x in b],'差',d.round(3),'ならした差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1))

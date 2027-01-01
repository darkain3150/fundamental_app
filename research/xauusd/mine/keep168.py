"""168巡目: 4つの源のうち、縮まないものだけで組む時の天井。決めごとは TICK_RESULTS.md"""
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
    print('== 後半→前半' if rev else '== 前半→後半');P=[te.wk&(te.db==i) for i in range(3)]+[te.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];print('検査 候補2',F(net_(te,c2)));bk=dict(きっかけ=trig(rev),時刻=clock(tr,te),市場=mkt(rev),つながり=link(tr,te));s1=s2=0;g2={};U_={}
    for n,(a,b) in bk.items():
        m=float((a*tr.N).mean()) if n!='きっかけ' else 0.;a,b=a-m*inv(tr),b-m*inv(te);v=run(tr,a)[0][tr.wk].std();s1=s1+a/v;s2=s2+b/v;U_[n]=(a/v,b/v);g,k=run(te,b);g2[n]=g[te.wk];print(' ',n,'選ぶ側 費用前',round(float(sr(run(tr,a)[0][tr.wk])),2),'確かめる側 費用前',F(g),'費用後',F(g-k),'除いた買い',round(m,3))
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
    base=bd(te,c2,.25);a0=net_(te,base);yr=np.array([int(str(x)[:4]) for x in te.days]) if hasattr(te,'days') else None
    if yr is None: d_=np.zeros(te.nd,int);d_[te.di]=(te.ms.astype('datetime64[ms]').astype('datetime64[Y]').astype(int)+1970);yr=d_
    for n,(a,b) in U_.items():
        g=run(te,b)[0];Y=[y for y in np.unique(yr[te.wk]) if (te.wk&(yr==y)).sum()>100];v=np.array([sr(g[te.wk&(yr==y)]) for y in Y]);m=np.array([g[te.wk&(yr==y)].mean() for y in Y]);print('  年ごと',n,dict(zip([int(y) for y in Y],v.round(2).tolist())),'平均の傾き(年あたり、平均に対する%)',round(float(np.polyfit(Y,m,1)[0]/abs(m.mean())*100),1))
    from itertools import combinations
    O=[]
    for r in(1,2,3,4):
        for c in combinations(U_,r):
            p1=sum(U_[n][0] for n in c);p2=sum(U_[n][1] for n in c);U=float(np.percentile(np.abs(p1*tr.N)[tr.N>0],90));yt,y=gate(tr,p1,U),gate(te,p2,U);q=.5*run(tr,c1)[0][tr.wk].std()/run(tr,yt)[0][tr.wk].std();g,k=run(te,y);a1=net_(te,base+q*y);O.append((float(sr(a1[te.wk])-sr(a0[te.wk])),'+'.join(c),F(g),F(g-k),[round(float(sr(a1[p])-sr(a0[p])),3) for p in P]))
    for x in sorted(O,reverse=True): print('  組',x[1],'費用前',x[2],'費用後',x[3],'足した差',x[4])

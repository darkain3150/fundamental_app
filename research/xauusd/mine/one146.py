"""146巡目: 145巡目の上位を1つの持ち高にまとめる。決めごとは TICK_RESULTS.md。使い方: one146.py 60000 1"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'long144.py');s_=open(p_,encoding='utf-8').read();i_0=s_.index("if __name__=='__main__'");exec(compile(s_[:i_0].replace('def switch','def switch'),p_,'exec'))
import net
Z=np.load(M+'long144.npz');A2,GA,KA=[Z[k] for k in('A','GA','KA')];sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5;key,inv,cnt=np.unique(A2[:,0]*2+A2[:,1],return_inverse=True,return_counts=True);ok=np.flatnonzero(cnt>=5)
E=np.zeros((len(key),GA.shape[1]));np.add.at(E,inv,GA-KA);E=(E/cnt[:,None])[ok];sd_=key[ok]%2
for s in(0,1): E[sd_==s]-=E[sd_==s].mean(0)
top=ok[np.argsort(-sr(E))[:len(ok)//10]];CH=[(A2[i],1/cnt[inv[i]]/len(top)) for i in np.flatnonzero(np.isin(inv,top))];print('まとめる組',len(CH),'単位',len(top))
def wsum(a):
    """組ごとの持ち高を、場面と終わり方でならして足す"""
    o=np.zeros(len(B.x))
    for (t,s,f),c in CH[a::4]:
        sig=B.T[t] if f<0 else B.T[t]&B.F[f]
        for e in EL:
            if e<NQ: qt=B.Q[2*e+s];P=(230,0.,0.,0.,0.)
            else: x=PX[e-NQ];P=tuple(map(float,x[1:6]));qt=~B.F[f] if x[6] and f>=0 else NO
            walk2(sig,qt,1.-2*s,*P,B.x,B.N,B.st,B.b,W_);o+=W_*c/len(EL)
    return o
def total():
    with mp.get_context('fork').Pool(4) as P: return sum(P.map(wsum,range(4)))
def gk(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);return g,k
def bd(w,h=.25):
    o=np.zeros(len(w))
    for i in np.unique(B.b): m=B.b==i;o[m]=net.band(w[m],B.N[m],B.st[m],B.b[m],h*np.abs(w[m]*B.N[m]).mean())
    return o
if __name__=='__main__':
    wB=total();BB=B;cb=judge.cand2(B);switch();wA=total();P5=np.load(M+'past_05.npz');ca=np.zeros(len(B.x));i=np.searchsorted(P5['ms'],B.ms);assert (P5['ms'][i]==B.ms).all();ca=P5['W'][i];r=.5*gk(ca)[0][B.wk].std()/gk(wA)[0][B.wk].std();g,k=gk(wA);ya=(g[B.wk]).mean(0);print('前半 単独 費用前・後',sr(g[B.wk]).round(2),sr((g-k)[B.wk]).round(2),'重さ',round(float(r),2));B=cells.B=BB;np.savez(M+'one146.npz',wA=wA,wB=wB,r=r);D_=[B.wk&(B.db==i) for i in range(3)]+[B.wk]
    for n,w in(('幅なし',wB),('幅0.25',bd(wB))): g,k=gk(w);print('ⓐ',n,'費用前',[sr(g[p]).round(2) for p in D_],'費用後',[sr((g-k)[p]).round(2) for p in D_],'買いの割合',(w>0).mean().round(2))
    f=lambda w:(lambda z:z[0]-z[1])(gk(w));a0,a1,c0=f(bd(cb)),f(bd(cb+r*wB)),f(cb);rng=np.random.default_rng(146);print('候補2',[sr(c0[p]).round(2) for p in D_],'相関',np.corrcoef(c0[B.wk],f(wB)[B.wk])[0,1].round(2))
    for n,p in zip(('s1','s2','s3','全部'),D_): X_,Y_=a0[p],a1[p];m=len(X_)//5;u,v=X_[:m*5].reshape(m,5),Y_[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));d=sr(v[i].reshape(2000,-1))-sr(u[i].reshape(2000,-1));print('ⓑ',n,sr(X_).round(3),'→',sr(Y_).round(3),'差',(sr(Y_)-sr(X_)).round(3),'0以下%',round((d<=0).mean()*100,1),'誤差',d.std().round(3))

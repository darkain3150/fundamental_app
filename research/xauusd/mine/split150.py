"""150巡目: 一致を、きっかけと終わり方に分けて測る。決めごとは TICK_RESULTS.md。使い方: split150.py 200 1"""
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
    for t,s,e in CH[a::4]: pos(t,s,e);o+=W_/len(CH)
    return o
def total():
    with mp.get_context('fork').Pool(4) as P: return sum(P.map(wsum,range(4)))
def bd(w,h=.25):
    o=np.zeros(len(w))
    for i in np.unique(B.b): m=B.b==i;o[m]=net.band(w[m],B.N[m],B.st[m],B.b[m],h*np.abs(w[m]*B.N[m]).mean())
    return o
def dm(Y,gr): Y=Y.copy();[Y.__setitem__(gr==q,Y[gr==q]-Y[gr==q].mean(0)) for q in np.unique(gr)];return Y
if __name__=='__main__':
    L_=np.array([(t,s,e) for t in KT for s in(0,1) for e in EL]);BB=B;GB,KB,okB=run7();dbB=BB.db[BB.wk];cb=judge.cand2(BB);switch();GA,KA,okA=run7();BA=B;k=np.flatnonzero(okA&okB);L2=L_[k];GA,KA,GB,KB=[np.array(v[k],'f4') for v in(GA,KA,GB,KB)];gr=L2[:,1]*100+L2[:,2];print('形',len(L_),'両方で回数が足りる',len(k),'有限',all(np.isfinite(v).all() for v in(GA,KA,GB,KB)),flush=True)
    sd=L2[:,1];nm=J_['Q']+[x[0] for x in PX]
    def parts_(Y):
        """向きの平均を引き、終わり方の平均・きっかけの平均・残りに分ける(日ごと)"""
        Y=dm(Y,sd);o={}
        for t,g_ in (('終わり方',L2[:,1]*100+L2[:,2]),('きっかけ',L2[:,0]*2+L2[:,1])):
            u,iv,c=np.unique(g_,return_inverse=True,return_counts=True);S=np.zeros((len(u),Y.shape[1]),'f4');np.add.at(S,iv,Y);o[t]=(u,S/c[:,None],c)
        return o
    rng=np.random.default_rng(150);n=1000;cc=lambda x,y:np.corrcoef(x,y)[0,1];fa,fb=[rng.choice(np.array([-1,1],'f4'),(v.shape[1],n)) for v in(GA,GB)]
    for lab,A_,B_ in(('費用前',GA,GB),('費用後',GA-KA,GB-KB)):
        pa,pb=parts_(A_),parts_(B_)
        for t in pa:
            u,a,c=pa[t];b=pb[t][1];q=c>=5;a=a[q]/a[q].std(1,keepdims=True);b=b[q]/b[q].std(1,keepdims=True);za,zb=a.mean(1)*252**.5,b.mean(1)*252**.5;U=np.array([cc(x,y) for x,y in zip((a@fa).T,(b@fb).T)]);v=cc(za,zb);print(lab,t,'数',int(q.sum()),'残り方',round(v,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'大きさの比',round(float(np.polyfit(za,zb,1)[0]),3),flush=True)
            if t=='終わり方':
                for s_ in(0,1):
                    w=[(round(float(za[i]),2),round(float(zb[i]),2),nm[u[q][i]%100]) for i in np.argsort(-za) if u[q][i]//100==s_];print('  ','売' if s_ else '買','前半の上位',w[:6],'下位',w[-4:])

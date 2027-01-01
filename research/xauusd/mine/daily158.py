"""158巡目: 外部の日次の材料を、20年に延ばして測り直す。決めごとは TICK_RESULTS.md"""
import os,numpy as np,pandas as pd
from math import erf
H_=os.path.dirname(os.path.abspath(__file__));G={'__file__':os.path.join(H_,'late148.py')};s_=open(G['__file__'],encoding='utf-8').read();exec(compile(s_[:s_.index("B=open_(")],G['__file__'],'exec'),G);globals().update({k:G[k] for k in('open_','run','bd','sr','cc','M','judge','cells')})
p=os.path.join(H_,'ext124.py');s_=open(p,encoding='utf-8').read();E={'__name__':'x','__file__':p};exec(compile(s_.replace("'2011-01-03','2027-01-01'","'2002-01-02','2027-01-01'"),p,'exec'),E)
R=os.environ['XAU_WORK']+'/ext158/';E['LAG'].update(DFII10=3,DGS2=3,T10YIE=3,DCOILWTICO=5,VIXCLS=3,GVZCLS=3,DTWEXBGS=7);E['LOG'].update({'DCOILWTICO','DTWEXBGS'})
import shutil
for f in('jgb_all.csv','gpr.xls'):
    if not os.path.exists(R+f): shutil.copy(E['R']+f,R+f)
E['R']=R;S=E['sig'](E['raw']());NM=list(S);A,B=open_('lex_past.npz'),open_('lex_select.npz');P5=np.load(M+'past_05.npz');cA=P5['W'][np.searchsorted(P5['ms'],A.ms)];cB=judge.cand2(B);inv=lambda X:np.where(X.N>0,1/np.where(X.N>0,X.N,1),0.)
def dem(X,G_,W):
    l=run(X,inv(X))[0];cnt=np.bincount(X.di,minlength=X.nd);Y=G_.copy()
    for j in range(len(W)):
        e=np.bincount(X.di,W[j]*X.N,minlength=X.nd)/cnt
        for i in np.unique(X.db[X.wk]): d=X.wk&(X.db==i);Y[j,d]-=e[d]*l[d].mean()
    return Y[:,X.wk]
GA,KA,WA=E['rows'](A,S);GB,KB,WB=E['rows'](B,S);ca,cb=(WA!=0).mean(1),(WB!=0).mean(1);q=(ca>=.5)&(cb>=.5);print('形',len(NM),'残した',int(q.sum()),'外した',[(NM[i],round(ca[i],2),round(cb[i],2)) for i in np.flatnonzero(~q)]);YA,YB=dem(A,GA[q],WA[q]),dem(B,GB[q],WB[q]);NM=[n for n,k in zip(NM,q) if k];WA,WB=WA[q],WB[q];Z=lambda Y:Y.mean(1)/Y.std(1)*252**.5;za,zb=Z(YA),Z(YB);rng=np.random.default_rng(158);n=1000
ua,ub=[((Y/Y.std(1,keepdims=True))@rng.choice([-1.,1.],(Y.shape[1],n))) for Y in(YA,YB)]
def rep(t,i): v=cc(za[i],zb[i]);U=np.array([cc(ua[i,j],ub[i,j]) for j in range(n)]);print(t,'形',len(i),'残り方',round(float(v),3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'大きさの比',round(float(np.polyfit(za[i],zb[i],1)[0]),3))
I=np.arange(len(NM));rep('全部',I);[rep(k,np.array([i for i in I if NM[i][1]==k])) for k in('変化','高さ')]
for i in np.argsort(-np.abs(za)): print(' ',*NM[i],za[i].round(2),zb[i].round(2),end=';')
print();net_=lambda X,w:(lambda z:z[0]-z[1])(run(X,w));OUT=[]
for t,tr,te,z,Wt,We,c1,c2 in(('前半→後半',A,B,za,WA,WB,cA,cB),('後半→前半',B,A,zb,WB,WA,cB,cA)):
    P=[te.wk&(te.db==i) for i in range(3)]+[te.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];s=np.sign(z);a,b=s@Wt/len(s),s@We/len(s);m=float((a*tr.N).mean());a,b=a-m*inv(tr),b-m*inv(te);g,k=run(te,b);ga=run(tr,a)[0];c0=net_(te,bd(te,c2));print('==',t,'候補2(幅0.25)',F(c0),'選ぶ側 費用前',round(float(sr(ga[tr.wk])),2),'除いた買い',round(m,3),'確かめる側 費用前',F(g),'費用後',F(g-k),'候補2との相関',round(float(cc((g-k)[te.wk],c0[te.wk])),2),'買いの時間',round(float((b>0).mean()),2),'ずっと買いとの相関',round(float(cc(net_(te,inv(te))[te.wk],(g-k)[te.wk])),2))
    w=.5*run(tr,c1)[0][tr.wk].std()/ga[tr.wk].std();a1=net_(te,bd(te,c2+w*b));L=[]
    for p_ in P: X,Y=c0[p_],a1[p_];m_=len(X)//5;u_,v_=X[:m_*5].reshape(m_,5),Y[:m_*5].reshape(m_,5);i=rng.integers(m_,size=(2000,m_));f=lambda y:y.mean(1)/y.std(1)*252**.5;d=f(v_[i].reshape(2000,-1))-f(u_[i].reshape(2000,-1));L.append([round(float(x),3) for x in(sr(Y)-sr(X),(d<=0).mean()*100,d.std())])
    print('  足した差・0以下%・誤差',L);OUT.append((L[3][0],L[3][2]))
d,e=np.array(OUT).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print('2方向 差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1));os.remove(M+'late148_tmp.npz')

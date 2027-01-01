"""161巡目: 持ち替えの少ない組だけで、選ぶ力と大きさを測る。決めごとは TICK_RESULTS.md"""
import os,numpy as np
H_=os.path.dirname(os.path.abspath(__file__));p=os.path.join(H_,'late148.py');s_=open(p,encoding='utf-8').read();G={'__file__':p};exec(compile(s_[:s_.index("B=open_(")],p,'exec'),G);open_,run,M,judge=[G[k] for k in('open_','run','M','judge')]
Z=np.load(M+'long144.npz');A,GA,KA,GB,KB,db=[Z[k] for k in('A','GA','KA','GB','KB','dbB')];sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5;cc=lambda a,b:np.corrcoef(a,b)[0,1]
B=open_('lex_select.npz');wk=B.wk;assert (B.db[wk]==db).all();net_=lambda w:(lambda z:(z[0]-z[1])[wk])(run(B,w));c0=net_(judge.cand2(B));ho=net_(np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.));F=lambda v:[round(float(sr(v[db==i])),2) for i in range(3)]+[round(float(sr(v)),2)];print('検査 候補2',F(c0),'ずっと買い',F(ho));os.remove(M+'late148_tmp.npz')
load=KA.mean(1)/GA.std(1)*252**.5;lb=KB.mean(1)/GB.std(1)*252**.5;q=np.zeros(len(A),int)
for s in(0,1): j=A[:,1]==s;q[j]=np.searchsorted(np.quantile(load[j],[.25,.5,.75]),load[j])   # 買いだけが払う金利を混ぜない
rng=np.random.default_rng(161);n=1000;f1,f2=[rng.choice(np.array([-1,1],'f4'),(v.shape[1],n)) for v in(GA,GB)];X=np.c_[np.ones(len(c0)),c0,ho]
for k in range(4):
    i=np.flatnonzero(q==k);a,b=GA[i].copy(),GB[i].copy();sd=A[i,1]
    for s in(0,1): a[sd==s]-=a[sd==s].mean(0);b[sd==s]-=b[sd==s].mean(0)
    z_=(a.std(1)>1e-9)&(b.std(1)>1e-9);print('群',k+1,'売り',int((sd==1).sum()),'動きのない組',int((~z_).sum()),'1組の最小',round(float(np.sort(a.std(1))[0]),6));a,b=a[z_],b[z_]
    a/=a.std(1,keepdims=True);b/=b.std(1,keepdims=True);za,zb=sr(a),sr(b);u,v=a@f1,b@f2;U=np.array([cc(u[:,j],v[:,j]) for j in range(n)]);r=cc(za,zb)
    ga=sr(GA[i]-KA[i]);t=i[np.argsort(-ga)[:len(i)//10]];g,kk=GB[t].mean(0),KB[t].mean(0);y=g-kk;bt=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X[:,1:]@bt[1:]
    print('群',k+1,'組',len(i),'きっかけ',len(np.unique(A[i,0])),'費用 前半',round(float(np.median(load[i])),2),'後半',round(float(np.median(lb[i])),2),'残り方',round(float(r),3),'95%点',np.percentile(U,95).round(3),'位置%',round(float((U<r).mean()*100),1),'比',round(float(np.polyfit(za,zb,1)[0]),3),'| 上位',len(t),'買い%',round(float((A[t,1]==0).mean()*100)),'前半の費用後',round(float(sr((GA[t]-KA[t]).mean(0))),2),'後半 費用前',F(g),'費用後',F(y),'候補2との相関',round(float(cc(y,c0)),2),'ずっと買いと',round(float(cc(y,ho)),2),'除いた力',F(res))

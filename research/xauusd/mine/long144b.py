"""144巡目の集計。決めごとは TICK_RESULTS.md"""
import json,numpy as np,rb_path
Z=np.load(rb_path.M+'long144.npz');A,GA,KA,GB,KB,dbA,dbB,bA,bB=[Z[k] for k in('A','GA','KA','GB','KB','dbA','dbB','bA','bB')];J=json.load(open(rb_path.HERE+'/lex_parts.json'));sd=A[:,1];sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5;c=lambda a,b:float(np.corrcoef(a,b)[0,1])
def dm(Y): Y=Y.copy();[Y.__setitem__(sd==s,Y[sd==s]-Y[sd==s].mean(0)) for s in(0,1)];return Y
a,b=dm(GA),dm(GB);a/=a.std(1,keepdims=True);b/=b.std(1,keepdims=True);za,zb=a.mean(1)*252**.5,b.mean(1)*252**.5;v=c(za,zb);rng=np.random.default_rng(144);n=1000
fa=rng.choice(np.array([-1,1],'f4'),(a.shape[1],n));fb=rng.choice(np.array([-1,1],'f4'),(b.shape[1],n));ua,ub=a@fa/a.shape[1],b@fb/b.shape[1];U=np.array([c(ua[:,i],ub[:,i]) for i in range(n)])
print('組',len(A),'①残り方',round(v,4),'95%点',np.percentile(U,95).round(4),'位置%',round((U<v).mean()*100,1),'大きさの比(後半/前半)',round(float(np.polyfit(za,zb,1)[0]),3),'値の範囲',za.min().round(2),za.max().round(2),zb.min().round(2),zb.max().round(2))
S=[('全',np.arange(len(dbB)))]+[(f's{i+1}',np.flatnonzero(dbB==i)) for i in range(3)];T=[('全',np.arange(len(dbA)))]+[(f'p{i+1}',np.flatnonzero(dbA==i)) for i in range(3)]
def show(t,G1,K1,G2,K2,seg,b2,z2,f2):
    k=np.argsort(-sr(dm(G1-K1)))[:100];y=lambda X:X[k].mean(0);print(t,'選んだ側の費用後',round(float(sr(y(G1-K1))),2),'売りの割合',sd[k].mean().round(2));g,q,d=y(G2),y(G2-K2),y(dm(G2));r=(d[:,None]*f2).mean(0)/d.std()*252**.5;[print('  ',m,'費用前',round(float(sr(g[p])),2),'費用後',round(float(sr(q[p])),2),'向きの平均を引いた費用前',round(float(sr(d[p])),2),'| ずっと買い',round(float(sr(b2[0][p])),2),'ずっと売り',round(float(sr(b2[1][p])),2)) for m,p in seg];print('   引いた値の位置%',round(float((r<sr(d)).mean()*100),1));return k
k=show('②前半で選ぶ',GA,KA,GB,KB,S,bB,zb,fb);show('③後半で選ぶ',GB,KB,GA,KA,T,bA,za,fa)
print('②の上位12',[(J['T'][A[i,0]//2][0]+('↑' if A[i,0]%2==0 else '↓'),'売' if sd[i] else '買',J['F'][A[i,2]][0] if A[i,2]>=0 else '-',round(float(za[i]),2),round(float(zb[i]),2)) for i in k[:12]])
m=np.minimum(sr(dm(GA-KA)),sr(dm(GB-KB)));print('両方の期間の費用後(引いた値)の低い方: 最大',m.max().round(2),'0.5以上',int((m>.5).sum()),'組');m=np.minimum(ua*252**.5,ub*252**.5).max(0);print('無作為の世界(費用前)の低い方の最大 95%点',np.percentile(m,95).round(2),'本物',np.minimum(za,zb).max().round(2),'位置%',round(float((m<np.minimum(za,zb).max()).mean()*100),1))

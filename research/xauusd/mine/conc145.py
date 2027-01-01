"""145巡目: きっかけ×向きの単位で、前半に選び後半で確かめる。決めごとは TICK_RESULTS.md"""
import json,numpy as np,rb_path
Z=np.load(rb_path.M+'long144.npz');A,GA,KA,GB,KB,dbB,bB=[Z[k] for k in('A','GA','KA','GB','KB','dbB','bB')];J=json.load(open(rb_path.HERE+'/lex_parts.json'));sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5;key,inv,cnt=np.unique(A[:,0]*2+A[:,1],return_inverse=True,return_counts=True);ok=np.flatnonzero(cnt>=5)
def av(X): o=np.zeros((len(key),X.shape[1]));np.add.at(o,inv,X);return (o/cnt[:,None])[ok]
GA,KA,GB,KB=map(av,(GA,KA,GB,KB));key=key[ok];sd=key%2;t=key//2
def dm(Y): Y=Y.copy();[Y.__setitem__(sd==s,Y[sd==s]-Y[sd==s].mean(0)) for s in(0,1)];return Y
a,b=dm(GA),dm(GB);za,zb=sr(a),sr(b);a/=a.std(1,keepdims=True);b/=b.std(1,keepdims=True);rng=np.random.default_rng(145);n=2000;c=lambda x,y:np.corrcoef(x,y)[0,1];fa,fb=rng.choice([-1.,1.],(a.shape[1],n)),rng.choice([-1.,1.],(b.shape[1],n));ua,ub=a@fa/a.shape[1],b@fb/b.shape[1];U=np.array([c(ua[:,i],ub[:,i]) for i in range(n)]);v=c(za,zb)
print('きっかけ×向き',len(key),'①残り方',round(v,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'大きさの比',np.polyfit(za,zb,1)[0].round(3))
k=np.argsort(-sr(dm(GA-KA)))[:len(key)//10];S=[('全',np.arange(len(dbB)))]+[(f's{i+1}',np.flatnonzero(dbB==i)) for i in range(3)];g,q,d=GB[k].mean(0),(GB-KB)[k].mean(0),dm(GB)[k].mean(0);r=(d[:,None]*fb).mean(0)/d.std()*252**.5
print('②上位',len(k),'売りの割合',sd[k].mean().round(2),'選んだ側の費用後',sr((GA-KA)[k].mean(0)).round(2));[print('  ',m,'費用前',sr(g[p]).round(2),'費用後',sr(q[p]).round(2),'引いた費用前',sr(d[p]).round(2),'ずっと買い',sr(bB[0][p]).round(2)) for m,p in S];print('   位置%',round((r<sr(d)).mean()*100,1))
fam=np.array([J['T'][i//2][1] for i in t]);print('分類ごと(数, 前半, 後半, 分類の中の残り方)');[print('  ',f,int((fam==f).sum()),za[fam==f].mean().round(2),zb[fam==f].mean().round(2),round(float(c(za[fam==f],zb[fam==f])),2)) for f in np.unique(fam) if (fam==f).sum()>=8]
print('上位',[(J['T'][t[i]//2][0]+('↑' if t[i]%2==0 else '↓'),'売' if sd[i] else '買',za[i].round(2),zb[i].round(2)) for i in k[:20]])

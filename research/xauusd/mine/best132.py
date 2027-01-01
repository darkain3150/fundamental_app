"""132巡目の続き: 160形の本物の残り方(5分遅れ)と、1つだけ強い形があるか(3期間の低い方の最大)を、力0の世界と、1形だけに力を仕込んだ世界で読む"""
import numpy as np,power132 as P
X,D=P.X,P.D;h=252**.5;m=lambda f:np.array([(X[:,d]*f[d]).mean(1) for d in D])*h;best=lambda q:np.max(np.minimum(q.min(0),9)*1.) if 0 else max(q.min(0).max(),(-q).min(0).max())
q=m(np.ones(X.shape[1],'f4'));st=lambda q:((q[0]*q[1]).mean()+(q[0]*q[2]).mean()+(q[1]*q[2]).mean())/3;r=np.random.default_rng(1);U=[m(r.choice(np.array([-1,1],'f4'),X.shape[1])) for _ in range(2000)];a=np.array([st(u) for u in U]);b=np.array([best(u) for u in U]);j=np.minimum(q.min(0),9).argmax(),(-q).min(0).argmax()
print('本物の残り方',st(q).round(3),'位置%',(a<st(q)).mean()*100,'| 低い方の最大',best(q).round(2),'95%点',np.percentile(b,95).round(2),'位置%',(b<best(q)).mean()*100,'形',[(int(i),P.NM[P.fam[i]],q[:,i].round(2)) for i in j])
L=np.percentile(b,95)
for v in(.5,.8,1.2,1.6,2.): print('1形だけに',v,'見つける割合%',round(np.mean([best(u+v*(np.arange(len(X))==r.integers(len(X))))>L for u in U])*100,1))

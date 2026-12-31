"""登録外の追加: C4で決済学習が悪化した原因。ポジションごとの正規化をやめ、R単位(±3Rで頭打ち)で学習した場合と、固定時刻で切った場合。"""
from exitlearn import *
A,e=load()
for s in('C1','C3','C4','C2L'):
    z=e[e.s==s];q=A.bt(z.ei,z.d,z.sl,tr=z.tr,xi=z.xi);dl=240 if s=='C2L' else 30;K=int(((q.x-q.ei).values-1).max()//dl);n=len(q);G=np.zeros((n,K+1));V=np.zeros((n,K+1))
    for i,(ei,x,d,sl,R) in enumerate(zip(q.ei,q.x,q.d,q.sl,q.R)):
        en=A.o[ei]+(.35 if d>0 else -.05);j=ei+np.arange(1,K+1)*dl;live=j<x;v=d*(A.o[np.minimum(j,len(A.o)-1)]+(-.05 if d>0 else .35)-en)/sl;V[i,1:]=np.where(live,v,R);G[i,1:]=np.where(live,v-R,0)
    b=np.abs(G).max(1,keepdims=True);X=np.divide(G,b,out=np.zeros_like(G),where=b>0);o,pb,l=learn(np.clip(G,-3,3)/3,V,q.R.values.astype(float),K)
    print(f"{s} 元{q.R.mean():+.3f} R単位の学習{o.mean():+.3f} 任せる{l[0]*100:.0f}% | 1回目({dl}分)で切る: 正規化した価値の平均{X[:,1].mean():+.3f} 実際のRの差{G[:,1].mean():+.3f} 元より良かった割合{(G[:,1]>0).mean()*100:.0f}%")

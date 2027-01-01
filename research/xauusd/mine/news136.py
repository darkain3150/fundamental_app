"""136巡目: 指標の前後は持ち高を0にする。決めごとは TICK_RESULTS.md"""
import numpy as np,rb_path,cells,judge
from score import Box
B=Box(rb_path.M+'lex3_tmp.npz');ST=B.st&(B.ms%86400000!=0);   # 毎日の停止(UTC 00:00)は除き、指標の時間だけ
w=judge.cand2(B);sr=lambda y:y.mean(-1)/y.std(-1)*252**.5
def pnl(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g-k,k
(a,ka),(b,kb)=pnl(w),pnl(np.where(ST,0.,w));st=ST&np.r_[True,~ST[:-1]];print('停止の始まり',[int((st&(B.b==i)).sum()) for i in range(3)],'その時に持っていた割合',(w[st]!=0).mean().round(2));yr=[B.wk[(B.db==i)].sum()/252 for i in range(3)];print('年あたり',[round((st&(B.b==i)).sum()/y,1) for i,y in enumerate(yr)]);rng=np.random.default_rng(136)
for n,p in zip(('s1','s2','s3','全部'),[B.wk&(B.db==i) for i in range(3)]+[B.wk]):
    A,C=a[p],b[p];k=len(A)//5;X,Y=A[:k*5].reshape(k,5),C[:k*5].reshape(k,5);I=rng.integers(k,size=(2000,k));d=sr(Y[I].reshape(2000,-1))-sr(X[I].reshape(2000,-1));print(n,'元',sr(A).round(3),'閉じる形',sr(C).round(3),'差',(sr(C)-sr(A)).round(3),'0以下の割合%',round((d<=0).mean()*100,1),'揺れの比',(C.std()/A.std()).round(3),'費用の増え方(年率シャープ)',((kb-ka)[p].mean()/A.std()*252**.5).round(3),'最悪日',(A.min()/A.std()).round(1),(C.min()/C.std()).round(1))

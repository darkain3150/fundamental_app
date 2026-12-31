"""T060 続き: 1分足のスキャルピング40本(T058・T059、元の決済)、4時間足24本(T053、元の決済)、対照としてユーザー指定のH4の抜け(T046)の、合図を40通りずらした中での順位。引数 s1/s2/h4/user。"""
import sys
import numpy as np
K=[k for k in range(-20,21) if k];pr=lambda v,o:((o<v).sum()+.5*(o==v).sum())/len(o);m=sys.argv[1]
mr=lambda T:float((T.損益/T.R).mean()) if len(T) else np.nan
if m in('s1','s2'):
    import scalp1 as Z
    if m=='s2': import scalp2 as Z
    X,one,sh=(Z.X,Z.one,Z.shf) if m=='s1' else (Z.Y,Z.oneL,Z.shl);f=lambda j,k:mr(one(j,w=sh(j,7*k))[0]) if k else mr(one(j)[0]);sd=[x[0] for x in X]
elif m=='h4':
    import box18 as Z;X=Z.L18;f=lambda j,k:mr(Z.one(X[j],sh=30*k)[0]);sd=[x[0] for x in X]
else:
    from user_h4 import *
    def u(off,k,rr=2.):
        H,L,C,A,E,en=HB[off];b=(C>H.shift().rolling(20).max().values)&(C>E)&np.isfinite(A);b=np.roll(b,30*k)&np.isfinite(A)&(en<n);x=np.minimum(en,n-1);b=b&~(left[x]<=60)&~(.3>.2*A)
        T,_,_=play(o,h,l,c,en.astype(np.int64),b.astype(int),A,2.,2.*rr,dm,ND,no,0,.3,.05);T=np.array(T,float);T=T[dm[T[:,1].astype(int)]>=0];return float((T[:,0]*(T[:,4]-T[:,3])/T[:,5]).mean())
    f=lambda j,k:u(j,k);X=[0,1,2,3];sd=['B']*4;assert abs(u(0,0)-mr(run()[0]))<1e-9
A=np.array([f(j,0) for j in range(len(X))]);B=np.array([[f(j,k) for k in K] for j in range(len(X))]);sd=np.array(sd);ok=np.isfinite(A)&np.isfinite(B).all(1)
for s in('BS','B','S'):
    q=ok&np.isin(sd,list(s))
    if not q.any(): continue
    a,b=A[q],B[q];p=np.array([pr(x,y) for x,y in zip(a,b)]);nul=[np.mean([pr(y[k],np.delete(y,k)) for y in b]) for k in range(len(K))]
    print(m,s,q.sum(),'本 1回平均R 実際',round(a.mean(),3),'ずらし',round(b.mean(),3),f'順位の平均 {p.mean()*100:.1f}% (力がない時の幅 {np.percentile(nul,2.5)*100:.1f}〜{np.percentile(nul,97.5)*100:.1f}%) 上位1割 {(p>=.9).sum()}本','' if m!='user' else ('区切り別',(p*100).round(0).tolist(),a.round(2).tolist()))

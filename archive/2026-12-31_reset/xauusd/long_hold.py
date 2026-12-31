"""T054: 水準を固定した決済で30日(取引分)を超えて持った取引が、保存済みの合計をどれだけ変えていたか。"""
from life import *
import why
M,H=load();L=Life(M);nz=lambda D:why.norm_(pd.Series(D,M.ds)).loc['2023-07-01':];R={}
for i,x in H:
    T,D=L.one(x,'B');h=(T[:,2]-T[:,1])/1440 if len(T) else np.zeros(1);R[i,x[0],x[2]]=(D,h.max(),L.one(x,'A')[1])
for sd in 'BS':
    k=[q for q in R if q[1]==sd];lg=[q for q in k if R[q][1]>30];f=lambda g:sum(g(q) for q in k);a=f(lambda q:R[q][0]);b=f(lambda q:R[q][2] if q in lg else R[q][0]);d=f(lambda q:0*R[q][0] if q in lg else R[q][0])
    for n,z in(('保存済みの形',a),('30日超の仮説だけ元の決済(形A)に戻す',b),('30日超の仮説を除く',d)): s=nz(z);print(TF,sd,n,f'{z.sum():+.0f}R シャープ{why.sh(s):.2f}',why.brief(s)['マイナス月'],why.brief(s)['隣り合う'])
    for q in lg: print('  ',q[2][:36],round(R[q][1]),'日',round(R[q][0].sum(),1),'→形A',round(R[q][2].sum(),1),'シャープ',round(float(why.sh(pd.Series(R[q][0],M.ds))),2))

"""wide.py の先読み検査: 2024-06-30で切ったデータと、全データで、同じ種から作った同じ束の損益が、切った日より前で一致するか。"""
import io,contextlib,hunt
from wide import *
import box
A0=Parts();La,Sa=bases(A0)
_i=box.Box.__init__
def cut(s,end=None): _i(s,'2024-06-28 23:59')
box.Box.__init__=cut;A1=Parts();Lb,Sb=bases(A1);L_=sorted(set(La)&set(Lb));S_=sorted(set(Sa)&set(Sb));f=lambda d,k:{x:d[x] for x in k}
_,a=batch(A0,f(La,L_),f(Sa,S_),np.random.default_rng(7),25);_,b=batch(A1,f(Lb,L_),f(Sb,S_),np.random.default_rng(7),25)
print('水準',len(L_),'量',len(S_),'日',len(A0.ds),len(A1.ds))
m=len(A1.ds)-1
for s,x,y in zip('買売',a,b): print(s,'条件',len(x),len(y),'取引のある日',int((x[:,:,:m]!=0).sum()),'不一致',int((~np.isclose(x[:,:,:m],y[:,:,:m],atol=1e-4)).sum()) if x.shape[0]==y.shape[0] else '形が違う')

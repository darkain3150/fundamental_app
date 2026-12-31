"""free.py の点検: ①日ごとの損益の合計=取引の損益の合計 ②データを途中で切っても、それより前に終わった取引が全部一致(先読みなし) ③指標前後に建てた取引が0、UTC0:00〜0:03に建てた取引が0 ④UTC22時以降など以前は止めていた時間にも建つ"""
from free import *
import box
from events import blocked
M=Free();H=[x for _,x in pool()][::4];R=[M.one(x) for x in H];ds0=pd.Timestamp(M.ds[0])
e1=0
for r,d,_ in R: e1=max(e1,abs(d.sum()-(r[:,3]/r[:,4]).sum()))
print('仮説',len(H),'取引',sum(len(r) for r,_,_ in R),'①差の最大',round(e1,6))
A=M.b.A;al=np.concatenate([r[r[:,0]>=0] for r,_,_ in R]);mk=np.array([1 if x[5] else 0 for x,(r,_,_) in zip(H,R) for _ in r]);t=A.d.srv.values[al[:,1].astype(int)];u=A.d.utc.dt.hour.values[al[:,1].astype(int)]*60+A.d.utc.dt.minute.values[al[:,1].astype(int)]
print('③成行で指標前後に建てた',int(blocked(t[mk==0]).sum()),'待ち注文で',int(blocked(t[mk==1]).sum()),'UTC0:00-0:03 成行',int((u[mk==0]<4).sum()),'待ち注文',int((u[mk==1]<4).sum()));print('④以前は止めていた時間(UTC22:00-0:15)の取引',int(((u>=1320)|(u<15)).sum()))
i_=box.Box.__init__
def cut(s,end=None): i_(s,'2024-06-28 23:59')
box.Box.__init__=cut;Box.__init__=cut;N=Free();T_=len(N.b.A.o);bad=n=0
for x,(r,_,_) in zip(H,R):
    q=N.one(x)[0];a=r[r[:,2]<T_-2000];b=q[q[:,2]<T_-2000];n+=len(a);bad+=(len(a)!=len(b)) or not np.allclose(a,b,atol=1e-6)
print('②比べた取引',n,'食い違う仮説',bad)

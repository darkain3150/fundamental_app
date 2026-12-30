"""20-day unwind + interest gap as real orders in the real account (M5 path, all lines). Known the day before; entry 02:05 server. Settings fixed beforehand: 3 ways out x 3 risks x with/without lock at 2.2%."""
from port7 import *;import lf27
def sc(s):s=lf27.z0(s.where(lf27.L.notna()));s=s.fillna(0);k=np.searchsorted(s.index,pd.DatetimeIndex(lv.ud),side='left')-1;return s.to_numpy()[k]
m20=-lf27.m(20);SG={'20d + carry':lf27.z(m20)+lf27.z(lf27.R3),'20d alone':m20,'carry alone':lf27.z(lf27.R3),'20d + carry + yield gap':lf27.z(m20)+lf27.z(lf27.R3)+lf27.z(-lf27.resid(20)).fillna(0)}
g=np.arange(8,ND-1);q=np.array([D0[i]+np.searchsorted(SM[D0[i]:D1[i]],125) for i in g])
S0={}
for n,s in SG.items():
    S_=sc(s)[g]
    for ex,kw in dict(wide=dict(stop=1.5,mx=1360),trail=dict(stop=.75,trail=1.5,mx=1360),slow=dict(stop=2.5,mx=2720)).items():
        b=Book(n,*pick(S_,q),**kw)
        for rk in(.0025,.005,.007):
            r=[abc([b],[rk],[.021],target=t,show_=False) for t in(0.,.022)];k=r[1][8];k=k[(r[1][7]>0)&~np.isnan(k)];a=[x[0][:,-1]*100 for x in r]
            if S0 is not None:S0[n,ex,rk]=(a[0],a[1],k,r[1][1],r[1][2])
            print(f"{YEAR} {n:24s} {ex:5s} r{rk*100:.2f} no lock {a[0].mean():+.2f}% | lock {a[1].mean():+.2f}% {np.round(a[1],1)} >=2: {(a[1]>=1.99).sum()} pips {k[k>0].mean():+.0f}/{k[k<=0].mean():+.0f} n {len(k)/NMO:.0f} win {(k>0).mean()*100:.0f} day {r[1][1]*100:.1f} low {r[1][2]*100:.1f} float {r[1][3]*100:.2f}",flush=True)
pd.to_pickle(S0,S+'/ac27.pkl')

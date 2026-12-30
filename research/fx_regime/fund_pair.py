"""FUNDAMENTAL layer per pair: does a view rank the next 10 days of THIS pair better than of the others, and does that last? 158 views, 27 years."""
from walk2 import *
from base import PAIRS,B1,B2
Lp=L.to_numpy()[:,B1]-L.to_numpy()[:,B2];s_=pd.DataFrame(np.diff(Lp,axis=0,prepend=Lp[:1])).rolling(60).std().to_numpy();T=len(ix);y=np.full_like(Lp,np.nan);y[1:T-10]=(Lp[11:]-Lp[1:T-10]);y=np.clip(y/s_/10**.5,-4,4);yr=np.asarray(ix.year);PR=[(2002,2012),(2013,2023),(2024,2026),(2002,2023)];IC=np.zeros((4,len(nm),28));IS=IC.copy()
for k,n in enumerate(nm):
    s=AL[n].replace([np.inf,-np.inf],nan).to_numpy(float);x=s[:,B1]-s[:,B2];x=x/(pd.DataFrame(np.abs(x)).rolling(500,min_periods=100).median().to_numpy()+1e-12);x=np.tanh(x)
    for h,I in((0,IC),(777,IS)):
        z_=np.roll(x,h,0)
        for c,(a,e) in enumerate(PR):
            g=np.flatnonzero((yr>=a)&(yr<=e))[::5];u,v=z_[g],y[g];m=np.isfinite(u)&np.isfinite(v);u=np.where(m,u,0);v=np.where(m,v,0);I[c,k]=(u*v).sum(0)/np.sqrt((u*u).sum(0)*(v*v).sum(0)+1e-9)
for nm_,I in(('real',IC),('shifted',IS)):
    q=I-I.mean(2,keepdims=True)-I.mean(1,keepdims=True)+I.mean((1,2),keepdims=True);c=lambda a,b_:np.corrcoef(a.ravel(),b_.ravel())[0,1];bp=I[3].argmax(0);bc=I[3].mean(1).argmax()
    print(f"{nm_:8s} pair quirk 02-12~13-23 {c(q[0],q[1]):+.3f}, 13-23~24-26 {c(q[1],q[2]):+.3f} | best view of each pair: IC {I[3][bp,range(28)].mean():+.3f} -> 24-26 {I[2][bp,range(28)].mean():+.3f} | one common view: {I[3][bc].mean():+.3f} -> {I[2][bc].mean():+.3f}")
print('kept their sign and >0.03 in all three periods:',int(((IC[:3]>.03).all(0)).sum()),'of',IC[0].size,'cells; shifted',int(((IS[:3]>.03).all(0)).sum()))

"""Second map, axes other than past return: lead-lag between currencies, same-slot persistence, state deciding follow or fade."""
from bk import *
wk=np.unique(lv.wkid,return_inverse=True)[1]
def T_(y,i):b=np.bincount(wk[i],np.nan_to_num(y),40);return b.sum()/np.sqrt((b**2).sum()+1e-15)
r5=np.nan_to_num(np.nan_to_num(np.diff(lc,axis=0,prepend=lc[:1]))/sg8)
def cum(L):return np.nan_to_num(pd.DataFrame(r5).rolling(L).sum().to_numpy())/L**.5
print('(1) lead-lag, best |t| of 56 ordered pairs against day-shifted versions')
for L,H in((1,1),(3,6),(12,12),(48,48),(136,136)):
    s=cum(L);f=np.zeros_like(s);f[:-H]=cum(H)[H:];i=np.arange(3000,N-H,max(1,H//4));best=[]
    for z in(0,272*9,272*31,272*70,272*110):
        a=np.roll(s,z,0);t=np.array([[T_(a[i,x]*f[i,y],i) if x!=y else 0 for y in range(8)] for x in range(8)]);best.append(np.abs(t).max())
        if z==0:t0=t
    x,y=np.unravel_index(np.abs(t0).argmax(),(8,8));print(L,H,'real %.2f (%s->%s %+.2f) shifted'%(best[0],CC[x],CC[y],t0[x,y]),np.round(best[1:],2))
print('(2) same half hour on previous days -> today')
sl=SM//30;U=np.unique(sl);X=np.zeros((ND,len(U),8))
for g in range(ND):
    for a,u in enumerate(U):X[g,a]=r5[D0[g]:D1[g]][sl[D0[g]:D1[g]]==u].sum(0)
X=X[ddow<5];w5=wk[D0[ddow<5]]
for n in(1,5,10,20,40):
    m_=np.nan_to_num(pd.DataFrame(X.reshape(len(X),-1)).rolling(n).mean().shift().to_numpy().reshape(X.shape));y=(m_*X).sum(2)/(np.abs(m_).sum(2)+1e-9)*2;t=[(lambda b:b.sum()/np.sqrt((b**2).sum()+1e-12))(np.bincount(w5,y[:,a],40)) for a in range(len(U))];b=np.bincount(w5,y.sum(1),40);print(n,'all slots t %.2f'%(b.sum()/np.sqrt((b**2).sum())),'extremes',[(int(U[a]*30//60),int(U[a]*30%60),round(float(t[a]),1)) for a in np.argsort(-np.abs(t))[:4]])
print('(3) follow a past move, bp per unit (t), by tercile low/mid/high of a state')
R_=lambda x:pd.Series(x).rolling(2720,min_periods=500).rank(pct=True).to_numpy();v1=pd.DataFrame(np.abs(r5)).rolling(272).mean().to_numpy().mean(1);ST=dict(vol=R_(v1),volume=R_(pd.Series(VOL.sum(1)).rolling(272).mean()),dispersion=R_(np.nanstd(cum(1360),1)),efficiency=R_(np.abs(cum(272)).mean(1)/(v1+1e-9)))
for L,H in((96,136),(272,272),(272,816),(1360,816)):
    s=cum(L);f=np.full_like(s,np.nan);f[:-H-1]=(lc[H+1:]-lc[1:-H])*1e4
    for nm,z in ST.items():
        o=[]
        for a in(0,1,2):i=np.flatnonzero((z>a/3)&(z<=(a+1)/3)&~np.isnan(f[:,0])&(np.arange(N)%6==0));x=s[i]-s[i].mean(1,keepdims=True);y=(x*f[i]).sum(1)/np.abs(x).sum(1)*2;o.append(f'{y.mean():+.1f}({T_(y,i):+.1f})')
        print(L,H,nm,o)

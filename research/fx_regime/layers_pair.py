"""Four layers, each measured by its own yardstick, separately for every pair. Nothing here uses profit of a finished trade."""
import sys;sys.argv=['states.py','60'];import labs0                      # constitution check comes first
from states import *
q=pd.read_pickle(S+'/pf60_0.pkl');ID=q['ID'];i,p,t,D=ID.T;ok=t<b.n-80;i,p,t,D=i[ok],p[ok],t[ok],D[ok];O=OB;A_=A[t+1,p];O0=O[t+1,p];K=27
@njit(cache=True)
def walk_(p,t,D,O,h,l,A,sp,sl):
    n=len(p);ff=np.zeros(n);ex=np.zeros((n,5));fl=np.zeros((n,5));xl=np.full((n,3),np.nan);tail=np.zeros((n,3));LM=(0.,.05,.1,.2,.3)
    for m in range(n):
        k,s,d=p[m],t[m]+1,D[m];a=A[s,k];o=O[s,k]
        for j in range(s,s+72):
            up=d*((h[j,k] if d>0 else l[j,k])-o)/a;dn=d*((l[j,k] if d>0 else h[j,k])-o)/a
            if dn<=-.5:ff[m]=-1;break
            if up>=.5:ff[m]=1;break
        for c in range(5):              # execution: distance between decision price and the fill, unfilled orders are filled 6 hours later at market
            if c==0:ex[m,c]=sp[k]/2/a+sl[k]/a;fl[m,c]=1;continue
            for j in range(s,s+6):
                if d*(o-(l[j,k] if d>0 else h[j,k]))/a>LM[c]+sp[k]/a*.6:ex[m,c]=-LM[c]+sp[k]/2/a;fl[m,c]=1;break
            if fl[m,c]==0:ex[m,c]=d*(O[s+6,k]-o)/a+sp[k]/2/a+sl[k]/a
        for c in range(3):              # exit: what the trade would still have done in the 24h after a stop; how much loss the stop saved at 3 days
            st=(.5,1.,2.)[c]
            for j in range(s,s+48):
                if d*((l[j,k] if d>0 else h[j,k])-o)/a<=-st:xl[m,c]=d*(O[j+24,k]-o)/a+st;break
    return ff,ex,fl,xl
ff,ex,fl,xl=walk_(p,t,D,O,h,l,A,M.sp,M.sl);live=np.unique(p);r=dict(live=live)
cell=lambda v,g,n:(np.bincount(g,np.nan_to_num(v),n),np.bincount(g,~np.isnan(v),n))
r['T']=[x.reshape(28,K) for x in cell(np.where(ff==0,np.nan,ff>0),p*K+i,28*K)];r['E']=np.stack([np.bincount(p,ex[:,c],28)/np.maximum(np.bincount(p,minlength=28),1) for c in range(5)],1);r['fill']=fl.mean(0);r['Eadv']=[(ex[fl[:,c]==1,c]).mean() for c in range(5)]
r['X']=np.stack([(lambda z:z[0]/np.maximum(z[1],1))(cell(xl[:,c],p,28)) for c in range(3)],1);r['Xhit']=(~np.isnan(xl)).mean(0)
lr=np.log(b.c[1:]/b.c[:-1]);w=np.abs(b.dow[1:]);dc=M.c[D1-1];dr=np.diff(np.log(dc),axis=0);vr=np.array([np.var(np.log(dc[5:,k]/dc[:-5,k]))/(5*np.var(dr[:,k])) for k in range(28)]);sess_=np.array([[np.abs(lr[(b.SM[1:]>=x)&(b.SM[1:]<y)][:,k]).mean() for x,y in((60,540),(540,960),(960,1380))] for k in range(28)])
r['trait']=np.c_[np.nanmedian(AT5,0)/PIP,costA*100,vr,sess_[:,0]/sess_.mean(1),sess_[:,1]/sess_.mean(1),sess_[:,2]/sess_.mean(1)];pd.to_pickle(r,S+'/lay.pkl');print(YEAR,len(p))

"""Every logic on every pair separately, with its own numbers. Per pair: 27 states x 2 speeds, fundamental permission (4), order (market / limit 0.1 range better), stop (0.5 1 2 3 average day ranges OF THAT PAIR), target (none 1 2).
usage: pairfit.py <60|240> <shift weeks>. shift>0 = control: signals moved by whole weeks against the prices of the same pair."""
import sys;mins=sys.argv[1];SHW=int(sys.argv[2]);sys.argv=['states.py',mins];from states import *
CB=[(L_,s,t) for L_ in(0,1) for s in(.5,1.,2.,3.) for t in(0.,1.,2.)];wkb=np.unique(lv.wkid[b.st],return_inverse=True)[1]
f_=lambda x:np.sign(np.nan_to_num(daily(x)));PM=np.stack([np.zeros((b.n,28)),f_(lf27.z0(lf27.R3)),f_(-lf27.m(20)),f_(lf27.z0(lf27.dy(lf27.yy,20)))]).astype(np.int8)
if SHW:k=SHW*5*per;SX=np.roll(SX,k,1);PM=np.roll(PM,k,1);PM[0]=0
@njit(cache=True)
def tr(SX,O,h,l,A,nb,sp,sl,RD,mk,d_,bad,cheap,maxb,CBa):
    K,T,P=SX.shape;m=0;cap=1500000;ID=np.zeros((cap,4),np.int32);R=np.full((cap,len(CBa)),np.nan,np.float32);X=np.zeros((cap,len(CBa)),np.int16)
    for p in range(P):
        if not cheap[p]:continue
        for i in range(K):
            for t in range(10,T-maxb-9):
                D=SX[i,t,p]
                if D==0 or SX[i,t-1,p]==D or bad[t+1] or np.isnan(A[t+1,p]):continue
                a=A[t+1,p];off=0. if D>0 else sp[p];u=t+1
                while u<t+1+maxb and SX[i,u,p]==D:u+=1
                end=u+1                    # state gone at close of u -> out at open of u+1
                ID[m,0]=i;ID[m,1]=p;ID[m,2]=t;ID[m,3]=D
                for c in range(len(CBa)):
                    f=t+1;fill=True
                    if CBa[c,0]==0:e=O[f,p]+(sp[p] if D>0 else 0.)+D*sl[p]
                    else:
                        base=O[t+1,p]+(sp[p] if D>0 else 0.);e=base-D*.1*a;fill=False
                        for f in range(t+1,min(t+7,end)):
                            if D*(e-((l[f,p] if D>0 else h[f,p])+(sp[p] if D>0 else 0.)))>.1*sp[p]:fill=True;break
                    if not fill:continue
                    st=e-D*CBa[c,1]*a;tg=e+D*CBa[c,2]*a if CBa[c,2]>0 else e+D*1e9;ac=0.
                    for j in range(f,end+1):
                        x=np.nan;Q=O[j,p]+off
                        if j>f and nb[j]>0:ac-=nb[j]*(mk-D*RD[d_[j],p])/365*e/a
                        if j==end:x=Q-D*sl[p]
                        elif D*((l[j,p] if D>0 else h[j,p])+off-st)<=0:x=((min(Q,st) if D>0 else max(Q,st)) if j>f else st)-D*sl[p]
                        elif j>f and D*((h[j,p] if D>0 else l[j,p])+off-tg)>=0:x=tg
                        if not np.isnan(x):R[m,c]=D*(x-e)/a+ac;X[m,c]=j-t-1;break
                m+=1
    return ID[:m],R[:m],X[:m]
CBa=np.array(CB,float);ID,R,XJ=tr(SX,OB,h,l,A,nb,M.sp,M.sl,RD,MK,b.d,bad,costA<.12,10*per,CBa)
nw=wkb.max()+1;K=len(NM_);nc=len(CB);W=np.zeros((28,K,4,nc,nw),np.float32);n_=np.zeros((28,K,4,nc),np.int32);ok=~np.isnan(R);Rz=np.where(ok,R,0)
for z in range(4):
    g=np.ones(len(ID),bool) if z==0 else PM[z][ID[:,2],ID[:,1]]==ID[:,3];i=ID[g]
    for c in range(nc):np.add.at(W,(i[:,1],i[:,0],z,c,wkb[i[:,2]]),Rz[g,c]);np.add.at(n_,(i[:,1],i[:,0],z,c),ok[g,c])
o=dict(W=W,n=n_,names=NM_,CB=CB)
if not SHW:o.update(ID=ID,R=R,X=XJ,PM=np.stack([PM[z][ID[:,2],ID[:,1]]==ID[:,3] if z else np.ones(len(ID),bool) for z in range(4)]),A=A[ID[:,2]+1,ID[:,1]]/PIP[ID[:,1]],st=b.st,mon=lv.mon[b.st][ID[:,2]])
pd.to_pickle(o,f'{S}/pf{mins}_{SHW}.pkl');print(YEAR,mins,SHW,len(ID),flush=True)

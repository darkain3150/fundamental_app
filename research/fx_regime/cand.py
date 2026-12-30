"""Stage 2: idea x side x way out x fundamental permission -> daily marked result in units of the risk per trade. shift>0 = control: same signals moved by whole weeks, so every link with the market is false."""
import sys,os;from sig import *
EX=dict(trail=(.7,816,1.5,0.),day=(1.,272,0.,0.),swing=(1.2,1360,1.5,.4))
@njit(cache=True)
def sim2(o,h,l,at,nite,q,p,d,sp,sl,di,ddx,stop,mx,trail,act,RD,mk):
    n=len(q);N=len(o);J=np.zeros(n,np.int64);R=np.zeros(n);V=np.zeros((n,9))
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];off=0. if D>0 else sp[k];e=o[b,k]+(sp[k] if D>0 else 0.)+D*sl[k];st=e-D*stop*a;mf=0.;pv=0.;L=min(N-2,b+mx);g0=di[b]
        for j in range(b,N-1):
            O=o[j,k]+off;hi=h[j,k]+off;lw=l[j,k]+off;z=min(8,di[j]-g0)
            if j>b and nite[j]>0:w=nite[j]*(mk-D*RD[di[j],k])/365*e/a/stop;R[i]-=w;V[i,z]-=w
            x=np.nan
            if j>=L:x=O-D*sl[k]
            elif D*((lw if D>0 else hi)-st)<=0:x=(min(O,st) if D>0 else max(O,st))-D*sl[k]
            if not np.isnan(x):g=D*(x-e)/a/stop;V[i,z]+=g-pv;R[i]+=g;J[i]=j;break
            if j==N-2 or di[j+1]!=di[j]:g=D*(o[j+1,k]+off-e)/a/stop;V[i,z]+=g-pv;pv=g
            mf=max(mf,D*((hi if D>0 else lw)-e)/a)
            if trail>0 and mf>act:
                y=e+D*(mf-trail)*a
                if D*(y-st)>0:st=y
    return J,R,V
@njit(cache=True)
def agg(V,g0,G,nd):
    "G: signals x gates (bool) -> gates x days"
    n,m=G.shape;X=np.zeros((m,nd),np.float32);c=np.zeros(m,np.int32)
    for i in range(n):
        for u in range(m):
            if G[i,u]:
                c[u]+=1
                for z in range(9):
                    if g0[i]+z<nd:X[u,g0[i]+z]+=V[i,z]
    return X,c
def gates(q,p,d,VW):
    g=np.where(SM[q]>=125,di[q],di[q]-1);G=np.ones((len(q),len(VW)+1),np.bool_)
    for u,v in enumerate(VW):G[:,u+1]=d*(v[g,B1[p]]-v[g,B2[p]])>.8
    return G
def runsig(q,p,d,ex,shift):
    st,mx,tr,ac=EX[ex];q2=(q.astype(np.int64)+shift*5*272)%N;ok=(q2>1400)&(q2<N-5)&~np.isnan(AT5[q2,p]);return q2,ok,(st,mx,tr,ac)
if __name__=='__main__':
    lo,hi,shift=map(int,sys.argv[1:4]);A=sum([pd.read_pickle(f'{S}/sig{i}.pkl') for i in range(4)],[])[lo::hi];VV=pd.read_pickle(S+f"/sig4{os.environ.get('TAG','')}.pkl");VW=[v[1] for v in VV.values()];X=[];I_=[];FREE=os.environ.get('FREE')=='1';TAG=os.environ.get('TAG','')+('g' if FREE else '');SP,SL,NI=(M.sp*0,M.sl*0,NT*0) if FREE else (M.sp,M.sl,NT)   # FREE = no spread, slippage, swap: is there any direction at all?
    for n,f,q,p,d in A:
        for sd in(1,-1):
            G=gates(q,p,(d*sd).astype(np.int8),VW)
            for ex in EX:
                q2,ok,a=runsig(q,p,d,ex,shift);J,R,V=sim2(M.o,M.h,M.l,AT5,NI,q2[ok],p[ok].astype(np.int64),(d*sd)[ok].astype(np.int64),SP,SL,di,ND,*a,RD,MK);x,c_=agg(V,di[q2[ok]],G[ok],ND);k=c_>=5*NMO;X.append(x[k]);I_+=[(n,f,sd,ex,u,int(c_[u])) for u in np.flatnonzero(k)]
    X=np.concatenate(X);np.save(f'{S}/cand_{TAG}{shift}_{lo}.npy',X);pd.to_pickle(I_,f'{S}/cand_{TAG}{shift}_{lo}.pkl');print(lo,shift,X.shape,'mean R per day',X.mean())

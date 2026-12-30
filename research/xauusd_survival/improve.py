"""Loss-driven improvements to v4.  usage: python improve.py DATA_DIR mgmt | filt"""
import sys,warnings;warnings.filterwarnings('ignore')
import engine as E,logic_v2 as V,swing as W,losses as Z,pandas as pd,numpy as np
from numba import njit
SP,SL=E.SP,E.SL_
@njit(cache=True)
def resim(o,h,l,F,Xt,Dv,P,S,T,mk,be,part,tpA):
    """re-manage known fills. S/T = stop/TP $; be = move stop to entry after be*S; part = share closed at tpA*S. SL first in a bar."""
    n=len(F);R=np.zeros((2*n,8));k=0;ST=np.full(len(o),np.nan)
    for j in range(n):
        f,xt,D,p,s0=F[j],Xt[j],Dv[j],P[j],S[j]
        if xt<=f or s0<=0: continue
        off=0. if D>0 else SP;st=p-D*s0;open_a=part>0;best=p;ex=-1;px=0.
        for q in range(f,xt+1):
            if q>f or mk[j]:
                if q>=xt or D*(o[q]+off-st)<=0: ex=q;px=o[q]+off-D*SL;ST[q]=st;break
            ST[q]=st;adv=l[q] if D>0 else h[q]+SP;fav=h[q] if D>0 else l[q]+SP
            if D*(adv-st)<=0: ex=q;px=st-D*SL;break
            if q>f or mk[j]:
                if open_a and D*(fav-p)>=tpA*s0:
                    R[k,0]=f;R[k,1]=q;R[k,2]=D;R[k,3]=tpA*s0;R[k,4]=s0;R[k,5]=p;R[k,6]=part;R[k,7]=j;k+=1;open_a=False
                if T[j]>0 and D*(fav-p)>=T[j]: ex=q;px=p+D*T[j];break
            if D*(fav-best)>0: best=fav
            if be>0 and D*(best-p)>=be*s0 and D*(p-st)>0 and D*(o[min(q+1,len(o)-1)]+off-p)>0: st=p
        if ex<0: continue
        w=1.
        if part>0:
            if open_a: w=1.
            else: w=1.-part
        R[k,0]=f;R[k,1]=ex;R[k,2]=D;R[k,3]=D*(px-p);R[k,4]=s0;R[k,5]=p;R[k,6]=w;R[k,7]=j;k+=1
    R=R[:k];return R[np.argsort(R[:,0],kind='mergesort')],ST
def base(M,s,c):
    t=s[c].reset_index(drop=True);last=pd.Series(np.arange(len(M.o))).groupby(M.dk).last().to_numpy();f=t.f.astype(int).to_numpy()
    return t,f,np.minimum(M.at(M.dk[f],1410),last[M.dk[f]]),M.atr[M.dk[f]]
TPM=dict(A=2.,C=2.,D=2.,E=1.)
def variant(M,s,c,C1,sl='orig',tp='orig',confirm=False,be=0.,part=0.,tpA=.5):
    t,f,xt,at=base(M,s,c);D=t.D.to_numpy();p=t.p.to_numpy().copy();S0=t.sl.to_numpy();mk=np.full(len(t),c=='D');keep=np.ones(len(t),bool);f=f.copy()
    nx=C1.nx
    if confirm:                          # wait (max 4 bars) for a closed 15m bar beyond the broken level, then market order
        cl=C1.b.c.to_numpy()
        for i in range(len(t)):
            j=np.searchsorted(nx,f[i],side='right');keep[i]=False
            for q in range(j,min(j+4,len(nx))):
                if nx[q]>=xt[i]:break
                if D[i]*(cl[q]-p[i])>0:
                    f[i]=nx[q];p[i]=M.o[f[i]]+(SP+SL if D[i]>0 else -SL);mk[i]=True;keep[i]=True;break
    S=S0.copy()
    if sl!='orig':
        j=np.maximum(np.searchsorted(nx,f,side='right')-1,0);X=(C1.b if sl=='m15' else C1.X).iloc[j]
        lv=np.where(D>0,X.sl,X.sh).astype(float);d=D*(p-lv)+.05*at;S=np.where(np.isfinite(d)&(d>0),np.clip(d,.15*at,.7*at),S0)
    T=S0*TPM[c] if tp=='orig' else S*float(tp)
    R,ST=resim(M.o,M.h,M.l,f[keep],xt[keep],D[keep],p[keep],S[keep],T[keep],mk[keep],be,part,tpA);R[:,7]=np.flatnonzero(keep)[R[:,7].astype(int)];return R,ST
def tstat(R,M,nm):
    d=pd.DataFrame(R,columns='f x D pnl d p w g'.split());g=d.groupby('g');pnl=(d.pnl*d.w).groupby(d.g).sum();r=pnl/g.d.first();m=M.month[g.f.first().astype(int)];mr=r.groupby(m).sum()
    return dict(n=len(r),per_month=len(r)/nm,win=(r>0).mean(),pips=pnl.mean()*10,R=r.mean(),t=r.mean()/r.std()*len(r)**.5,R_month=mr.sum()/nm)
if __name__=='__main__':
    R_,w=sys.argv[1:3];pd.set_option('display.width',220);M=E.Mkt(E.load(R_,'2024-01-01','2026-01-01'));s=V.signals(M);C1=W.Ctx(M,60)
    if w=='mgmt':
        r=[]
        VV={'v4':{},'SL m15 swing':dict(sl='m15'),'SL h1 swing':dict(sl='h1'),'SL m15,TP 2R':dict(sl='m15',tp=2),'SL h1,TP 2R':dict(sl='h1',tp=2),'SL h1,TP 1R':dict(sl='h1',tp=1),'confirm':dict(confirm=True),'confirm+SL m15':dict(confirm=True,sl='m15'),'BE .5':dict(be=.5),'BE 1':dict(be=1.),'part50@.5':dict(part=.5,tpA=.5),'part50@.5+BE':dict(part=.5,tpA=.5,be=.5),'part50@1':dict(part=.5,tpA=1.),'part50@1+BE':dict(part=.5,tpA=1.,be=1.),'TP .5R':dict(tp=.5),'TP 1R':dict(tp=1),'TP 3R':dict(tp=3)}
        for n,k in VV.items():
            for c in 'ACDE':r.append(dict(v=n,s=c,**tstat(variant(M,s,c,C1,**k)[0],M,24)))
        r=pd.DataFrame(r);chk=r[r.v=='v4'].set_index('s');print('resim==original:',{c:bool(abs(chk.R[c]-s[c].R.mean())<1e-6) for c in 'ACDE'})
        for q in ('win','pips','R','t'):print(q);print(r.pivot(index='v',columns='s',values=q).reindex(VV).assign(avg=lambda x:x.mean(axis=1)).round(2).T.to_string())
    if w=='filt':
        t,X=Z.state(M,s,C1,W.Ctx(M,240));h=np.minimum((t.ts.dt.year-2024)*2+(t.ts.dt.month>6),3)
        b1=X.vote_strength<=1;b2=X.atr_chg<.95;b3=X.h1_er<.15;b=b1.astype(int)+b2+b3
        F={'all':b>=0,'vote>=3':~b1,'atr_chg>=.95':~b2,'h1_er>=.15':~b3,'bad<=1':b<=1,'bad==0':b==0}
        for n,k in F.items():
            z=t[k];print(f'{n:14s}',len(z),'per month %.1f win %.3f R %.3f t %.2f pips %.1f totalR %.0f'%(len(z)/24,(z.R>0).mean(),z.R.mean(),z.R.mean()/z.R.std()*len(z)**.5,z.pnl.mean()*10,z.R.sum()),'halves',[round(z.R[h[k]==i].mean(),2) for i in range(4)],'by strat win',(z.R>0).groupby(z.s).mean().round(2).to_dict())
        print(t.groupby(b).R.agg(['size','mean',lambda x:(x>0).mean()]).round(3).to_string())

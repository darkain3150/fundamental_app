"""Portfolio engine on M5 bars, 28 pairs x B books (a pair can be long in one book and short in another = hedge).
Decisions use CLOSED H1 bars and execute at the open of the next M5 bar. Stops before partial targets inside a bar. Bid data."""
import numpy as np
from numba import njit
from costs import *
MU=12
@njit(cache=True)
def put(log,nl,a,b,c,d,e,f,g,h):
    if nl<len(log):
        log[nl,0]=a;log[nl,1]=b;log[nl,2]=c;log[nl,3]=d;log[nl,4]=e;log[nl,5]=f;log[nl,6]=g;log[nl,7]=h
    return nl+1
@njit(cache=True)
def sim(o,h,l,c,hb,day,blk,nite,fri,bad,sp,sl_,sw,jc,Sd,Sc,Sz,AT,CFG,i0,i1,bal,E0,k,rmax,cap,ccap,dl,fl,buf,b1,b2,live,log,ex):
    """hb[q]=index of the last closed H1 bar if q opens a new hour else -1; day=09:00 JST day id; nite=swap nights booked at bar q;
    Sd[B,H,P] direction, Sc score, AT[H,P] daily range; CFG[B]: stop,trail,step,Nmax,tp,frac,exitmode,max hold hours(0=none),weight,re-entry wait hours; step<0 adds on dips (same stop); jc[P]=column of quote->JPY (-1: quote is JPY)"""
    B=Sd.shape[0];P=o.shape[1];K=B*P;n=np.zeros(K,np.int64);dr=np.zeros(K);st=np.zeros(K);best=np.zeros(K);la=np.zeros(K);at=np.zeros(K)
    ep=np.zeros((K,MU));lo=np.zeros((K,MU));part=np.zeros((K,MU));tq=np.zeros((K,MU),np.int64);real=np.zeros((K,MU));l0=np.zeros((K,MU));r0=np.zeros((K,MU))
    nl=0;ds=bal;cd=-1;mineq=bal;wd=0.;mxr=0.;ne=0;hedge=0;off=False;cooldown=np.zeros(K);mxp=0
    def J(p,q):return 1. if jc[p]<0 else c[q-1 if q>0 else 0,jc[p]]
    for q in range(i0,i1):
        last=q==i1-1
        if n.sum()>0 and nite[q]>0:
            for x in range(K):
                if n[x]>0:
                    p=x%P;D=dr[x];w=sw[0 if D>0 else 1,p]*o[q,p]*nite[q]
                    for u in range(n[x]):v=w*lo[x,u]*1e5*J(p,q);bal+=v;real[x,u]+=w*lo[x,u]
        # mark to market at the open; loss still possible down to the stops; risk against entry
        eq=bal;need=0.;rk=0.;cr=np.zeros(8)
        for x in range(K):
            if n[x]>0:
                p=x%P;D=dr[x];pr=o[q,p]+(0. if D>0 else sp[p]);f=1e5*J(p,q)
                for u in range(n[x]):
                    eq+=D*(pr-ep[x,u])*lo[x,u]*f;need+=max(0.,D*(pr-st[x]))*lo[x,u]*f;y=max(0.,D*(ep[x,u]-st[x]))*lo[x,u]*f;rk+=y;cr[b1[p]]+=y*D;cr[b2[p]]-=y*D
        flat=last or fri[q]
        if day[q]!=cd:
            cd=day[q];ds=eq;off=False
            if eq-buf*need<max(ds*(1-dl),E0*fl):flat=True
        H=hb[q]
        for x in range(K):
            if n[x]>0:
                p=x%P;b=x//P;D=dr[x];go=flat
                if H>=0 and not go:
                    s=Sd[b,H,p];go=(s==-D) or (s==0 and CFG[b,6]>0) or (CFG[b,7]>0 and q-tq[x,0]>=12*CFG[b,7])
                if go:
                    f=1e5*J(p,q);pr=o[q,p]+(sp[p] if D<0 else 0.)-D*sl_[p]
                    for u in range(n[x]):
                        z=D*(pr-ep[x,u]);bal+=z*lo[x,u]*f;real[x,u]+=z*lo[x,u]
                        nl=put(log,nl,tq[x,u],q,x,D,real[x,u]/l0[x,u],l0[x,u],r0[x,u],ep[x,u])
                    n[x]=0;cooldown[x]=q
        if H>=0 and not flat and not bad[q] and not last:
            # one ranked pass over all pairs: first units and add-ons compete by score
            od=np.argsort(-np.abs(Sc[:,H,:].copy().reshape(K)))
            eq=bal;need=0.;rk=0.;cr[:]=0.
            for x in range(K):
                if n[x]>0:
                    p=x%P;D=dr[x];pr=o[q,p]+(0. if D>0 else sp[p]);f=1e5*J(p,q)
                    for u in range(n[x]):eq+=D*(pr-ep[x,u])*lo[x,u]*f;need+=max(0.,D*(pr-st[x]))*lo[x,u]*f;y=max(0.,D*(ep[x,u]-st[x]))*lo[x,u]*f;rk+=y;cr[b1[p]]+=y*D;cr[b2[p]]-=y*D
            for x in od:
                p=x%P;b=x//P;D=Sd[b,H,p]
                if D==0 or not live[q,p] or np.isnan(AT[H,p]):continue
                a=AT[H,p];f=1e5*J(p,q);pr=o[q,p]+(sp[p] if D>0 else 0.)+D*sl_[p]
                if n[x]==0:
                    if Sd[b,max(H-1,0),p]==D and cooldown[x]>0 and q-cooldown[x]<12*CFG[b,9]:continue
                    dist=CFG[b,0]*a
                elif n[x]<CFG[b,3] and D==dr[x] and (D*(o[q,p]-la[x])>=CFG[b,2]*at[x] if CFG[b,2]>0 else D*(o[q,p]-la[x])<=CFG[b,2]*at[x]):dist=max(D*(pr-st[x]),.25*CFG[b,0]*a)
                else:continue
                R=min(k*max(0.,eq-E0*fl),rmax*eq)*CFG[b,8]*Sz[b,H,p]
                room=min((eq-buf*need-max(ds*(1-dl),E0*fl))/buf,E0*cap-rk)
                g1=D*cr[b1[p]];g2=-D*cr[b2[p]];room=min(room,E0*ccap-max(g1,g2,0.))
                R=min(R,room)
                L=np.floor(R/(dist*f)*100+1e-9)/100;L=min(L,30.)
                if L<.01:continue
                if n[x]==0:st[x]=pr-D*dist;dr[x]=D;best[x]=o[q,p];at[x]=a
                u=n[x];n[x]+=1;ep[x,u]=pr;lo[x,u]=L;l0[x,u]=L;r0[x,u]=dist;part[x,u]=0;tq[x,u]=q;real[x,u]=0.;la[x]=o[q,p];ne+=1
                y=D*(pr-st[x])*L*f;need+=y;rk+=y;cr[b1[p]]+=y*D;cr[b2[p]]-=y*D;mxr=max(mxr,rk)
        # intrabar
        w=bal;nb=0;ng=0
        for x in range(K):
            if n[x]==0:continue
            p=x%P;b=x//P;D=dr[x];f=1e5*J(p,q);nb+=1;s=st[x];off_=0. if D>0 else sp[p]
            adv=(l[q,p] if D>0 else h[q,p])+off_;fav=(h[q,p] if D>0 else l[q,p])+off_;opn=o[q,p]+off_
            if D*(adv-s)<=0:
                pr=(min(s,opn) if D>0 else max(s,opn))-D*sl_[p]
                for u in range(n[x]):
                    z=D*(pr-ep[x,u]);bal+=z*lo[x,u]*f;w+=z*lo[x,u]*f;real[x,u]+=z*lo[x,u]
                    nl=put(log,nl,tq[x,u],q,x,D,real[x,u]/l0[x,u],l0[x,u],r0[x,u],ep[x,u])
                n[x]=0;cooldown[x]=q;continue
            for u in range(n[x]):w+=D*(adv-ep[x,u])*lo[x,u]*f
            if CFG[b,4]>0:
                u=0
                while u<n[x]:
                    t=ep[x,u]+D*CFG[b,4]*at[x]
                    if part[x,u]==0 and D*(fav-t)>0:
                        a=lo[x,u] if CFG[b,5]>=1 else np.floor(lo[x,u]*CFG[b,5]*100+1e-9)/100
                        z=D*(t-ep[x,u]);bal+=z*a*f;real[x,u]+=z*a;lo[x,u]-=a;part[x,u]=1
                        if lo[x,u]<.005:
                            nl=put(log,nl,tq[x,u],q,x,D,real[x,u]/l0[x,u],l0[x,u],r0[x,u],ep[x,u])
                            m=n[x]-1
                            ep[x,u]=ep[x,m];lo[x,u]=lo[x,m];part[x,u]=part[x,m];real[x,u]=real[x,m];l0[x,u]=l0[x,m];r0[x,u]=r0[x,m]
                            tq[x,u]=tq[x,m];n[x]=m;continue
                    u+=1
                if n[x]==0:cooldown[x]=q;continue
            v=h[q,p] if D>0 else l[q,p]
            if D*(v-best[x])>0:best[x]=v
            if CFG[b,1]>0:
                s2=best[x]+off_-D*CFG[b,1]*at[x]
                if D*(s2-st[x])>0:st[x]=s2
        mxp=max(mxp,nb);mineq=min(mineq,w);wd=min(wd,w/ds-1)
        ex[q]=bal
    return bal,mineq,wd,mxr,ne,nl,mxp

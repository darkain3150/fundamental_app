"""Portfolio, two forms. (1) netted: opposite wishes of logics cancel inside the account, only the difference is traded. (2) A,B,C,D each with an own budget in one account, floating loss watched jointly."""
import sys;from r3 import *
OPN=np.vstack([M.o,M.c[-1:]]);NTc=np.asarray(M.nite,float)
def posn(b):
    "wish of a logic in risk units per price unit (1 unit = its stop distance)"
    x=np.zeros((N+1,28));u=b.d/(b.stop*AT5[b.q,b.p]);a=np.minimum(b.q+b.late,N);np.add.at(x,(a,b.p),u);np.add.at(x,(np.maximum(np.minimum(b.J+1,N),a),b.p),-u);return np.cumsum(x,0)[:N]
def pnl(X,sp=1.,sw=1.,band=0.):
    if band:
        Y=np.zeros_like(X);y=np.zeros(28);u=np.nanmedian(AT5,0)
        for t in range(N):
            k=np.abs(X[t]-y)*u>band;y=np.where(k,X[t],y);Y[t]=y
        X=Y
    dP=np.diff(OPN,axis=0);g=(X*dP);tr=np.abs(np.diff(X,axis=0,prepend=np.zeros((1,28))));c=tr*(M.sp/2+M.sl)*sp;s=np.abs(X)*M.o*(NTc[:,None]*.04/365)*sw;return g.sum(1),c.sum(1),s.sum(1)
day_=lambda x:np.bincount(di,x,ND)[ddow<5];MOD=lv.mon[D0][ddow<5]
sh_=lambda x:x.mean()/(x.std()+1e-12)*252**.5
def netted(B,tag):
    B=[b for b in B if len(b.q)>40];n=len(B);G=np.zeros((len(MOD),n));K=G.copy();SW=G.copy();PX=[]
    for j,b in enumerate(B):x=posn(b);g,c,s=pnl(x);k=1/(day_(g).std()+1e-9);G[:,j],K[:,j],SW[:,j]=day_(g)*k,day_(c)*k,day_(s)*k;PX.append((x*k).astype(np.float32))
    A=sum(PX);g,c,s=pnl(A);v=day_(g).std();q=[f'gross {sh_(day_(g)):+.2f}',f'spread cost alone sum {K.sum(1).mean()/v*15.9:.2f} -> netted {day_(c).mean()/v*15.9:.2f}',f'swap sum {SW.sum(1).mean()/v*15.9:.2f} -> netted {day_(s).mean()/v*15.9:.2f}',f'net {sh_(day_(g-c-s)):+.2f}'];print(tag,n,'ALL EQUAL',q,flush=True)
    for basis,Z in(('by gross',G),('by net',G-K-SW)):
        W=np.zeros((13,n))
        for m in range(1,10):
            i=np.flatnonzero(MOD==m);tr=np.ones(len(MOD),bool);tr[max(0,i[0]-8):i[-1]+9]=False;X=Z[tr];t=X.mean(0)/(X.std(0)+1e-9)*len(X)**.5;w=np.clip(t-.8,0,None);W[m]=w/(np.sqrt(w@np.corrcoef(G[tr].T)@w)+1e-9)
        X=np.zeros((N,28))
        for j in range(n):X+=PX[j]*W[lv.mon,j][:,None]
        for band in(0.,.25):
            g,c,s=pnl(X,band=band*np.abs(X).max(1).mean()*np.nanmedian(AT5)*3);r=day_(g-c-s);print(f'   hidden-month weights {basis:8s} band {band}: gross {sh_(day_(g)):+.2f} net {sh_(r):+.2f} net without swap {sh_(day_(g-c)):+.2f} months',np.round([r[MOD==k].sum()/r.std() for k in range(1,10)],1),flush=True)
@njit(cache=True)
def acc2(o,h,l,sp,sl,at,di,mon,q,p,d,e,J,R,stop,bk,rk,bud,cap,flim,nb,target,NI,DI,RD,mk):
    "every logic runs by itself inside its budget; joint limits: open risk cap, new entries stop when joint floating loss < flim, all closed at -3.3% day"
    S=120;n=len(q);sl_=np.full(S,-1);u=np.zeros(S);eq=1.;ptr=0;cd=-1;cm=0;halt=False;done=False;ms=np.zeros((13,nb+1));wd=0.;lo=1.;d0=1.;wf=0.;wshare=np.zeros(nb);nt=np.zeros(nb);mo=0.;pw=np.zeros(nb);pl=np.zeros(nb);wn=np.zeros(nb);par=np.zeros(nb);last=np.zeros(nb);ko=np.zeros(nb);took=np.zeros(n);pr=np.full(n,np.nan);ac=np.zeros(S)
    for b in range(len(o)-1):
        for s in range(S):
            i=sl_[s]
            if i>=0 and J[i]<=b:x=u[s]*R[i]/stop[i];eq+=x;par[bk[i]]+=x;ko[bk[i]]-=u[s];pr[i]=R[i]/stop[i];sl_[s]=-1
        fl=np.zeros(nb);wl=0.
        for s in range(S):
            i=sl_[s]
            if i>=0:
                k=p[i];of=0. if d[i]>0 else sp[k];a=at[q[i],k]*stop[i]
                if NI[b]>0 and b>q[i]:ac[s]+=NI[b]*(mk-d[i]*RD[DI[b],k])/365*e[i]/a
                x=u[s]*((d[i]*(o[b,k]+of-e[i])-sl[k])/a-ac[s]);fl[bk[i]]+=x;wl+=u[s]*d[i]*((l[b,k] if d[i]>0 else h[b,k])+of-e[i])/a-u[s]*ac[s]
        E=eq+fl.sum()
        if mon[b]!=cm:
            if cm>0:
                ms[cm,nb]=E-1
                for z in range(nb):ms[cm,z]=par[z]+fl[z]-last[z];last[z]=fl[z];par[z]=0.
                eq-=E-1;E=1.
            cm=mon[b];done=False;d0=1.;cd=di[b];halt=False
        if di[b]!=cd:cd=di[b];d0=E;halt=False
        wd=min(wd,eq+wl-d0);lo=min(lo,eq+wl);mo=max(mo,ko.sum())
        if wl<wf:wf=wl;wshare[:]=fl
        hit=target>0 and E>=1+target
        if hit or E-d0<-.033 or E<.932:
            for s in range(S):
                i=sl_[s]
                if i>=0:
                    k=p[i];of=0. if d[i]>0 else sp[k];pr[i]=(d[i]*(o[b,k]+of-e[i])-sl[k])/(at[q[i],k]*stop[i])-ac[s];sl_[s]=-1
            eq=E;par+=fl;ko[:]=0.;halt=True;done=done or hit;fl[:]=0.
        while ptr<n and q[ptr]<=b:
            i=ptr;ptr+=1;z=bk[i]
            if q[i]<b or halt or done or J[i]<=b or E<.94 or E-d0<-.022 or fl.sum()<flim:continue
            if ko[z]+rk[i]>bud[z]+1e-9 or ko.sum()+rk[i]>cap+1e-9:continue
            dup=False
            for s in range(S):
                if sl_[s]>=0 and bk[sl_[s]]==z and p[sl_[s]]==p[i]:dup=True
            if dup:continue
            for s in range(S):
                if sl_[s]<0:sl_[s]=i;u[s]=rk[i];ac[s]=0.;ko[z]+=rk[i];nt[z]+=1;took[i]=1.;break
    fz=0.
    for z in range(nb):ms[cm,z]=par[z]+fl[z]-last[z]
    ms[cm,nb]=E-1;return ms[1:cm+1],wd,lo,wf,wshare,mo,nt,took,pr
def abc(B,risk,bud,cap=.021,flim=-.015,target=0.,show_=True,tag=''):
    q=np.concatenate([b.q for b in B]);f=lambda a:np.concatenate([getattr(b,a) for b in B]);bk=np.concatenate([np.full(len(b.q),i) for i,b in enumerate(B)]);rk=np.concatenate([np.full(len(b.q),r) for b,r in zip(B,risk)]);o=np.argsort(q,kind='stable');pp=f('pips')[o]
    r=acc2(M.o,M.h,M.l,M.sp,M.sl,AT5,di,lv.mon,q[o],f('p')[o],f('d')[o],f('e')[o],f('J')[o],f('R')[o],f('stop')[o],bk[o],rk[o],np.asarray(bud,float),cap,flim,len(B),target,NT,di,RD,MK);ms,wd,lo,wf,ws,mo,nt,tk_,pr=r;P_=pr*f('stop')[o]*AT5[q[o],f('p')[o]]/PIP[f('p')[o]];k=P_[(tk_>0)&~np.isnan(P_)];r=r[:8]+(P_,)
    if show_:print(f"{tag:30s} {ms[:,-1].mean()*100:+5.2f}% {np.round(ms[:,-1]*100,1)} >=4: {(ms[:,-1]>=.0399).sum()} pips {k[k>0].mean():+.1f}/{k[k<=0].mean():+.1f} n {nt.sum()/NMO:.0f} win {(k>0).mean()*100:.1f} | day {wd*100:.2f} low {lo*100:.1f} worst joint floating {wf*100:.2f} open risk max {mo*100:.2f}",flush=True)
    return r
if __name__=='__main__':
    if sys.argv[1]=='net':
        import r1,r6;netted(bigpool()+r1.B+r6.B0+r6.B,'REAL')
    elif sys.argv[1]=='coin':
        for s in map(int,sys.argv[2:]):netted(coins(170,s),f'COIN{s}')
    else:
        P=pool();N_=dict(A='old unwind',B='old failed thrust',C='calm carry',D='narrow shock');X=[next(b for b in P if b.name==v) for v in N_.values()]
        for i,k in enumerate(N_):abc([X[i]],[.0035],[.021],tag=f'{k} alone, whole budget')
        for i,k in enumerate(N_):abc([X[i]],[.0035],[.00525],tag=f'{k} alone, quarter budget')
        for nm,ix in(('A+B',(0,1)),('A+C',(0,2)),('A+B+C',(0,1,2)),('A+B+C+D',(0,1,2,3)),('B+C+D',(1,2,3))):
            for tg in(0.,.043):
                r=abc([X[i] for i in ix],[.0035]*len(ix),[.021/len(ix)]*len(ix),target=tg,tag=f'{nm} equal budgets tg{tg}')
            m=r[0][:,:-1]*100;print('      share of worst joint floating loss %',dict(zip([list(N_)[i] for i in ix],np.round(r[4]*100,2))))
        r=abc(X,[.0035]*4,[.00525]*4,show_=False);print('monthly by logic A B C D sum');print(np.round(r[0]*100,1));print('correlation of months',np.corrcoef(r[0][:,:4].T).round(2).tolist())

import sys,warnings;warnings.filterwarnings('ignore');R=sys.argv[1]
import engine as E,logic_v2 as V,swing as W,pandas as pd,numpy as np
pd.set_option('display.width',220);M=E.Mkt(E.load(R,'2024-01-01','2026-01-01'));s=V.signals(M);C1,C4=W.Ctx(M,60),W.Ctx(M,240)
if sys.argv[2]=='ctx':
    t=pd.concat([s[c].assign(s=c) for c in 'ACDE'],ignore_index=True);X=W.context(M,t,C1,C4);h=np.minimum((t.ts.dt.year-2024)*2+(t.ts.dt.month>6),3);r=[]
    for c in X:
        x=X[c];lo=x<=x.median() if x.nunique()>3 else x<0;a,b=t.R[~lo],t.R[lo];d=a.mean()-b.mean();se=(a.var()/len(a)+b.var()/len(b))**.5
        hs=[t.R[~lo&(h==i)].mean()-t.R[lo&(h==i)].mean() for i in range(4)];r.append((c,a.mean(),b.mean(),len(a),len(b),d/se*.8,sum(np.sign(hs)==np.sign(d))))
    print(pd.DataFrame(r,columns='feature R_high R_low n_high n_low t(approx) halves'.split()).sort_values('t(approx)',key=abs,ascending=False).round(2).to_string())
else:
    n=len(M.o);r=[]
    for c in 'ACDE':
        t=s[c];print(c,'fixed exit  avgR %.3f t %.2f'%(t.R.mean(),t.R.mean()/t.R.std()*len(t)**.5));f=np.minimum(t.f.astype(int)+1,n-2).to_numpy();sD=np.zeros(n);sS=np.zeros(n);sT=np.zeros(n);sD[f]=t.D;sS[f]=t.sl
        X=C1.X;Z=C4.X;tr={'none':(np.full(n,np.nan),)*2,'swH1':(C1.m1(X.sl),C1.m1(X.sh)),'swH4':(C4.m1(Z.sl),C4.m1(Z.sh)),'sarH1':(C1.m1(np.where(X.sardir>0,X.sar,0.)),C1.m1(np.where(X.sardir<0,X.sar,1e9)))}
        eod=np.zeros(n,bool);eod[M.mod>=1410]=True
        for hold,fc in (('day',eod),('multi',C1.fc)):
            for tn,ch,be,w1 in (('none',1.,0,0),('none',2.,0,0),('none',3.,0,0),('none',2.,1.,0),('none',2.,0,.5),('swH1',0,0,0),('swH4',0,0,0),('sarH1',0,0,0),('swH1',0,1.,.5)):
                sT[f]=t.sl*(1.5 if w1 else 0);R_,_=W.group(M.o,M.h,M.l,M.c,C1.night,sD,sS,sT,w1,*tr[tn],np.zeros(n),fc,ch,0,0.,be);q,mr=W.gstat(R_,M)
                r.append((c,hold,tn,ch,be,w1,len(q),q.R.mean(),q.R.mean()/q.R.std()*len(q)**.5,mr.mean(),mr.mean()/mr.std(),((q.x-q.f).median()/60)))
    r=pd.DataFrame(r,columns='s hold trail ch be part n avgR t mR msr hrs'.split())
    for c in 'ACDE':print(r[r.s==c].nlargest(4,'t').round(2).to_string())
    print(r.groupby(['hold','trail','ch','be','part']).t.mean().sort_values(ascending=False).round(2).head(8))

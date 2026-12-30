"""usage: python validate_v2.py DATA_DIR oos|causal|stress|starts|mc 0(edge haircut 0..1)     (frozen spec: A+B+C+D, k=.07, rmax=.014)"""
import sys,os;R,w=sys.argv[1:3]
import engine as E,logic as G,logic_v2 as V,pandas as pd,numpy as np
pd.set_option('display.width',250);M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));SET='ABCD';C3=os.environ.get('CAP')=='3.0';CAP,RM=(.03,.02) if C3 else (.021,.014);K=dict(k=.07,rmax=RM,capR=CAP)
sig=V.signals(M);ts=[sig[c] for c in SET]
if w=='oos':
    for n,t in zip(SET,ts):
        h=t[t.ts>='2026-01-01'];print(n,{k:round(float(v),2) for k,v in E.stat(h).items()},'long',round(h.R[h.D>0].mean(),2),'short',round(h.R[h.D<0].mean(),2))
    print(pd.DataFrame([dict(per=p,**V.run(M,ts,start=a,end=b,**K)[2]) for p,a,b in (('design 24-25',None,'2025-12'),('2026 fresh',"2026-01",None),('34 months',None,None))]).round(4).to_string())
    print(V.run(M,ts,**K)[0].round(4).to_string());print(V.run(M,ts,start='2026-01',**K)[0].round(4).to_string())
if w=='causal':
    bad=0
    for cut in ('2024-07-10','2025-03-12','2025-11-20','2026-05-06'):
        p=V.signals(E.Mkt(E.load(R,'2024-01-01',cut)))
        for c in SET:
            full=sig[c][sig[c].ts<cut];q=['f','x','D','pnl','sl','p'];bad+=len(full)!=len(p[c]) or not np.allclose(full[q],p[c][q])
    u=(M.ts-pd.to_timedelta(G.reset_minute(M.days)[M.dk],unit='m')).to_numpy().astype('datetime64[D]')
    print('causality mismatches',bad,'| trades held across 09:00 JST',sum(int((u[t.f.astype(int)]!=u[t.x.astype(int)]).sum()) for t in ts),'| shortest hold(min) share <1min',round(np.mean(np.concatenate([(t.x-t.f).to_numpy() for t in ts])<1),4))
if w=='stress':
    print(pd.DataFrame([dict(extra_usd=x,per=p,**V.run(M,[t.assign(pnl=t.pnl-x) for t in ts],start=a,**K)[2]) for p,a in (('34m',None),('2026',"2026-01")) for x in (0,.2,.5,1.)]).round(4).to_string())
if w=='starts':
    mo=sorted(set(M.month));a=pd.DataFrame([dict(start=m,**V.run(M,ts,start=m,end=mo[min(i+11,33)],**K)[2]) for i,m in enumerate(mo[:-5])])
    print(a[['start','months','mean','pos','worst_m','worst_day','min_eq','end','peakdd','open_risk','lev']].round(4).to_string())
    print('starts',len(a),'mean>=5%:',(a['mean']>=.05).sum(),'min_eq<.93:',(a.min_eq<.93).sum(),'day<-3.5%:',(a.worst_day<-.035).sum())
if w=='mc':   # resample whole trading weeks (M1 bars + their trades) and replay them through the real account engine
    adj=float(sys.argv[3]);n=1000;rng=np.random.default_rng(7);nd0=60;first=np.searchsorted(M.dk,np.arange(M.nd+1));P=G.pack(ts)
    P=[t[['f','x','D','pnl','sl','p']].to_numpy().copy() for t in ts]
    for t in P: t[:,3]-=adj*(t[:,3]/t[:,4]).mean()*t[:,4]
    td=[M.dk[t[:,0].astype(int)] for t in P];lo_=[np.searchsorted(d,np.arange(M.nd+1)) for d in td];out=[]
    for z in range(n):
        ds=np.concatenate([np.arange(j,j+5) for j in rng.integers(nd0,M.nd-5,50)])          # 250 days
        ln=first[ds+1]-first[ds];off=np.r_[0,np.cumsum(ln)];idx=np.repeat(first[ds]-off[:-1],ln)+np.arange(off[-1])
        T=np.full((4,260,6),1e18)
        for s in range(4):
            r=np.concatenate([np.arange(lo_[s][d],lo_[s][d+1]) for d in ds]);w_=np.repeat(np.arange(250),[lo_[s][d+1]-lo_[s][d] for d in ds]);b=P[s][r].copy()
            sh=(off[:-1]-first[ds])[w_];b[:,0]+=sh;b[:,1]+=sh;T[s,:len(b)]=b
        day=np.repeat(np.arange(250),ln);A=V.account(M.h[idx],M.l[idx],day,day,T,4,.07,RM,.035,.93,1.15,1e7,0,len(idx),CAP)[0]
        e=np.r_[1e7,A[np.linspace(20.83,250,12).round().astype(int)-1,1]];out.append((np.mean(e[1:]/e[:-1]-1),e[-1]/1e7,A[:,3].min()/1e7,A[:,2].min()-1))
    o=np.array(out);print('edge x%.1f | mean month %.1f%% | median %.1f%% | P(12m avg>=5%%) %.0f%% | 12m loss %.0f%% | 5pct end %.3f | min eq %.4f | eq<9.3M %d | worst day %.4f | of %d paths'%(1-adj,100*o[:,0].mean(),100*np.median(o[:,0]),100*(o[:,0]>=.05).mean(),100*(o[:,1]<1).mean(),np.quantile(o[:,1],.05),o[:,2].min(),(o[:,2]<.93).sum(),o[:,3].min(),n))
if w=='excess':   # how much does the result rest on a few months? + entry/exit in-bar SL overshoot check
    m=V.run(M,ts,**K)[0].ret.sort_values();print('mean %.4f | without best 3 months %.4f | worst/best'%(m.mean(),m[:-3].mean()),m.head(3).round(3).to_dict(),m.tail(3).round(3).to_dict())
    a=pd.concat(ts);print('worst single-trade R %.3f'%a.R.min(),'| trades losing >1.15R:',(a.R<-1.15).sum(),'of',len(a))

"""Profits above 10M JPY are withdrawn at month end, losses are never topped up.
usage: python withdraw.py DATA_DIR design SETS | final | mc HAIRCUT"""
import sys;R,w=sys.argv[1:3]
import engine as E,logic as G,logic_v2 as V,pandas as pd,numpy as np
pd.set_option('display.width',250);E0=1e7
def bounds(M):
    m,b=np.unique(M.month,return_index=True);return m,np.append(b,len(M.month))
def path(M,T,ns,k,k2,rmax,cap=.021,dl=.035,floor=.93,i0=0,i1=None,B=None):
    ms,b=B;bal=E0;out=[]
    for i in range(i0,i1 or len(ms)):
        S,lev,n,mr=V.account(M.h,M.l,M.dk,M.dk,T,ns,k,rmax,dl,floor,1.15,E0,b[i],b[i+1],cap,bal,k2)
        q=~np.isnan(S[:,0]);S=S[q];e=S[-1,1];out.append((ms[i],bal/E0,(e-bal)/E0,(e-bal)/bal,S[:,3].min()/E0,S[:,2].min()-1,n,mr/E0));bal=min(e,E0)
    return pd.DataFrame(out,columns=['m','start','ret','ret_bal','min_eq','worst_day','n','open_risk'])
if __name__=='__main__' and w=='design':
    M=E.Mkt(E.load(R,'2024-01-01','2026-01-01'));s=V.signals(M);B=bounds(M);r=[]
    for S_ in sys.argv[3].split(','):
        T=G.pack([s[c] for c in S_])
        for lab,cap,dl,fl in (('70%',.021,.035,.93),('100%',.03,.045,.905)):
            for k in (.03,.05,.07,.1,.14):
                for k2 in (0,.15,.4):
                    for rm in ((.0105,.021) if lab=='70%' else (.03,)):
                        P=[path(M,T,len(S_),k,k2,rm,cap,dl,fl,i,None,B) for i in (0,3,6,9,12)]
                        r.append(dict(lim=lab,set=S_,k=k,k2=k2,rmax=rm,full=P[0].ret.mean(),avg_start=np.mean([p.ret.mean() for p in P]),min_start=min(p.ret.mean() for p in P),pos=(P[0].ret>0).sum(),min_eq=min(p.min_eq.min() for p in P),worst_day=min(p.worst_day.min() for p in P)))
    pd.DataFrame(r).to_pickle(f'{R}/wd_{sys.argv[3].replace(",","_")}.pkl')
SET,KK,K2,RM='ACDE',.07,.15,.0105      # frozen on 2024-25
if __name__=='__main__' and w in('final','mc'):
    M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));s=V.signals(M);t0=[s[c] for c in SET];B=bounds(M)
    f=lambda p:dict(mean=p.ret.mean(),mean_on_bal=p.ret_bal.mean(),med=p.ret.median(),pos=(p.ret>0).sum(),ge5=(p.ret>=.05).sum(),of=len(p),worst_m=p.ret.min(),withdrawn=np.maximum(p.start+p.ret-1,0).sum(),end=min(p.start.iloc[-1]+p.ret.iloc[-1],1),min_eq=p.min_eq.min(),worst_day=p.worst_day.min(),open_risk=p.open_risk.max())
if __name__=='__main__' and w=='final':
    r=[]
    for x in (0,.2,.5):
        T=G.pack([t.assign(pnl=t.pnl-x) for t in t0])
        for l,a,b in (('34m',0,None),('24-25',0,24),('2026 fresh',24,None)):r.append(dict(extra=x,per=l,**f(path(M,T,4,KK,K2,RM,i0=a,i1=b,B=B))))
    print(pd.DataFrame(r).round(4).to_string());T=G.pack(t0);print(path(M,T,4,KK,K2,RM,B=B).round(4).to_string())
    a=pd.DataFrame([dict(start=B[0][i],**f(path(M,T,4,KK,K2,RM,i0=i,i1=min(i+12,34),B=B))) for i in range(29)])
    print(a[['start','of','mean','pos','min_eq','worst_day','withdrawn','end']].round(4).to_string());print('starts>=5%%: %d/29  avg %.4f'%((a['mean']>=.05).sum(),a['mean'].mean()))
if __name__=='__main__' and w=='mc':
    adj=float(sys.argv[3]);P=[]
    for t in t0:
        t=t[['f','x','D','pnl','sl','p']].to_numpy().copy();t[:,3]-=adj*(t[:,3]/t[:,4]).mean()*t[:,4];P.append(t)
    first=np.searchsorted(M.dk,np.arange(M.nd+1));lo=[np.searchsorted(M.dk[t[:,0].astype(int)],np.arange(M.nd+1)) for t in P];g=np.random.default_rng(5);Y=[]
    for y in range(1000):
        bal=E0;wd=0.;rr=[];mn=1.;wdd=0.
        for m in range(12):
            ds=np.concatenate([np.arange(j,j+5) for j in g.integers(60,M.nd-5,5)])[:21];ln=first[ds+1]-first[ds];off=np.r_[0,np.cumsum(ln)]
            idx=np.repeat(first[ds]-off[:-1],ln)+np.arange(off[-1]);T=np.full((4,23,6),1e18);day=np.repeat(np.arange(21),ln)
            for q in range(4):
                n=0
                for i,d in enumerate(ds):
                    for z in range(lo[q][d],lo[q][d+1]):T[q,n]=P[q][z];T[q,n,:2]+=off[i]-first[d];n+=1
            b=V.account(M.h[idx],M.l[idx],day,day,T,4,KK,RM,.035,.93,1.15,E0,0,len(idx),.021,bal,K2)[0]
            e=b[-1,1];rr.append((e-bal)/E0);wd+=max(e-E0,0)/E0;mn=min(mn,b[:,3].min()/E0);wdd=min(wdd,b[:,2].min()-1);bal=min(e,E0)
        Y.append((np.mean(rr),wd,bal/E0,mn,wdd))
    Y=np.array(Y);print('edge x%.2f mean %.3f median %.3f P(12m mean>=5%%) %.2f | withdrawn/yr median %.2f 5pct %.2f | P(end<9.4M) %.2f | min_eq %.4f worst_day %.4f'%(1-adj,Y[:,0].mean(),np.median(Y[:,0]),(Y[:,0]>=.05).mean(),np.median(Y[:,1]),np.quantile(Y[:,1],.05),(Y[:,2]<.94).mean(),Y[:,3].min(),Y[:,4].min()))

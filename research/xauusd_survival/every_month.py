"""Goal: EVERY month >= +4% of month-start balance. Month is closed out on reaching the target.
Profits above 10M withdrawn, losses never topped up.  usage: python every_month.py DATA_DIR design SETS | final | mc HAIRCUT"""
import sys;R,w=sys.argv[1:3]
import engine as E,logic as G,logic_v2 as V,pandas as pd,numpy as np
from withdraw import bounds
pd.set_option('display.width',250);E0=1e7;TG=.04
def path(M,T,ns,k,k2,rm,cap=.021,dl=.035,fl=.93,i0=0,i1=None,B=None,reset=False):
    ms,b=B;bal=E0;out=[]
    for i in range(i0,i1 or len(ms)):
        S,lev,n,mr=V.account(M.h,M.l,M.dk,M.dk,T,ns,k,rm,dl,fl,1.15,E0,b[i],b[i+1],cap,bal,k2,bal*(1+TG),M.o)
        S=S[~np.isnan(S[:,0])];e=S[-1,1];out.append((ms[i],bal/E0,e/bal-1,S[:,3].min()/E0,S[:,2].min()-1,n,mr/E0));bal=E0 if reset else min(e,E0)
    return pd.DataFrame(out,columns=['m','start','ret','min_eq','worst_day','n','open_risk'])
hit=lambda p:(p.ret>=TG-1e-9)
if __name__=='__main__' and w=='design':
    M=E.Mkt(E.load(R,'2024-01-01','2026-01-01'));s=V.signals(M);B=bounds(M);r=[]
    for S_ in sys.argv[3].split(','):
        T=G.pack([s[c] for c in S_])
        for lab,cap,dl,fl in (('70%',.021,.035,.93),('100%',.03,.045,.905)):
            for k in (.07,.1,.14,.2,.3):
                for rm in ((.0105,.021) if lab=='70%' else (.015,.03)):
                    P=[path(M,T,len(S_),k,0.,rm,cap,dl,fl,i,None,B) for i in (0,3,6,9,12)];q=path(M,T,len(S_),k,0.,rm,cap,dl,fl,0,None,B,True)
                    r.append(dict(lim=lab,set=S_,k=k,rmax=rm,hits=hit(P[0]).sum(),hit_avg=np.mean([hit(p).mean() for p in P]),mean=P[0].ret.mean(),hits_if_topped_up=hit(q).sum(),min_eq=min(p.min_eq.min() for p in P),worst_day=min(p.worst_day.min() for p in P),vec=hit(q).to_numpy()))
    pd.DataFrame(r).to_pickle(f'{R}/em_{sys.argv[3].replace(",","_")}.pkl')
SET,KK,RM='ACD',.10,.0105      # frozen on 2024-25 (highest hit rate averaged over start months)
if __name__=='__main__' and w=='final':
    M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));s=V.signals(M);B=bounds(M);r=[]
    for x in (0,.2,.5):
        T=G.pack([s[c].assign(pnl=s[c].pnl-x) for c in SET])
        for l,a,b in (('34m',0,None),('24-25',0,24),('2026 fresh',24,None)):
            p=path(M,T,3,KK,0.,RM,i0=a,i1=b,B=B);c=(p.ret>0);r.append(dict(extra=x,per=l,hit=hit(p).sum(),of=len(p),pos=c.sum(),mean=p.ret.mean(),worst_m=p.ret.min(),min_eq=p.min_eq.min(),worst_day=p.worst_day.min(),open_risk=p.open_risk.max(),withdrawn=np.maximum(p.start*(1+p.ret)-1,0).sum()))
    print(pd.DataFrame(r).round(4).to_string());T=G.pack([s[c] for c in SET]);p=path(M,T,3,KK,0.,RM,B=B);print(p.round(4).to_string())
    h=hit(p).to_numpy();run=best=0
    for z in h: run=run+1 if z else 0;best=max(best,run)
    a=[path(M,T,3,KK,0.,RM,i0=i,B=B,i1=min(i+12,34)) for i in range(29)];print('longest streak',best,'| starts: hit rate min %.2f max %.2f'%(min(hit(q).mean() for q in a),max(hit(q).mean() for q in a)),'all-hit starts',sum(hit(q).all() for q in a),'| min_eq %.4f worst_day %.4f'%(min(q.min_eq.min() for q in a),min(q.worst_day.min() for q in a)))
if __name__=='__main__' and w=='mc':
    adj=float(sys.argv[3]);M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));s=V.signals(M);P=[]
    for c in SET:
        t=s[c][['f','x','D','pnl','sl','p']].to_numpy().copy();t[:,3]-=adj*(t[:,3]/t[:,4]).mean()*t[:,4];P.append(t)
    first=np.searchsorted(M.dk,np.arange(M.nd+1));lo=[np.searchsorted(M.dk[t[:,0].astype(int)],np.arange(M.nd+1)) for t in P];g=np.random.default_rng(11);Y=[]
    for y in range(1000):
        bal=E0;hh=0;mn=1.;wd=0.;f1=0
        for m in range(12):
            ds=np.concatenate([np.arange(j,j+5) for j in g.integers(60,M.nd-5,5)])[:21];ln=first[ds+1]-first[ds];off=np.r_[0,np.cumsum(ln)]
            idx=np.repeat(first[ds]-off[:-1],ln)+np.arange(off[-1]);T=np.full((3,23,6),1e18);day=np.repeat(np.arange(21),ln)
            for q in range(3):
                n=0
                for i,d in enumerate(ds):
                    for z in range(lo[q][d],lo[q][d+1]):T[q,n]=P[q][z];T[q,n,:2]+=off[i]-first[d];n+=1
            b=V.account(M.h[idx],M.l[idx],day,day,T,3,KK,RM,.035,.93,1.15,E0,0,len(idx),.021,bal,0.,bal*(1+TG),M.o[idx])[0]
            e=b[-1,1];z=e/bal-1>=TG-1e-9;hh+=z;f1+=z and m==0;mn=min(mn,b[:,3].min()/E0);wd=min(wd,b[:,2].min()-1);bal=min(e,E0)
        Y.append((hh,mn,wd,f1))
    Y=np.array(Y,float);print('edge x%.2f first-month hit %.2f avg hits/12 %.1f (5-95pct %.0f-%.0f) all 12: %.3f min_eq %.4f worst_day %.4f'%(1-adj,Y[:,3].mean(),Y[:,0].mean(),*np.quantile(Y[:,0],[.05,.95]),(Y[:,0]==12).mean(),Y[:,1].min(),Y[:,2].min()))

"""Every month starts at 10M JPY; monthly return = month P/L / 10M.
usage: python monthly_reset.py DATA_DIR design SET1,SET2 | final | mc HAIRCUT"""
import sys;R,w=sys.argv[1:3]
import engine as E,logic as G,logic_v2 as V,pandas as pd,numpy as np
pd.set_option('display.width',250);E0=1e7
def months(M,T,ns,k,rmax,cap,carry=False,dl=.035,floor=.93):
    """carry=False: reset to 10M every month. carry=True: profits withdrawn, losses carried (real prop account)."""
    ms,b=np.unique(M.month,return_index=True);b=np.append(b,len(M.month));out=[];bal=E0
    for i,m in enumerate(ms):
        S,lev,n,mr=V.account(M.h,M.l,M.dk,M.dk,T,ns,k,rmax,dl,floor,1.15,E0,b[i],b[i+1],cap,bal)
        S=S[~np.isnan(S[:,0])];e=S[-1,1];out.append((m,(e-bal)/E0,S[:,3].min()/E0,S[:,2].min()-1,n,mr/E0,lev));bal=min(e,E0) if carry else E0
    return pd.DataFrame(out,columns=['m','ret','min_eq','worst_day','n','open_risk','lev'])
def summ(a):return dict(mean=a.ret.mean(),med=a.ret.median(),pos=(a.ret>0).sum(),ge5=(a.ret>=.05).sum(),of=len(a),worst_m=a.ret.min(),best_m=a.ret.max(),min_eq=a.min_eq.min(),worst_day=a.worst_day.min(),open_risk=a.open_risk.max(),lev=a.lev.max(),n=a.n.sum())
if __name__=='__main__':
    if w=='design':
        M=E.Mkt(E.load(R,'2024-01-01','2026-01-01'));s=V.signals(M)
        for S_ in sys.argv[3].split(','):
            T=G.pack([s[c] for c in S_]);r=[]
            for k in (.07,.1,.14,.2,.3):
                for rm in (.005,.007,.0085,.0105,.014,.021):
                    a=months(M,T,len(S_),k,rm,.021);c=months(M,T,len(S_),k,rm,.021,True);r.append(dict(set=S_,k=k,rmax=rm,**summ(a),sharpe=a.ret.mean()/a.ret.std(),carry_mean=c.ret.mean(),carry_mineq=c.min_eq.min()))
            r=pd.DataFrame(r);print(r.nlargest(4,'mean').round(4).to_string())
            if S_=='ABCD':print(r.pivot(index='k',columns='rmax',values='mean').round(4).to_string())
    SET,KK,RM,CAP='ACD',.14,.014,.021      # frozen on 2024-25
    if w=='final':
        M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));s=V.signals(M);t0=[s[c] for c in SET];rows=[]
        for x in (0,.2,.5,1.):
            T=G.pack([t.assign(pnl=t.pnl-x) for t in t0])
            for c in (False,True):
                a=months(M,T,3,KK,RM,CAP,c)
                for p,b in (('24-25',a[a.m<'2026']),('2026',a[a.m>='2026']),('34m',a)):rows.append(dict(extra=x,mode='carry-loss' if c else 'reset',per=p,**summ(b)))
                if x==0:
                    if not c:base=a
                    else:base['carry_ret']=a.ret
        print(pd.DataFrame(rows).round(4).to_string());print(base.round(4).to_string())
        r=base.ret.to_numpy();g=np.random.default_rng(1);z=r[g.integers(0,34,(20000,34))].mean(1);print('mean 90%% CI %.3f..%.3f | P(true mean>=5%%) %.2f | without best 3 %.4f'%(*np.quantile(z,[.05,.95]),(z>=.05).mean(),np.sort(r)[:-3].mean()))
        for S2 in ('ACE','ABCD','BCD','ABC'):   # disclosure only, not used for selection
            a=months(M,G.pack([s[c] for c in S2]),len(S2),KK,RM,CAP);print('neighbour',S2,'24-25 %.4f 2026 %.4f 34m %.4f'%(a.ret[:24].mean(),a.ret[24:].mean(),a.ret.mean()))
    if w=='mc':
        adj=float(sys.argv[3]);M=E.Mkt(E.load(R,'2024-01-01','2027-01-01'));s=V.signals(M);P=[]
        for c in SET:
            t=s[c][['f','x','D','pnl','sl','p']].to_numpy().copy();t[:,3]-=adj*(t[:,3]/t[:,4]).mean()*t[:,4];P.append(t)
        first=np.searchsorted(M.dk,np.arange(M.nd+1));lo=[np.searchsorted(M.dk[t[:,0].astype(int)],np.arange(M.nd+1)) for t in P];g=np.random.default_rng(3);Y=[]
        for y in range(700):
            row=[];bal=E0
            for m in range(12):
                ds=np.concatenate([np.arange(j,j+5) for j in g.integers(60,M.nd-5,5)])[:21];ln=first[ds+1]-first[ds];off=np.r_[0,np.cumsum(ln)]
                idx=np.repeat(first[ds]-off[:-1],ln)+np.arange(off[-1]);T=np.full((3,23,6),1e18);day=np.repeat(np.arange(21),ln)
                for q in range(3):
                    n=0
                    for i,d in enumerate(ds):
                        for z in range(lo[q][d],lo[q][d+1]):T[q,n]=P[q][z];T[q,n,:2]+=off[i]-first[d];n+=1
                h,l=M.h[idx],M.l[idx]
                a=V.account(h,l,day,day,T,3,KK,RM,.035,.93,1.15,E0,0,len(idx),CAP,E0)[0]
                b=V.account(h,l,day,day,T,3,KK,RM,.035,.93,1.15,E0,0,len(idx),CAP,bal)[0]
                row.append((a[-1,1]/E0-1,a[:,3].min()/E0,a[:,2].min()-1,(b[-1,1]-bal)/E0,b[:,3].min()/E0));bal=min(b[-1,1],E0)
            Y.append(row+[(bal/E0,)*5])
        Y=np.array(Y);z=Y[:,:12]
        print('edge x%.2f RESET mean %.3f month>=5%% %.2f month>0 %.2f P(12m mean>=5%%) %.2f min_eq %.4f worst_day %.4f || CARRY mean %.3f P(12m mean>=5%%) %.2f min_eq %.4f stuck<9.4M at yr end %.2f'%(1-adj,z[:,:,0].mean(),(z[:,:,0]>=.05).mean(),(z[:,:,0]>0).mean(),(z[:,:,0].mean(1)>=.05).mean(),z[:,:,1].min(),z[:,:,2].min(),z[:,:,3].mean(),(z[:,:,3].mean(1)>=.05).mean(),z[:,:,4].min(),(Y[:,12,0]<.94).mean()))

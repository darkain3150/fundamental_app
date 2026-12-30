"""(1) is 'edges persist inside a period but not across' more than chance?  (2) v8 with a switch-off rule driven by its own paper results.
usage: python regime.py OLD NEW null SEED | nullsum | body | switch | final MID"""
import sys,glob,warnings;warnings.filterwarnings('ignore')
import engine as E,v8,pandas as pd,numpy as np
S8=v8.SETS['v4+HSX']
def wc(Y):
    c=pd.DataFrame(Y).rank().corr().to_numpy();w=[c[i,j] for i in range(6) for j in range(i) if (i<3)==(j<3)];x=[c[i,j] for i in range(6) for j in range(i) if (i<3)!=(j<3)];return np.mean(w),np.mean(x)
def yearly(res):
    d=pd.DataFrame(res);d['id']=d.fam+'|'+d.par.astype(str);return d.set_index('id')[[c for c in d if c[:2]=='R2']]
def paper(b):
    """R of every paper trade per strategy and EXIT month (known at that month's end)"""
    M=b.M;mi=pd.Series(M.month).map({m:i for i,m in enumerate(b.ms)}).to_numpy();n=len(b.ms);s=np.zeros((n,len(b.names)));k=s.copy()
    x=mi[b.L[:,1].astype(int)];r=b.L[:,3]/b.L[:,4];np.add.at(s,(x,b.ls),r);np.add.at(k,(x,b.ls),1.);on=np.array([n_ in S8 for n_ in b.names],float);return s*on,k*on,on
def gate(b,W,mode):
    s,k,on=paper(b);n=len(s);G=np.zeros((n,len(on)))
    for m in range(W,n):
        a,c=s[m-W:m].sum(0),k[m-W:m].sum(0)
        if mode=='book':G[m]=on*(a.sum()>0)
        elif mode=='each':G[m]=on*(a>0)
        else:G[m]=on*((a>0)&(a.sum()>0))
    return G,on
def play(b,G,i0,i1,reset,k=.05):
    import book as B
    M=b.M;bal=1e7;o=[]
    for m in range(i0,i1):
        if reset:bal=1e7
        e,mn,wd,mr,nt,_=B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,G[m],bal,1e7,k,.15,.0105,0.,b.b[m],b.b[m+1],.035,.93,.021,1.15);o.append((b.ms[m],e/bal-1,mn/1e7,wd,nt));bal=min(e,1e7)
    return pd.DataFrame(o,columns=['m','ret','min_eq','wd','n'])
def show(nm,p):print(f"{nm:34s} mean {p.ret.mean():+.4f} t {p.ret.mean()/max(p.ret.std(),1e-9)*len(p)**.5:+.2f} pos {(p.ret>0).sum()} hit4 {(p.ret>=.04).sum()} of {len(p)} worst {p.ret.min():+.4f} min_eq {p.min_eq.min():.4f} worst_day {p.wd.min():.4f} active {(p.n>0).sum()} n/m {p.n.mean():.1f}")
if __name__=='__main__':
    O,N,w=sys.argv[1:4]
    if w=='null':
        import ideas as ID;sd=int(sys.argv[4]);Y=[]
        for p in (O,N):
            s=ID.I(E.Mkt(ID.null(E.load(p+'/norm','2019-01-01','2027-01-01'),sd)))
            for P in ID.PARTS:
                for f in P:f(s)
            Y.append(yearly(s.res))
        Y=Y[0].join(Y[1],how='inner');pd.Series(wc(Y)).to_pickle(f'{N}/norm/null_{sd}.pkl')
    if w=='nullsum':
        z=np.array([pd.read_pickle(f).to_numpy() for f in glob.glob(N+'/norm/null_*.pkl')]);print('null seeds',len(z),'within mean %.3f sd %.3f max %.3f | across mean %.3f sd %.3f | within-across mean %.3f sd %.3f max %.3f'%(z[:,0].mean(),z[:,0].std(ddof=1),z[:,0].max(),z[:,1].mean(),z[:,1].std(ddof=1),(z[:,0]-z[:,1]).mean(),(z[:,0]-z[:,1]).std(ddof=1),(z[:,0]-z[:,1]).max()));print('real: within +0.147 across -0.028 diff 0.175')
    if w=='body':
        f={}
        for p in (O,N):
            d=pd.read_pickle(p+'/m1.pkl');g=d.groupby(d.ts.dt.normalize());o,h,l,c=g.o.first(),g.h.max(),g.l.min(),g.c.last();a=(h-l).rolling(10,min_periods=5).mean().shift();r=c.diff()/a;v=sum(np.sign(c.shift()-c.shift().rolling(k).mean()).fillna(0) for k in (3,5,10,20,50));f[p]=pd.DataFrame(dict(body=(c-o).abs()/(h-l),drift=r,trend_follow=np.sign(v)*(c-o)/a,range_rel=(h-l)/a)).dropna()
        for k in f[O]:x,y=f[O][k],f[N][k];print(k,'19-21 %.3f 24-26 %.3f t %.2f'%(x.mean(),y.mean(),(y.mean()-x.mean())/(x.var()/len(x)+y.var()/len(y))**.5))
    if w=='switch':
        for p,st in ((O,'2019-01-01'),(N,'2024-01-01')):
            b=v8.make(p,start=st);n=len(b.ms);_,_,on=paper(b);A=np.tile(on,(n,1));show(st[:4]+' always on (from month 13)',play(b,A,12,n,True))
            for W in (3,6,12):
                for mode in ('book','each','both'):show(f'{st[:4]} window {W} {mode}',play(b,gate(b,W,mode)[0],12,n,True))
    W,MODE=6,'both'                              # frozen on 2019-21 and 2024-26, before any 2022-23 result was seen
    if w=='final':
        import os
        Mi=sys.argv[4];os.makedirs(Mi+'/all',exist_ok=True);pd.concat([pd.read_pickle(x+'/m1.pkl') for x in (O,Mi,N)],ignore_index=True).to_pickle(Mi+'/all/m1.pkl')
        b=v8.make(Mi+'/all',start='2019-01-01');n=len(b.ms);G,on=gate(b,W,MODE);A=np.tile(on,(n,1));ix=lambda y:list(b.ms).index(y+'-01')
        yr=b.M.ts.dt.year.to_numpy();r=[]
        for nm,a,c in (('2022-23 HOLDOUT',ix('2022'),ix('2024')),('2022',ix('2022'),ix('2023')),('2023',ix('2023'),ix('2024')),('2024-26',ix('2024'),n),('2019-07..2026-10',6,n)):
            for t,H in (('always',A),('switch',G)):show(nm+' '+t,play(b,H,a,c,True))
        for t,H in (('always',A),('switch',G)):
            show('CONTINUOUS 2019-07.. '+t,play(b,H,6,n,False));q=play(b,H,ix('2022'),n,False);show('CONTINUOUS 2022-01.. '+t,q);show('CONTINUOUS 2022-23 '+t,play(b,H,ix('2022'),ix('2024'),False))
        print('active strategies per month',{m:int(g.sum()) for m,g in zip(b.ms,G)})
        q=play(b,G,6,n,True);print('switch by month',q.set_index('m').ret.round(3).to_dict())
        for nm,a,c in (('2022-23',ix('2022'),ix('2024')),('2024-26',ix('2024'),n)):
            for t,H in (('always',A),('switch',G)):     # executed-trade statistics
                import book as B
                M=b.M;b.log=np.zeros((len(b.L),2))
                for m in range(a,c):B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,H[m],1e7,1e7,.05,.15,.0105,0.,b.b[m],b.b[m+1],.035,.93,.021,1.15,b.log)
                s=b.trades(c-a);print(nm,t,'win %.1f pips %.1f per month %.1f'%(s['win%'],s.avg_pips,s['trades/month']))
        for i,s in enumerate(b.names):
            L=b.L[b.ls==i];z=L[:,3]/L[:,4];y=yr[L[:,0].astype(int)];print(s,{int(u):round(z[y==u].mean(),3) for u in np.unique(y)})

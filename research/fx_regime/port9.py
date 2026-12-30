"""All logics as candidates, many ways of combining. Units: daily P&L scaled to 1 sd a day. With 1 sd = 1% of equity the minimum line is: every month >= 4, worst day > -3.3, never below -6.8 within a month."""
import sys;from r3 import *
from constitution import enforce_portfolio
DM=ddow<5;MOD=lv.mon[D0][DM];WKD=np.unique(lv.wkid[D0][DM],return_inverse=True)[1]
NM='sets of 1-3, every combination|sets grown to 12|rotate to recent winners|rotate to recent losers|drop a logic under its own average|minimum variance|one budget per theme|switch by market state|start others only when the first is losing|weekday specialists|equal, all'.split('|')
@njit(cache=True)
def sets(MM,C,hid):
    "exhaustive best sets of 1,2,3 by worst month / sd, month `hid` not looked at (0 = none). returns the best 60"
    n=len(C);K=60;bs=np.full(K,-1e9);bi=np.full((K,3),-1);T=np.zeros(9)
    for i in range(n):
        for j in range(i,n):
            for k in range(j,n):
                if j==i and k!=j:continue
                if k==j and j!=i:pass
                a=2. if (k==j and j!=i) else 1.
                v=C[i,i]
                if j!=i:v+=C[j,j]+2*C[i,j]
                if k!=j:v+=C[k,k]+2*C[i,k]+2*C[j,k]
                s=v**.5;m=1e9
                for z in range(9):
                    if z+1==hid:continue
                    x=MM[z,i]
                    if j!=i:x+=MM[z,j]
                    if k!=j:x+=MM[z,k]
                    if x/s<m:m=x/s
                w=bs.argmin()
                if m>bs[w]:bs[w]=m;bi[w,0]=i;bi[w,1]=j if j!=i else -1;bi[w,2]=k if k!=j else -1
    o=np.argsort(-bs);return bs[o],bi[o]
def grow(P,MM,sel,hid,mx=12):
    keep=np.array([z for z in range(9) if z+1!=hid]);f=lambda s:(MM[keep][:,s].sum(1)/P[:,s].sum(1).std()).min();best=f(sel)
    while len(sel)<mx:
        S0=P[:,sel].sum(1);M0=MM[keep][:,sel].sum(1);sd_=np.sqrt(S0.var()+P.var(0)+2*((S0-S0.mean())@(P-P.mean(0)))/len(P));v=((M0[:,None]+MM[keep])/sd_).min(0);v[sel]=-99;i=v.argmax()
        if v[i]<=best+.02:break
        best=v[i];sel=sel+[int(i)]
    return sel,best
def line(r):
    r=r/(r.std()+1e-12);m=np.array([r[MOD==k].sum() for k in range(1,10)]);lo=min(np.cumsum(r[MOD==k]).min() for k in range(1,10));return m,r.min(),lo
def causal(P,rule):
    "weights for day t from data up to t-1"
    n=P.shape[1];W=np.zeros_like(P)
    cs=np.vstack([np.zeros(n),np.cumsum(P,0)])
    for t in range(20,len(P)):
        if rule in(2,3):
            if t%5==0 or t==20:x=cs[t]-cs[t-20];o=np.argsort(-x if rule==2 else x)[:12];w=np.zeros(n);w[o]=1
        elif rule==4:e=cs[max(0,t-20):t+1];w=(e[-1]>e.mean(0))*1.
        elif rule==5:
            if t%5==0 or t==20:
                X=P[max(0,t-60):t];C=np.cov(X.T)*.3+.7*np.eye(n)*X.var();w=np.clip(np.linalg.solve(C,np.ones(n)),0,None)
        elif rule==9:
            k=np.arange(t)[np.arange(t)%5==t%5][-8:];x=P[k].sum(0);w=np.zeros(n);w[np.argsort(-x)[:12]]=1
        W[t]=w/(w.sum()+1e-9)
    return (W*P).sum(1)
def hidden(P,kind):
    "choices repeated without the judged month"
    MM=np.array([P[MOD==k].sum(0) for k in range(1,10)]);r=np.zeros(len(P))
    for m in range(1,10):
        te=MOD==m;tr=~te;X=P[tr]
        if kind in(0,1):
            b,ix=sets(MM,np.cov(X.T),m);s=[int(i) for i in ix[0] if i>=0]
            if kind==1:s=grow(X,MM,s,m)[0]
            r[te]=P[te][:,s].sum(1)/X[:,s].sum(1).std()
        elif kind==6:
            from scipy.cluster.hierarchy import linkage,fcluster
            from scipy.spatial.distance import squareform
            D=np.sqrt(np.clip((1-np.corrcoef(X.T))/2,0,1));np.fill_diagonal(D,0);g=fcluster(linkage(squareform(D,checks=False),'average'),25,'maxclust');mu=X.mean(0);s=[np.flatnonzero(g==a)[mu[g==a].argmax()] for a in np.unique(g)];s=[i for i in s if mu[i]>0];r[te]=P[te][:,s].sum(1)/X[:,s].sum(1).std()
        elif kind==7:
            for q in(0,1):
                a=(STATE==q);x=P[tr&a];s=np.argsort(-x.mean(0)/(x.std(0)+1e-9))[:12];k=te&a;r[k]=P[k][:,s].sum(1)/x[:,s].sum(1).std()
        elif kind==8:
            t_=X.mean(0)/X.std(0);a=int(t_.argmax());z=np.zeros(len(P))
            for d in range(5,len(P)):z[d]=P[d-5:d,a].sum()<0
            x=P[tr&(z>0)];s=np.argsort(-x.mean(0))[:8];r[te]=P[te,a]+z[te]*P[te][:,s].sum(1)/x[:,s].sum(1).std()
    return r
v1=pd.Series(np.nanmean(AT5[D0]/M.o[D0],1)[DM]);STATE=(v1>v1.rolling(40,min_periods=5).median()).to_numpy().astype(int)
def go(P,tag,names=None):
    MM=np.array([P[MOD==k].sum(0) for k in range(1,10)]);b,ix=sets(MM,np.cov(P.T),0);bs=[(grow(P,MM,[int(i) for i in a if i>=0],0)) for a in ix[:15]];s,v=max(bs,key=lambda x:x[1]);m,wd,lo=line(P[:,s].sum(1));o=[f'{tag} seen data: best 1-3 set worst month {b[0]:+.2f}; grown to {len(s)}: worst month {v:+.2f}, worst day {wd:.1f}, lowest {lo:.1f}, months {np.round(m,1).tolist()}']
    if names is not None:o+=['   chosen: '+' / '.join(names[s])]
    R={}
    for k in range(11):
        r=P.mean(1) if k==10 else causal(P,k) if k in(2,3,4,5,9) else hidden(P,k);m,wd,lo=line(r);R[NM[k]]=(round(r.mean()/(r.std()+1e-9)*15.9,2),int((m>=4).sum()));
        if names is not None:o.append(f'   {NM[k]:46s} hidden: Sharpe {R[NM[k]][0]:+.2f} months>=4: {R[NM[k]][1]} worst day {wd:.1f} low {lo:.1f} {np.round(m,1).tolist()}')
    print('\n'.join(o),flush=True);return R
def mat_(s):
    from port6 import mat
    return mat(coins(200,s))[1]
if __name__=='__main__':
    if sys.argv[1]=='real':
        nm,P=pd.read_pickle(S+'/port6.pkl');enforce_portfolio(P.shape[1],197,NM,True);pd.to_pickle(go(P,'REAL',nm),S+'/p9_real.pkl')
    else:
        for s in map(int,sys.argv[2:]):P=mat_(s);pd.to_pickle(go(P,f'COIN{s}'),f'{S}/p9_c{s}.pkl')

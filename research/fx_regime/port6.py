"""Portfolio of independent logics. Weights come only from months other than the judged one. Schemes compared with the same schemes on coin-flip logics."""
import sys;from r3 import *
def mat(B):
    B=[b for b in B if len(b.q)>40];P=np.array([np.zeros(ND)+b.P for b in B]).T[ddow<5];return B,P/(P.std(0)+1e-9)
MOD=lv.mon[D0][ddow<5]
def schemes(P):
    n=P.shape[1];out={}
    for nm in('equal','cluster','positive','kelly','kelly top20'):
        r=np.zeros(len(P));W={}
        for m in range(1,10):
            te=MOD==m;i=np.flatnonzero(te);tr=np.ones(len(P),bool);tr[max(0,i[0]-8):i[-1]+9]=False;X=P[tr];mu=X.mean(0);C=np.cov(X.T);C=.5*C+.5*np.diag(np.diag(C))
            if nm=='equal':w=np.ones(n)
            elif nm=='cluster':
                from scipy.cluster.hierarchy import linkage,fcluster
                from scipy.spatial.distance import squareform
                k=np.corrcoef(X.T);D=np.sqrt(np.clip((1-k)/2,0,1));np.fill_diagonal(D,0);g=fcluster(linkage(squareform(D,checks=False),'average'),12,'maxclust');w=np.array([1/(g==a).sum() for a in g])
            elif nm=='positive':w=np.clip(mu*np.sqrt(len(X))-.5,0,None)
            else:
                k=np.argsort(-mu)[:20] if 'top' in nm else np.arange(n);w=np.zeros(n);x=np.zeros(len(k));Ck=C[np.ix_(k,k)];L=np.linalg.eigvalsh(Ck)[-1]
                for _ in range(300):x=np.clip(x-(Ck@x-(mu[k]-.03))/L,0,None)
                w[k]=x
            if w.sum()==0:continue
            w=w/((X@w).std()+1e-9);r[te]=P[te]@w;W[m]=w
        out[nm]=(r,W)
    return out
def summ(r):m=np.array([r[MOD==k].sum() for k in range(1,10)]);return r.mean()/(r.std()+1e-9)*252**.5,m
if __name__=='__main__':
    if sys.argv[1]=='real':
        import r6,r4 as R4,r1;R=bigpool()+r1.B+r6.B0+r6.B;B,P=mat(R);print('logics',len(B),'mean correlation %.3f'%np.corrcoef(P.T)[np.triu_indices(len(B),1)].mean())
        for n,(r,W) in schemes(P).items():s,m=summ(r);print(f'{n:12s} yearly Sharpe {s:+.2f} months (in daily-sd units)',np.round(m,1),'positive',(m>0).sum())
        pd.to_pickle((np.array([b.name for b in B]),P),S+'/port6.pkl')
    else:
        a={}
        for sd_ in map(int,sys.argv[2:]):
            for n,(r,W) in schemes(mat(coins(170,sd_))[1]).items():a.setdefault(n,[]).append(round(summ(r)[0],2))
        print('COIN',a)

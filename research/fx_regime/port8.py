"""Netted portfolio at CURRENCY level: wishes of all logics -> 8 currency holdings -> the cheapest tree of 7 pairs. Trade only when a holding is off by more than the band. Hidden-month weights."""
import sys;from port7 import *
cb=(M.sp/2+M.sl)/np.median(M.c,0)
def tree():
    par=list(range(8));T=[]
    def f(x):
        while par[x]!=x:x=par[x]
        return x
    for p in np.argsort(cb):
        a,b=f(B1[p]),f(B2[p])
        if a!=b:par[a]=b;T.append(p)
    return np.array(T)
TR=tree();Ainv=np.linalg.pinv(np.array([(np.arange(8)==B1[p])*1.-(np.arange(8)==B2[p]) for p in TR]).T)
lo_8=cur(np.log(np.vstack([M.o,M.c[-1:]])));dL=np.diff(lo_8,axis=0);vc=dL.std(0)*272**.5
def expo(b):
    x=posn(b)*M.o;e=np.zeros((N,8))
    for p in range(28):e[:,B1[p]]+=x[:,p];e[:,B2[p]]-=x[:,p]
    return e
@njit(cache=True)
def hold(E,bw,bad):
    y=np.zeros(E.shape[1]);Y=np.zeros(E.shape)
    for t in range(len(E)):
        if not bad[t]:
            m=0.
            for k in range(8):m=max(m,abs(E[t,k]-y[k])/bw[k])
            if m>1:y[:]=E[t]
        Y[t]=y
    return Y
def res(E,band):
    Y=hold(E,np.maximum(band,1e-12)/vc,np.asarray(M.bad)) if band>0 else E;n=Y@Ainv.T;c=np.abs(np.diff(n,axis=0,prepend=np.zeros((1,7))))@cb[TR];s=np.abs(n).sum(1)*NTc*.04/365;g=(Y*dL).sum(1);return day_(g),day_(c),day_(s),Y,n
def weights(G,thr=.8):
    n=G.shape[1];W=np.zeros((10,n))
    for m in range(1,10):
        i=np.flatnonzero(MOD==m);tr=np.ones(len(MOD),bool);tr[max(0,i[0]-9):i[-1]+10]=False;X=G[tr];t=X.mean(0)/(X.std(0)+1e-9)*len(X)**.5;w=np.clip(t-thr,0,None);W[m]=w/(np.sqrt(w@np.corrcoef(X.T)@w)+1e-9)
    return W
def go(B,tag):
    B=[b for b in B if len(b.q)>40];E=[];G=[]
    for b in B:e=expo(b);g=day_((e*dL).sum(1));k=1/(g.std()+1e-12);E.append((e*k).astype(np.float32));G.append(g*k)
    G=np.array(G).T;out=[]
    for thr in(.8,1.5):
        W=weights(G,thr);X=np.zeros((N,8))
        for j in range(len(B)):X+=E[j]*W[lv.mon,j][:,None]
        for f in(0,.5,1.,2.):
            g,c,s,Y,n=res(X,f*np.abs(X*vc).max(1).mean());r=g-c-s;out.append((thr,f,round(sh_(g),2),round(sh_(r),2),round(sh_(g-c),2),np.round([r[MOD==k].sum()/r.std() for k in range(1,10)],1).tolist()))
    print(tag,len(B));[print('  thr %.1f band %.1f gross %+.2f net %+.2f net w/o swap %+.2f'%o[:5],o[5]) for o in out];return out
if __name__=='__main__':
    if sys.argv[1]=='real':import r1,r6;print('tree',[PAIRS[p] for p in TR],(cb[TR]*2e4).round(1));go(bigpool()+r1.B+r6.B0+r6.B,'REAL')
    else:
        for s in map(int,sys.argv[2:]):go(coins(190,s),f'COIN{s}')

"""Name-free gate: trade only the unwind of a currency that was in a persistent one-way move. Then combine improvements and judge the SELECTION PROCEDURE on months it did not see."""
import itertools,sys;from abl import *;from concurrent.futures import ProcessPoolExecutor
C_=None;K=None
def gates(M,F,E,X):
    v=cur(np.log(M.H['c']));r=np.diff(v,axis=0,prepend=v[:1]);I,k=index(M.HT);n=len(v);dv=I.diff()
    V=lambda x:np.nan_to_num(x.to_numpy()[k]) ;vol=dv.rolling(60).std()
    z20=V((I-I.shift(20))/(vol*20**.5));z60=V((I-I.shift(60))/(vol*60**.5));eff=V((I-I.shift(20)).abs()/dv.abs().rolling(20).sum());pos=V((I-I.rolling(120).min())/(I.rolling(120).max()-I.rolling(120).min()))
    vr=V(((I.diff(5)).rolling(60).var()/(5*dv.rolling(60).var())));lv=V(vol);lv=lv/np.median(lv,axis=1,keepdims=True)
    # stretched leg of each pair = leg with larger |z20|
    a,b=np.abs(z20[:,B1]),np.abs(z20[:,B2]);lead=np.where(a>=b,B1,B2);g=lambda x:np.take_along_axis(x,lead,1);sg=np.sign(g(z20))
    same=g(z60)*sg;ext=np.where(sg>0,g(pos),1-g(pos))
    return dict(none=np.ones((n,28),bool),leg_z=np.maximum(a,b)>1.2,eff=g(eff)>.3,z60_same=same>.3,extreme=ext>.85,vr=g(vr)>1.,vol=g(lv)>1.1,ext_vol=(ext>.8)&(g(lv)>1.)),lead
def init():
    global C_,K
    if C_ is None:C_=ctx();K=gates(*C_)
def one(a):
    init();M,F,E,X=C_;t,cp,disp,hrs,hold,N,risk,gt,only,sh=a;d,s,z=sig2(M,F,E,X,t,cp,disp,9.,hrs);d=np.where(K[0][gt],d,0)
    if sh:d,s,z=[np.roll(x,120*sh,0) for x in(d,s,z)]
    m,l=run(M,[(d,s,z)],[[.75,1.5,.5,N,0,0,0,hold,1.,12]],k=risk*4.76,rmax=risk,only={'nonJPY':~J,'JPY':J}.get(only));p=(l[:,2]%28).astype(int);x=l[:,4]/M.pip[p];w,u=x[x>0],x[x<=0]
    return (*a,*m.ret,w.mean() if len(w) else 0,u.mean() if len(u) else 0,100*len(w)/max(1,len(x)),len(x)/9,m.wd.min(),m.min_eq.min(),m.risk.max(),J[p].mean() if len(p) else 0)
COL=['thr','cp','disp','hrs','hold','N','risk','gate','only','sh',*range(1,10),'W','L','win','n','wd','min_eq','rk','shareJ'];mc=list(range(1,10))
def table_(jobs):
    with ProcessPoolExecutor(4) as e:d=pd.DataFrame(list(e.map(one,jobs,chunksize=8)),columns=COL)
    d['mean']=d[mc].mean(axis=1);d['h4']=(d[mc]>=.04).sum(axis=1);return d
if __name__=='__main__':
    w=sys.argv[1]
    if w=='gate':
        G=['none','leg_z','eff','z60_same','extreme','vr','vol','ext_vol'];d=table_([(t,c,1.,'noNY',120,1,.01,g,o,0) for g in G for t in(1.4,1.6,1.8,2.) for c in(.3,.5,.7) for o in('all','nonJPY','JPY')]);x=d.groupby(['gate','only'])[['mean','h4','W','L','win','n','shareJ',*mc]].mean();x[['mean',*mc]]*=100;print(x.loc[G].round(1).to_string())
    if w=='sel':
        d=table_([(t,c,dp,h,ho,N,r,g,'all',0) for t in(1.4,1.6,1.8,2.) for c in(.3,.5,.8,1.1) for dp in(9.,1.1,.9,.7) for h in('all','noNY') for ho in(72,120) for N in(1,3) for r in(.0063,.01) for g in('none','ext_vol','vr')]);d.to_pickle(S+'/sel.pkl')
        for nm,g in[('old choices only',d[(d.disp==9)&(d.hrs=='all')&(d.hold==72)&(d.N==3)&(d.risk==.0063)&(d.gate=='none')]),('all new choices',d),('no gate',d[d.gate=='none']),('gate ext_vol',d[d.gate=='ext_vol']),('gate vr',d[d.gate=='vr'])]:
            A=g[g.n>=5][mc].to_numpy();lo=[A[np.argsort(-np.delete(A,i,1).mean(1))[:10],i].mean() for i in range(9)];wf=[A[np.argsort(-A[:,:i].mean(1))[:10],i].mean() for i in range(3,9)];print(f'{nm:18s} n {len(A)} family mean {A.mean():+.2%} max {A.mean(1).max():+.2%} | unseen month (top10) {np.mean(lo):+.2%}',np.round(100*np.array(lo),1),f'| walk-forward Apr-Sep {np.mean(wf):+.2%}',np.round(100*np.array(wf),1),'max h4',int(g.h4.max()))
        for c in('thr','cp','disp','hrs','hold','N','risk','gate'):print(c,d.groupby(c)[['mean','h4']].mean().mul([100,1]).round(2).T.to_dict())

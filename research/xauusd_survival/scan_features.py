import sys,warnings;warnings.filterwarnings('ignore');R,job=sys.argv[1],int(sys.argv[2])
import engine as E,features as F,pandas as pd,numpy as np
d0=E.load(R,'2024-01-01','2026-01-01')
def null(d,seed):
    """same volatility/volume path, direction destroyed: flip sign of each 4h block of log moves"""
    d=d.copy();lc=np.log(d.c.to_numpy());lo=np.log(d.o.to_numpy());g=(d.ts.dt.normalize().factorize()[0]*6+d.ts.dt.hour//4).to_numpy()
    s=np.random.default_rng(seed).choice([-1,1],g.max()+1)[g];pc=np.r_[lo[0],lc[:-1]];ret=(lc-pc)*s;nc=lo[0]+np.cumsum(ret);np_=nc-ret
    H=np.log(d.h.to_numpy())-pc;L=np.log(d.l.to_numpy())-pc;O=lo-pc
    d['o']=np.exp(np_+O*s);d['c']=np.exp(nc);d['h']=np.exp(np_+np.where(s>0,H,-L));d['l']=np.exp(np_+np.where(s>0,L,-H));return d
def scan(d,tf):
    M=E.Mkt(d);b=F.frame(M,tf);c=b.c;tr=(b.er>b.er.rolling(500,min_periods=100).median());mc=pd.factorize(b.index.strftime('%Y-%m'))[0];hc=np.minimum(mc//6,3);out=[]
    def ic(x,y,m):
        k=(m&x.notna()&y.notna()).to_numpy();a=x[k].rank();q=y[k].rank();z=((a-a.mean())/a.std()*(q-q.mean())/q.std()).to_numpy();g=mc[k]
        s=np.bincount(g,z,24);n=np.bincount(g,minlength=24);i=z.mean();e=s-n*i;hs=np.bincount(hc[k],z,4)
        return i,i*len(z)/np.sqrt((e**2).sum()),int((np.sign(hs)==np.sign(i)).sum())
    allm=c>0
    for k in {15:(4,16,92),60:(1,4,23),240:(1,6,18)}[tf]:
        y=((c.shift(-k)-c)/b.atr).clip(-15,15);y=y-y.mean()
        for f in F.DIR:
            for rn,m in (('all',allm),('trend',tr),('range',~tr)):out.append((tf,k*tf/60,f,rn,*ic(b[f].astype(float),y,m)))
        for f in F.REG:
            for dn,s in (('xMom',np.sign(b.mom)),('xEdge',np.sign(b.pos))):out.append((tf,k*tf/60,f+dn,'all',*ic(b[f],y*s,allm)))
    return pd.DataFrame(out,columns='tf hours feat regime ic t halves'.split())
if job==0: pd.concat([scan(d0,t) for t in (15,60,240)]).to_pickle(R+'/ic_real.pkl')
else:
    for z in range(3): 
        n=null(d0,job*10+z);pd.concat([scan(n,t) for t in (15,60,240)]).to_pickle(f'{R}/ic_null{job}{z}.pkl')

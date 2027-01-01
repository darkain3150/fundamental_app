"""採点(固定)。売買の手順どおりに動かし、費用後の損益を出す。中身を変えたら LOCK.json と違い、ループは動かない。決めごとは README.md"""
import os,sys,json,hashlib,numpy as np
from numba import njit
H=os.path.dirname(os.path.abspath(__file__));W=os.environ['XAU_WORK']+'/loop/';COST=.0086;YR=252**.5;BAND=.25
@njit(cache=True)
def sim(sig,t2,k2,c1,c2,c3,qt,stex,side,hold,tr,sl,tp,be,x,N,st,b,dO,fin,di,y,cnt,out,wr):
    """持ち高は side/値幅。判定は30分の終値、約定は次の足の始値。y: 日ごとの費用後、cnt: 期間ごとの入った回数"""
    n=len(x);p=0.;q=0.;e=pk=u=0.;a=0;last=-10**9
    for i in range(n):
        if i and b[i]!=b[i-1]: p=0.;q=0.;last=-10**9                       # 期間の境目で閉じる(費用は前の足で払った扱いにしない)
        if p!=0:
            a+=1;v=x[i]*side
            if v>pk: pk=v
            if a>=hold or (tr>0 and pk-v>=tr*u) or (sl>0 and e-v>=sl*u) or (tp>0 and v-e>=tp*u) or (be>0 and pk-e>=be*u and v<=e) or qt[i] or (stex and not c1[i]): p=0.
        if p==0 and sig[i] and not st[i] and N[i]>0 and c1[i] and c2[i] and c3[i] and (k2==0 or i-last<=k2): u=N[i];p=side/u;e=pk=x[i]*side;a=0;cnt[b[i]]+=1
        if t2[i]: last=i                                                   # 先の出来事は、きっかけより前の節目だけ
        d=di[i];c=COST*N[i]*abs(p-q) if p!=q else 0.
        if p!=0: y[d]+=p*dO[i]-(p*fin[i] if p>0 else 0.)
        y[d]-=c;q=p
        if wr: out[i]=p
@njit(cache=True)
def pay(w,N,b,dO,fin,di,y):
    q=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: q=0.
        p=w[i];y[di[i]]+=p*dO[i]-(p*fin[i] if p>0 else 0.)-(COST*N[i]*abs(p-q) if p!=q else 0.);q=p
@njit(cache=True)
def band(w,N,st,b,m):
    o=np.zeros(len(w));p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        if N[i]>0 and not st[i]:
            h=m/N[i]
            if p<w[i]-h: p=w[i]-h
            elif p>w[i]+h: p=w[i]+h
        o[i]=p
    return o
class Side:
    """片側の期間。flip: 力のない世界の種(日ごとの向きを入れ替える)"""
    def __init__(s,path):
        Z=np.load(path);[setattr(s,k,Z[k]) for k in Z.files];L=len(s.x);un=lambda a:np.unpackbits(a,axis=1,count=L).astype(bool);s.T,s.F,s.Q=un(s.T),un(s.F),un(s.Q);s.N=np.nan_to_num(s.N);s.nb=int(s.b.max())+1;ud,s.di=np.unique(s.day,return_inverse=True);s.nd=len(ud);s.wk=(ud+3)%7<5;s.db=np.zeros(s.nd,int);s.db[s.di]=s.b
        same=np.r_[s.b[1:]==s.b[:-1],False];s.dO=np.where(same,np.r_[s.O[1:],0.]-s.O,0.);s.fin=np.where(same,np.r_[s.cf[1:],0.]-s.cf,0.);s.off=np.zeros(L,bool);s.on=np.ones(L,bool);s.P=[s.wk&(s.db==i) for i in range(s.nb)];s.r0=s.dO;s.w_=np.zeros(L);s.world(0)
    def world(s,f,late=False):
        r=s.late if late else s.r0
        if f:
            ok=s.N>0;m=np.array([(r[ok&(s.b==i)]/s.N[ok&(s.b==i)]).mean() for i in range(s.nb)]);r=(r-m[s.b]*s.N)*np.random.default_rng(f).choice([-1.,1.],s.nd)[s.di]
        s.dO=np.ascontiguousarray(r,dtype=float);s.c=s.net(s.c2);s.h=s.net(np.where(s.N>0,1/np.where(s.N>0,s.N,1),0.))
        X=np.c_[np.ones(s.wk.sum()),s.c[s.wk],s.h[s.wk]];s.pin=np.linalg.pinv(X)
    def net(s,w): y=np.zeros(s.nd);pay(w,s.N,s.b,s.dO,s.fin,s.di,y);return y
    def run(s,g,pos=False):
        y=np.zeros(s.nd);n=np.zeros(s.nb,np.int64);c=[s.F[i] if i>=0 else s.on for i in g['c']]+[s.on]*(3-len(g['c']));e=g['e'];qt=s.Q[2*e[0]+(g['s']<0)] if e[0]>=0 else s.off
        sim(s.T[g['t']],s.T[g['t2']] if g['k2'] else s.off,g['k2'],*c[:3],qt,bool(e[6]) and len(g['c'])>0,float(g['s']),e[1],*map(float,e[2:6]),s.x,s.N,s.st,s.b,s.dO,s.fin,s.di,y,n,s.w_,pos);return y,n
    def beta(s,y): return s.pin[1:]@y[s.wk]
    def resid(s,y,be): return y-be[0]*s.c-be[1]*s.h
    def parts(s,y): return np.array([y[p].mean()/(y[p].std()+1e-12)*YR for p in s.P])
    def whole(s,y): v=y[s.wk];return float(v.mean()/(v.std()+1e-12)*YR)
    def gain(s,y,sd):
        """候補2に、半分の揺れで足した差。sd: 選んだ側での (候補2, 組) の揺れ"""
        return s.whole(s.c/sd[0]+.5*y/sd[1])-s.whole(s.c)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for a in iter(lambda:f.read(1<<20),b''): h.update(a)
    return h.hexdigest()
FILES=[H+'/engine.py',H+'/gate.py',W+'A.npz',W+'B.npz',W+'C.npz']
def lock(make=False):
    p=H+'/LOCK.json';n={os.path.basename(f):sha(f) for f in FILES}
    if make: json.dump(n,open(p,'w'),indent=1)
    o=json.load(open(p))
    if o!=n: sys.exit('採点かデータが LOCK と違う: '+', '.join(k for k in n if o.get(k)!=n[k]))

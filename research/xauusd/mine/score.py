"""採点(固定)。売買の手順どおりに動かした費用後の損益を、3つの期間の一番悪い値で採点する。探す側はこの結果だけを見る。
形 = (きっかけ, 場面1, 場面2, 向き, 持つ長さ, 追う損切り, 損切り, 場面が消えたら閉じる)。大きさは建てた日の値幅で割る。"""
import numpy as np
from numba import njit
HOLD=(4,8,16,46,138,230,460);TR=(0.,.5,1.,2.);SL=(0.,.5,1.,2.)
@njit(cache=True)
def walk(sig,keep,side,hold,tr,sl,x,N,st,b,out):
    """持ち高(side/値幅)を out に書く。戻り: 入った数, 閉じた数, 最長の節目"""
    n=len(x);p=0.;e=pk=u=0.;a=0;k=c=mx=0
    for i in range(n):
        if i and b[i]!=b[i-1] and p!=0: p=0.;c+=1                                  # 期間の境目では閉じる
        if p!=0:
            a+=1;v=x[i]*side
            if v>pk: pk=v
            if a>=hold or (tr>0 and pk-v>=tr*u) or (sl>0 and e-v>=sl*u) or not keep[i]: p=0.;c+=1;mx=max(mx,a)
        if p==0 and sig[i] and not st[i] and N[i]>0: u=N[i];p=side/u;e=pk=x[i]*side;a=0;k+=1
        out[i]=p
    if p!=0: c+=1
    return k,c,mx
@njit(cache=True)
def daily(w,dO,fin,N,sc,b,mu,di,nd,cost):
    """日ごとの損益。mu: その期間の上げ下げの分(0なら引かない)"""
    y=np.zeros(nd);p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        t=w[i];q=(.0053*N[i] if sc[i] else cost)*abs(t-p) if t!=p else 0.
        y[di[i]]+=t*(dO[i]-mu[b[i]]*N[i] if N[i]>0 else 0.)-max(t,0.)*fin[i]-q;p=t
    return y
class Box:
    def __init__(s,path,world=0):
        Z=np.load(path);[setattr(s,k,Z[k]) for k in Z.files];s.N=np.nan_to_num(s.N);n=len(s.O);s.nb=int(s.b.max())+1;same=np.r_[s.b[1:]==s.b[:-1],False];s.dO=np.where(same,np.r_[s.O[1:],0.]-s.O,0.);s.fin=np.where(same,np.r_[s.cf[1:],0.]-s.cf,0.)
        ok=s.N>0;s.mu=np.array([np.mean(s.dO[ok&(s.b==i)]/s.N[ok&(s.b==i)]) for i in range(s.nb)]);ud,s.di=np.unique(s.day,return_inverse=True);s.nd=len(ud);s.db=np.zeros(s.nd,int);s.db[s.di]=s.b;s.wk=(ud+3)%7<5                 # 1970-01-01は木曜
        if world:                                                                    # 力のない世界: 上げ下げを引いた後、日ごとに値動きの向きを無作為に入れ替える
            f=np.random.default_rng(1000+world).choice([-1.,1.],s.nd)[s.di];m=s.mu[s.b]*s.N;s.dO=(s.dO-m)*f;s.mu=np.zeros(s.nb)
        s.T=s.T.astype(bool);s.F=s.F.astype(bool);s.all=np.ones(n,bool);s.w=np.zeros(n)
    def pos(s,g):
        t,a,c,sd,h,r,l,z=g;k=s.all
        if a>=0: k=s.F[a]
        if c>=0: k=k&s.F[c]
        q=walk(s.T[t]&k,k if z else s.all,float(sd),HOLD[h],TR[r],SL[l],s.x,s.N,s.st,s.b,s.w);assert q[0]==q[1],'入った数と閉じた数';return q
    def y(s,w,raw=False,cost=200.): return daily(w,s.dO,s.fin,s.N,s.sc,s.b,np.zeros(s.nb) if raw else s.mu,s.di,s.nd,cost)
    def sh(s,y): return np.array([y[m].mean()/(y[m].std()+1e-12)*252**.5 for m in [(s.db==i)&s.wk for i in range(s.nb)]])
    def score(s,g):
        q=s.pos(g)
        if q[0]<90: return -9.,None
        y=s.y(s.w);e=np.flatnonzero((s.w!=0)&np.r_[True,s.w[1:]!=s.w[:-1]]);c=np.bincount(s.b[e],minlength=s.nb)
        return (float(s.sh(y).min()) if c.min()>=30 else -9.),y

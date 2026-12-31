"""T025 既存の仮説の部品を使わず、状態量から条件・損切り・決済そのものを作る広い探索。XAU_TF=60。 python wide.py <番号> <全体の数> <秒>
1束=無作為に選んだ値段の水準10個と状態の量10個。その中だけで、買い用・売り用を別々に(反転せず、R24)300個ずつの入る条件×損切り・決済8通りを作る。
期間ごとに CUT より前だけで「8通りすべて黒字の入る条件」を残し、次の6か月を均等に持つ。束の採否は、それより前の期間の未使用の月の損益だけで決める(wide_an.py)。
数は「組み合わせ」で、個別の仮説には数えない(F008)。"""
from hunt import *
def bases(p):
    """値段の水準(終値から離れ過ぎないもの)と、状態の量。どちらも足の確定時点の値だけ。"""
    c=p.b.F['c'];a=p.b.F['a'];k=(p.dn>=0)&p.b.ok;Lv={};Sc={}
    for n,v in p.G.items():
        if not isinstance(v,np.ndarray) or v.shape!=(p.n,) or v.dtype.kind not in 'fib': continue
        v=v.astype(float);x=v[k]
        if np.isnan(x).mean()>.2 or n in('i0','i1','bar','utc','c','um'): continue
        z=np.nanmedian(np.abs(v[k]-c[k])/a[k])
        if z<15: Lv[n]=v
        elif np.nanmedian(np.abs(x))<100 and len(np.unique(x[~np.isnan(x)]))>=5: Sc[n]=v
    return Lv,Sc
def rq(v,q):
    """過去30日の足の中での境目。今の足を含めない。"""
    return pd.Series(v).rolling(690,min_periods=300).quantile(q).shift().values
def batch(p,Lv,Sc,g,nf=300):
    c,l,h,a=[p.b.F[k] for k in 'clha'];n=p.n;L_=list(g.choice(sorted(Lv),10,replace=False));S_=list(g.choice(sorted(Sc),10,replace=False));q={(s,x):rq(Sc[s],x) for s in S_ for x in(.25,.5,.75)}
    def cond():
        if g.random()<.5:
            v=Lv[L_[g.integers(10)]];u=g.integers(6);k=g.choice([0,.3,1.])*a
            return [c>v+k,c<v-k,(l<v)&(c>v),(h>v)&(c<v),up(c,v),dn(c,v)][u]
        s=S_[g.integers(10)];x=(.25,.5,.75)[g.integers(3)];return Sc[s]>q[s,x] if g.random()<.5 else Sc[s]<q[s,x]
    n0=int((p.ds<pd.Timestamp(CUT[0])).sum());o,h1,l1_,bar,i0,la,at=p.a;tr=p.b.nan;out=[]
    for side in 'BS':
        C=np.array([cond() for _ in range(60)]);d=1 if side=='B' else -1;D=[];f=0;ty=0
        while f<nf and ty<nf*6:
            ty+=1;E=np.sort(g.choice(60,g.integers(2,5),replace=False));sg=edge(C,E,p.b.ok,p.dn,n)
            if (p.dn[sg]<n0).sum()<30: continue   # 回数の足切りも最初の CUT より前だけで決める
            for _ in range(8):
                v=Lv[L_[g.integers(10)]];st=v-d*g.choice([0,.3,.8])*a;far=c-d*g.choice([1.,1.5,2.5,4.])*a;st=np.where((d*(c-st)>.4*a)&(d*(c-st)<8*a),st,far)   # 水準が近過ぎ・遠過ぎ・反対側の時は、ATRの幅
                X=np.zeros(n,bool)
                for i in g.choice(60,g.integers(1,3),replace=False): X|=C[i]
                s,_=play(o,h1,l1_,bar,i0,sg,st,tr,X,d,la,at,CAP,p.dn,len(p.ds),p.b.nan);D.append(s)
            f+=1
        out.append(np.array(D,np.float32).reshape(-1,8,len(p.ds)))
    return L_+S_,out
def keep(D,p):
    """束ごと・期間ごとの、全部を均等 / 8通りすべて黒字だけ均等。返り値=期間×2×日。選ぶのに使うのは CUT より前だけ"""
    R=np.zeros((4,2,len(p.ds)),np.float32);n=[]
    for k in range(4):
        nd=int((p.ds<pd.Timestamp(CUT[k])).sum());t=D[:,:,:nd].sum(2);z=(t>0).all(1)&((D[:,:,:nd]!=0).sum(2).min(1)>=3*nd/21);n.append(int(z.sum()));R[k,0]=D.mean((0,1))
        if z.any(): R[k,1]=D[z].mean((0,1))
    return R,n
if __name__=='__main__':
    w,W,sec=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]);t0=time.time();p=Parts();Lv,Sc=bases(p);print('水準',len(Lv),'量',len(Sc),flush=True);O=[];i=w
    while time.time()-t0<sec:
        nm,(b,s)=batch(p,Lv,Sc,np.random.default_rng([251,i]))
        for sd,D in(('買',b),('売',s)):
            if len(D): R,n=keep(D,p);O.append(dict(束=i,側=sd,名=nm,R=R,残し=n,条件=len(D)))
        i+=W;pickle.dump((p.ds,O),open(S+f'wide_{w}.tmp','wb'));os.replace(S+f'wide_{w}.tmp',S+f'wide_{w}.pkl')
    print('束',len(O),round(time.time()-t0),'秒')

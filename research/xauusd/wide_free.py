"""T028 状態量から条件・損切り・決済を作る探索を、共通の決まり=指標前後の停止だけ(R35)で動かす。判断の足は XAU_TF(1/5/15/60)。 python wide_free.py <秒>
作り方は wide.py と同じ(買い用・売り用は別々。数は「組み合わせ」で個別の仮説に数えない)。1日1回・時間帯・引け決済・損切り幅の範囲はない。"""
from free import *
import os
from life import siml,DAY
from wide_parts import bases,keep,CUT
def rq(v,q):
    """過去30日の境目。1時間ごとの足だけで計算し、次の足から使う。"""
    k=60//TF;x=pd.Series(v[::k]).rolling(690,min_periods=300).quantile(q).values;r=np.repeat(x,k)[:len(v)];r=np.r_[r,np.full(len(v)-len(r),np.nan)];return P(r,1)
TAG=os.environ.get('WTAG','widef');CUR=TAG!='widef';SEED={'widef':311,'wideg':312}[TAG]   # wideg: 日で入れ替わる水準を、半々で「入った日の値」か「今の値」にする(W061)
K2=6   # 決済の水準を、入った日の値に固定して見る日数(以後は6日目と同じ)
def batch(p,Lv,Sc,g,nf):
    F=p.b.F;c,l,h,a=[F[k] for k in 'clha'];n=p.n;L_=list(g.choice(sorted(Lv),10,replace=False));S_=list(g.choice(sorted(Sc),10,replace=False));q={(s,x):rq(Sc[s],x) for s in S_ for x in(.25,.5,.75)};n0=int((p.ds<pd.Timestamp(CUT[0])).sum());out=[]
    def cond():
        if g.random()<.5:
            v=Lv[L_[g.integers(10)]];u=g.integers(6);k=g.choice([0,.3,1.])*a;return [c>v+k,c<v-k,(l<v)&(c>v),(h>v)&(c<v),up(c,v),dn(c,v)][u]
        s=S_[g.integers(10)];x=(.25,.5,.75)[g.integers(3)];return Sc[s]>q[s,x] if g.random()<.5 else Sc[s]<q[s,x]
    def econd():
        """決済の条件。日で入れ替わる水準(DAY)は、入った日の終わりの値に固定する(T031)。返り値=(経過日数, 足)"""
        if g.random()<.5:
            nm=L_[g.integers(10)];u=g.integers(6);k=g.choice([0,.3,1.])*a;E=[]
            for d in range(K2+1 if nm in DAY and not (CUR and g.random()<.5) else 1):
                v=Lv[nm] if d==0 else np.where(p.dy<d,np.nan,Lv[nm][p.last[np.maximum(p.dy-d,0)]]);E.append([c>v+k,c<v-k,(l<v)&(c>v),(h>v)&(c<v),up(c,v),dn(c,v)][u])
            return np.array(E)
        s=S_[g.integers(10)];x=(.25,.5,.75)[g.integers(3)];return (Sc[s]>q[s,x] if g.random()<.5 else Sc[s]<q[s,x])[None]
    for side in 'BS':
        XC=[econd() for _ in range(20)]
        C=np.array([cond() for _ in range(60)]);d=1 if side=='B' else -1;D=[];f=ty=0
        while f<nf and ty<nf*6:
            ty+=1;e=C[g.choice(60,g.integers(2,5),replace=False)].all(0);sg=np.flatnonzero(e&~np.r_[False,e[:-1]]&p.ok)
            if (p.dn[sg]<n0).sum()<30: continue
            for _ in range(8):
                v=Lv[L_[g.integers(10)]];st=v-d*g.choice([0,.3,.8])*a;far=c-d*g.choice([1.,1.5,2.5,4.])*a;st=np.where(d*(c-st)>0,st,far)   # 水準が反対側の時だけ、ATRの幅で代える
                X=np.zeros((K2+1,n),np.int8)
                for z in g.choice(20,g.integers(1,3),replace=False): X|=XC[z]
                D.append(siml(*p.raw,p.i0,p.dy,sg,0,p.b.nan,st,p.tn,X,d,p.dm,len(p.ds),p.no)[1])
            f+=1
        out.append(np.array(D,np.float32).reshape(-1,8,len(p.ds)))
    return L_+S_,out
if __name__=='__main__':
    sec=float(sys.argv[1]);t0=time.time()
    if TF==60:
        with contextlib.redirect_stdout(io.StringIO()): import hunt;q=hunt.Parts()
        p=Free((q.b,q.G))
    else: p=Free()
    dy=pd.factorize(pd.DatetimeIndex(p.b.F['day']))[0].astype(np.int64);p.dy=dy;p.last=np.r_[np.flatnonzero(np.diff(dy)),len(dy)-1];p.tn=np.full((K2+1,p.n),np.nan)
    Lv,Sc=bases(type('o',(),dict(b=p.b,G=p.G,n=p.n,dn=p.dn)));p.G=p.b.sc=p.b.th=q=None;p.b.F={k:p.b.F[k] for k in 'clha'};import gc,ctypes;gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0);print('足',TF,'水準',len(Lv),'量',len(Sc),flush=True);f_=S+f'{TAG}_{TF}.pkl';O=pickle.load(open(f_,'rb'))[1] if os.path.exists(f_) else [];i=O[-1]['束']+1 if O else 0;nf={1:12,5:60,15:120,30:200,60:300}[TF]
    while time.time()-t0<sec:
        nm,(b,s)=batch(p,Lv,Sc,np.random.default_rng([SEED,TF,i]),nf)
        for sd,D in(('買',b),('売',s)):
            if len(D): R,n=keep(D,p);O.append(dict(束=i,側=sd,名=nm,R=R,残し=n,条件=len(D)))
        i+=1;pickle.dump((p.ds,O),open(S+f'{TAG}_{TF}.tmp','wb'));os.replace(S+f'{TAG}_{TF}.tmp',S+f'{TAG}_{TF}.pkl')
    print('足',TF,'束',i,'組',sum(x['条件'] for x in O)*8,round(time.time()-t0),'秒')

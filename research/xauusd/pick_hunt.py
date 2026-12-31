"""T025 取り出しの探索(R23)。「どの場面で、どの流れを動かすか」の組を大量に作り、CUT より前だけで選び、次の6か月を動かす。XAU_TF=60。
場面=前日の最後の足で分かる状態量が、過去120日の中央より上か下か。1つか2つの重ね合わせ。決まりは結果を見る前に固定(2026-12-31)。
比較: 場面の日付だけを別の日へずらした同じ手順(11通り)。"""
from hunt import *
import why
D0=pd.read_pickle(S+'pick_streams.pkl')
def scenes(p):
    F=p.b.F;day=pd.DatetimeIndex(F['day']);last=np.flatnonzero(np.r_[day[1:]!=day[:-1],True]);nm=[];Z=[]
    for k,v in p.G.items():
        if not isinstance(v,np.ndarray) or v.shape!=(p.n,) or v.dtype.kind not in 'fib': continue
        s=pd.Series(v[last].astype(float),day[last]).shift(1).reindex(p.ds)
        if s.isna().mean()>.1 or s.nunique()<4 or s.abs().median()>500: continue   # 値段そのもの(時代で水準が変わる)は使わない
        md=s.rolling(120,min_periods=40).median().shift();nm.append(k);Z.append(np.where(md.isna()|s.isna(),np.nan,(s>md).astype(float)))
    Z=np.array(Z);keep=[]
    for i in range(len(Z)):   # ほぼ同じ日を指す場面は1つにする
        a=np.nan_to_num(Z[i],nan=.5)-.5
        if all(abs((a*(np.nan_to_num(Z[j],nan=.5)-.5)).mean()*4)<.9 for j in keep): keep.append(i)
    Z=Z[keep];return [nm[i]+x for x in('+','-') for i in keep],np.concatenate([Z==1,Z==0])
def run(X,Q,ds,two,g):
    """X=日×流れ(過去のばらつきでそろえた値)、Q=場面×日。返り値=組み方ごとの24か月"""
    O={r:pd.Series(0.,ds) for r in ('全部を常に','P1 上位200の組','P2 流れごとに良い場面1つ','P3 前後半とも良い組','P4 二重の場面 上位200')};c=0;st=60
    def tv(q,lo,hi):   # その場面の日だけ動かした口座の 平均÷ばらつき(全日で割る)
        q=q[:,lo:hi].astype(np.float32);x=X[lo:hi].astype(np.float32);n=hi-lo;m=q@x/n;v=q@(x*x)/n-m*m;return np.where(q.sum(1)[:,None]>=n*.12,m/np.sqrt(np.maximum(v,1e-9)),-9)
    for k in range(4):
        nd=int((ds<pd.Timestamp(CUT[k])).sum());e=pd.Timestamp(CUT[k+1]) if k<3 else pd.Timestamp('2026-01-01');mk=np.asarray((ds>=pd.Timestamp(CUT[k]))&(ds<e));h=(st+nd)//2;a=tv(Q,st,nd);c+=a.size
        def put(r,s): O[r][mk]=why.norm_(pd.Series(s,ds))[mk].values
        mix=lambda ix:sum((Q[i]*X[:,j] for i,j in ix),np.zeros(len(ds)))
        put('全部を常に',X.sum(1));put('P1 上位200の組',mix([np.unravel_index(z,a.shape) for z in np.argsort(-a,axis=None)[:200]]))
        put('P2 流れごとに良い場面1つ',mix([(int(a[:,j].argmax()),j) for j in range(X.shape[1]) if a[:,j].max()>0]))
        w=np.minimum(tv(Q,st,h),tv(Q,h,nd));put('P3 前後半とも良い組',mix([np.unravel_index(z,a.shape) for z in np.argsort(-w,axis=None)[:200] if w.flat[z]>0]))
        B=[]
        for _ in range(two):
            u=g.integers(len(Q),size=(2000,2));b=tv(Q[u[:,0]]&Q[u[:,1]],st,nd);c+=b.size;z=np.argpartition(-b,200,axis=None)[:200];B+=[(b.flat[y],*u[y//b.shape[1]],y%b.shape[1]) for y in z]
        put('P4 二重の場面 上位200',sum(((Q[i]&Q[i2])*X[:,j] for _,i,i2,j in sorted(B,reverse=True)[:200]),np.zeros(len(ds))))
    return {r:s[s.index>='2024-01'] for r,s in O.items()},c
if __name__=='__main__':
    p=Parts();ds=p.ds;X=np.array([why.norm_(D0[c].reindex(ds).fillna(0)) for c in D0]).T;nm,Q=scenes(p);print('流れ',X.shape[1],'場面',len(Q));ref=pd.read_pickle(S+'hunt_ref.pkl').reindex(ds).fillna(0);ref=ref[ref.index>='2024-01'];q0=np.array([c.startswith('流れ_') for c in D0]);mc=lambda s:(lambda x:f"シャープ{x['シャープ']:.2f} マイナス月{x['マイナス月']} 隣{x['隣り合う']} 候補{x['候補']}")(why.brief(s))
    g=np.random.default_rng(25)
    for d in [int(x) for x in sys.argv[1].split(',')]:
        q=np.roll(Q,d,axis=1) if d else Q
        for nme,m in (('全部の流れ',np.ones(len(q0),bool)),('既存の当日の流れだけ',q0)):
            O,c=run(X[:,m],q,ds,40,g)
            for r,s in O.items(): print(d,nme,r,mc(s),'| 既存+',mc(ref+s),'| 確認',why.gate(s),why.gate(ref+s),flush=True)
            if not d: print('調べた組',c);pickle.dump(O,open(S+f'pick_{nme}.pkl','wb'))

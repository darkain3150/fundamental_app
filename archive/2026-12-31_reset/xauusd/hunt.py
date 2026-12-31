"""T024 止まらずに続く仮説の検証(R34)。XAU_TF=60。 python hunt.py <期間0-3> <秒>
4〜9巡目の仮説を、入る条件・損切り・追従・決済の部品に分け、買いは買いの部品だけ、売りは売りの部品だけ(R24)で組み替える。
数は「組み合わせ」で、個別の仮説の数(R21)には数えない(F008)。
先読みを避けるため、期間ごとに別の探索をする: 期間kは CUT[k] より前の損益だけで選び、育てる。それ以後の損益は選択に使わず、判定(hunt_check.py)だけが見る。2026年は読まない。
指標は、売買手順どおりの損益だけ(R29)。"""
import io,contextlib,sys,ast,time,json,os,pickle
with contextlib.redirect_stdout(io.StringIO()):
    from box9 import *
CUT=['2024-01-01','2024-07-01','2025-01-01','2025-07-01']
@njit(cache=True)
def edge(A,ix,ok,dn_,n):
    """条件がすべてそろった最初の足(そろい直しも含む)を、1日1回だけ返す。run_one と同じ決まり。"""
    o=np.empty(n,np.int64);k=0;last=-1;pv=False
    for i in range(n):
        e=True
        for j in ix:
            if not A[j,i]: e=False;break
        if e and not pv and ok[i] and dn_[i]!=last: o[k]=i;k+=1;last=dn_[i]
        pv=e
    return o[:k]
@njit(cache=True)
def play(o,h,l,bar,i0,sg,st,tr,ex,side,last1,atr,cap,dn_,nd,none):
    T=sim(o,h,l,bar,i0,sg,0,none,st,tr,ex,side,last1,atr,cap);s=np.zeros(nd)
    for q in T:
        d=dn_[q[0]]
        if d>=0: s[d]+=q[3]/q[4]
    return s,len(T)
def cutat(e,op):
    """式を一番外側の & または | で分ける"""
    t=ast.parse(e,mode='eval').body;K=ast.BitAnd if op=='&' else ast.BitOr;o=[]
    def f(x):
        if isinstance(x,ast.BinOp) and isinstance(x.op,K): f(x.left);f(x.right)
        else: o.append(ast.unparse(x))
    f(t);return o
class Parts:
    def __init__(s):
        with contextlib.redirect_stdout(io.StringIO()): s.b,s.G=G9();import box5b;from feat5 import feats5;x5=feats5(s.b.A,s.b.F);s.dup=[k for k in x5 if k in s.G and isinstance(x5[k],np.ndarray) and not np.array_equal(np.asarray(x5[k],float),np.asarray(s.G[k],float),equal_nan=True)];rg_=s.b.F['rng'];uw_,lw_=s.b.F['uw'],s.b.F['lw'];x5['uws']=lambda q:rm(uw_*rg_,q,'sum')/rm(rg_,q,'sum');x5['lws']=lambda q:rm(lw_*rg_,q,'sum')/rm(rg_,q,'sum');s.G={**x5,**s.G}
        b=s.b;F=b.F;n=len(F['c']);day=pd.DatetimeIndex(F['day']);s.ds=b.A.D.index[(b.A.D.index>='2023-01-20')&(b.A.D.index<'2026-01-01')];s.dn=np.asarray(pd.Series(np.arange(len(s.ds)),s.ds).reindex(day).fillna(-1).values,np.int64);s.n=n;s.side={}
        def bl(e): return np.nan_to_num(np.asarray(np.broadcast_to(ev(e,s.G),n),float))>0
        fl=lambda e:np.asarray(np.broadcast_to(ev(e,s.G),n),float).copy()
        k=(s.dn>=0)&b.ok
        for a in 'BS':
            H=[x for x in L4+L5+L6+L7+L8+L9 if x[0]==a];E=sorted({e for x in H for e in cutat(x[4],'&')});X=sorted({e for x in H for e in cutat(x[8],'|')});EA=np.array([bl(e) for e in E]);r=EA[:,k].mean(1);u=(r>.01)&(r<.97);E=[e for e,z in zip(E,u) if z];EA=EA[u]   # ほぼ常に真・偽の条件は部品にしない
            ST=sorted({x[6] for x in H});TR=['']+sorted({x[7] for x in H if x[7]});s.side[a]=dict(E=E,EA=EA,X=X,XA=np.array([bl(e) for e in X]),ST=ST,STA=np.array([fl(e) for e in ST]),TR=TR,TRA=np.array([np.full(n,np.nan) if not e else fl(e) for e in TR]),
                par=[(tuple(E.index(e) for e in cutat(x[4],'&') if e in E),ST.index(x[6]),TR.index(x[7]) if x[7] else 0,tuple(X.index(e) for e in cutat(x[8],'|'))) for x in H])
        A=b.A;s.a=(A.o,A.h,A.l,F['bar'],F['i0'],b.last1,F['a'])
    def run(s,g,upto=None,delay=0):
        a,E,st,tr,X=g;q=s.side[a];o,h,l,bar,i0,l1,at=s.a;sg=edge(q['EA'],np.array(E,np.int64),s.b.ok,s.dn,s.n if upto is None else upto)
        if len(sg)<15: return None,0
        return play(o,h,l,bar,i0+delay,sg,q['STA'][st],q['TRA'][tr],q['XA'][np.array(X,np.int64)].any(0),1 if a=='B' else -1,l1,at,CAP,s.dn,len(s.ds),s.b.nan)
    def text(s,g): a,E,st,tr,X=g;q=s.side[a];return dict(売買=a,条件=[q['E'][i] for i in E],損切り=q['ST'][st],追従=q['TR'][tr],決済=[q['X'][i] for i in X])
def make(p,g,pool):
    """新しい組: 半分は部品を無作為に、半分は良かった組の一部を替える"""
    if len(pool)<50 or g.random()<.45:
        a='B' if g.random()<.5 else 'S';q=p.side[a];pr=q['par'][g.integers(len(q['par']))];E=set(g.choice(len(q['E']),g.integers(1,4),replace=False).tolist())
        if len(pr[0]): E|=set(g.choice(pr[0],min(len(pr[0]),g.integers(1,4)),replace=False).tolist())
        return (a,tuple(sorted(E)),int(g.integers(len(q['ST']))),int(g.integers(len(q['TR']))) if g.random()<.25 else 0,tuple(sorted(set(g.choice(len(q['X']),g.integers(1,4),replace=False).tolist()))))
    a,E,st,tr,X=pool[g.integers(len(pool))];q=p.side[a];E,X=set(E),set(X)
    for _ in range(g.integers(1,3)):
        u=g.random()
        if u<.25: E.add(int(g.integers(len(q['E']))))
        elif u<.4 and len(E)>2: E.discard(list(E)[g.integers(len(E))])
        elif u<.55: E.discard(list(E)[g.integers(len(E))]);E.add(int(g.integers(len(q['E']))))
        elif u<.75: st=int(g.integers(len(q['ST'])))
        elif u<.82: tr=int(g.integers(len(q['TR']))) if g.random()<.5 else 0
        elif u<.93: X.add(int(g.integers(len(q['X']))))
        elif len(X)>1: X.discard(list(X)[g.integers(len(X))])
    return (a,tuple(sorted(E)),st,tr,tuple(sorted(X)))
def score(s,n,mi,nm,ref):
    """選ぶ期間の中だけの点。月ごとの損益の平均÷ばらつき。回数が少ない組・前後半の片方が負けの組は落とす。既存の流れと同じ日に勝ち負けする組は減点(逆算の1番の理由)。"""
    if n<max(30,3*nm): return -9.
    h=len(s)//2
    if s[:h].sum()<=0 or s[h:].sum()<=0: return -9.
    M=np.bincount(mi,s,nm);v=M.std()
    if v<=0: return -9.
    c=np.corrcoef(s,ref)[0,1] if ref.std()>0 else 0.
    return M.mean()/v*12**.5*n/(n+40)-1.5*max(c,0)
NP=1500
def main(k,sec):
    t0=time.time();p=Parts();cut=pd.Timestamp(CUT[k]);nd=int((p.ds<cut).sum());up_=int(np.flatnonzero(p.dn>=nd)[0]);mi=p.ds[:nd].to_period('M');mi=(mi.year*12+mi.month).values;mi=mi-mi[0];nm=mi[-1]+1
    ref=pd.read_pickle(S+'hunt_ref.pkl').reindex(p.ds).fillna(0).values[:nd];fn=S+f'hunt_{k}.pkl';Z=dict(n=0,pool={},runs=0)
    if os.path.exists(fn): Z=pickle.load(open(fn,'rb'))
    Z['runs']+=1;g=np.random.default_rng([24,k,Z['runs']]);pool=Z['pool'];keys=list(pool);thr=min((v[0] for v in pool.values()),default=-9) if len(pool)>=NP else 0.;ts=time.time();seen=set()
    def prune():
        """点の高い順に残し、日ごとの損益がほぼ同じ組(相関0.7超)は1つにする"""
        it=sorted(pool.items(),key=lambda x:-x[1][0]);K=[];M=np.zeros((NP,nd));m=0
        for q,v in it:
            if m>=NP: break
            x=v[1][:nd].astype(float);x=x-x.mean();x/=np.linalg.norm(x) or 1
            if m and (M[:m]@x).max()>.7: continue
            M[m]=x;m+=1;K.append((q,v))
        return dict(K)
    while time.time()-t0<sec:
        for _ in range(2000):
            q=make(p,g,keys)
            if q in seen or q in pool: continue
            seen.add(q);Z['n']+=1;s,n=p.run(q,up_)
            if s is None: continue
            z=score(s[:nd],n,mi,nm,ref)
            if z>thr: pool[q]=(z,s.astype(np.float32),n)   # ここの損益は CUT より前だけ
        if len(seen)>3e6: seen.clear()
        if len(pool)>=NP*1.4 or time.time()-ts>240:
            pool=prune();keys=list(pool);thr=min(v[0] for v in pool.values()) if len(pool)>=NP else 0.;Z['pool']=pool
            if time.time()-ts>240: pickle.dump(Z,open(fn+'.tmp','wb'));os.replace(fn+'.tmp',fn);ts=time.time()
    Z['pool']=prune();pickle.dump(Z,open(fn+'.tmp','wb'));os.replace(fn+'.tmp',fn)
if __name__=='__main__': main(int(sys.argv[1]),float(sys.argv[2]))

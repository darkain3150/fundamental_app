"""T010 分解。各ロジックの入り口だけ・決済だけを取り替える。box_dec.py 0..3 → 保存、box_dec.py show"""
from box_an import *
nan=b.nan;n=len(nan);F=b.F;W=int(sys.argv[1]) if sys.argv[1].isdigit() else None
def go(sig,z,ex,tr,st,md): return np.array(sim(A.o,A.h,A.l,F['bar'],F['i0'],sig,md,z['px'],st,tr,ex,z['sg'],b.last1,F['a']),float).reshape(-1,8)
if W is not None:
    r=np.random.default_rng(W);o=[];no=np.zeros(n,bool)
    for q in range(W,len(ks),4):
        i,j=ks[q];z=b.th[i];s=z['sg'];sc=b.sc[z['f']][j];x=R[i,j];ex=z['ex']|(sc[2] if s>0 else sc[3]);sb=x[:,0].astype(int);w=np.median(x[:,4]/F['a'][sb]);st=F['c']-s*w*F['a']
        def add(nm,v): 
            if len(v): o.append(pd.DataFrame(dict(q=q,v=nm,b=v[:,0].astype(int),R=v[:,3]/v[:,4],pnl=v[:,3])))
        add('元',x)
        for nm,m in(('同じ場面の無作為',sc[1]&b.ok),('場面を問わない無作為',b.ok)):
            p=np.flatnonzero(m);k=min(len(p),3*len(sb));add(nm,go(np.sort(r.choice(p,k,replace=False)),z,ex,z['tr'],st,0))
        sg=np.flatnonzero(z['en']&sc[1]);add('決済なし(損切りと引けだけ)',go(sg,z,no,nan,z['st'],z['md']));add('追従線なし',go(sg,z,ex,nan,z['st'],z['md']));add('理由の終わりなし',go(sg,z,no,z['tr'],z['st'],z['md']))
        add('場面の終わりなし',go(sg,z,z['ex'],z['tr'],z['st'],z['md']))
        p=np.flatnonzero(b.ok);add('無作為+決済なし',go(np.sort(r.choice(p,min(len(p),3*len(sb)),replace=False)),z,no,nan,st,0))
    pd.concat(o).to_pickle(S+f'dec{W}.pkl')
else:
    T=pd.concat([pd.read_pickle(S+f'dec{w}.pkl') for w in range(4)]);T['s']=T.q.map(lambda q:b.th[ks[q][0]]['sg']);T['f']=T.q.map(lambda q:b.th[ks[q][0]]['f']);T['k']=T.q.map(lambda q:b.th[ks[q][0]]['k']);T['p']=np.where(b.y[T.b]<2025,'設計','2025');T['d']=F['day'][T.b]
    V=['元','同じ場面の無作為','場面を問わない無作為','決済なし(損切りと引けだけ)','追従線なし','理由の終わりなし','場面の終わりなし','無作為+決済なし']
    M=T.groupby(['q','v','p']).R.mean().unstack(['v','p']);s=pd.Series({q:b.th[ks[q][0]]['sg'] for q in M.index})
    for sg,nm in((1,'買'),(-1,'売')):
        print('■',nm,'ロジックごとの平均Rを平均(1本1票)')
        for v in V: print(f'  {v:16s} 設計 {M[v]["設計"][s==sg].mean():+.3f}  2025 {M[v]["2025"][s==sg].mean():+.3f}')
    print('■元と比べた差(日でまとめたブートストラップの代わりに、ロジック平均の差の年別)')
    G=T.groupby(['f','s','v','p']).R.mean().unstack(['v','p']);Q=pd.DataFrame({f'{a}{p[:2]}':G['元'][p]-G[c][p] for a,c in(('場面内のきっかけ ','同じ場面の無作為'),('決済 ','決済なし(損切りと引けだけ)')) for p in('設計','2025')});Q[['場面 設計','場面 20']]=np.c_[G['同じ場面の無作為']['設計']-G['場面を問わない無作為']['設計'],G['同じ場面の無作為']['2025']-G['場面を問わない無作為']['2025']];print(Q.round(3).to_string())
    G=T.groupby(['k','s','v','p']).R.mean().unstack(['v','p']);Q=pd.DataFrame({f'{a}{p[:2]}':G['元'][p]-G[c][p] for a,c in(('きっかけ ','同じ場面の無作為'),('決済 ','決済なし(損切りと引けだけ)')) for p in('設計','2025')});print(Q.round(3).to_string())

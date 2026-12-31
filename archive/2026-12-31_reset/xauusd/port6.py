"""T020 取り出し方: 成績の順位ではなく、過去の月の負けを互いに補う組を毎月選ぶ(その月より前の損益だけ。R29)。同じ本数を無作為に選ぶ場合と比べる。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from port5 import *
from logics6 import L6
D6=pd.read_pickle(S+'box6h_day.pkl').reindex(ds).fillna(0);D6.columns=[{x[2]:sg(x) for x in L6}[c]+c+'時' for c in D6]
for x in L6: kind[sg(x)+x[2]+'時']=sg(x)+x[1]
al=pd.concat([al,D6],axis=1);al=al.loc[:,~al.columns.duplicated()];H1=pd.concat([D4,D5,D6],axis=1)
def pickset(Mv,k):
    """Mv=月×候補の損益。1本ずつ足し、合計の(平均)/(負けの月の2乗平均の平方根)が最も上がるものを選ぶ。"""
    b=np.zeros(len(Mv));I=[];ok=np.ones(Mv.shape[1],bool)
    for _ in range(k):
        T=b[:,None]+Mv;s=T.mean(0)/(np.sqrt((np.minimum(T,0)**2).mean(0))+.05*np.abs(T).mean(0)+1e-9);s[~ok]=-1e9;j=int(s.argmax());b=T[:,j];ok[j]=False;I.append(j)
    return I
def walk(X,k,how,seed=0,nz_=10):
    g=np.random.default_rng(seed);o=pd.Series(0.,ds);V=X.values;MM=X.groupby(mon).sum()
    for q in ms[6:]:
        p=np.asarray(mon<q);c=np.flatnonzero((V[p]!=0).sum(0)>=nz_)
        if len(c)<k: continue
        sd=V[p][:,c].std(0);W=MM[MM.index<q].values[:,c]/sd;I=pickset(W,k) if how=='補う' else np.argsort(-(W.sum(0)))[:k] if how=='順位' else g.choice(len(c),k,False)
        z=(V[:,c[I]]/sd[I]).sum(1);t=np.asarray(mon==q);o[t]=z[t]/max(z[p][-120:].std(),1e-9)
    return o
if __name__=='__main__':
    m5,m46=[x.groupby(mon).sum().sum(axis=1) for x in(D5,pd.concat([D4,D6],axis=1))]
    print('W044の未測定点 材料77本と価格だけの128本: マイナス月',(m5<0).sum(),(m46<0).sum(),'両方',((m5<0)&(m46<0)).sum(),'/',len(m5),'独立なら',round((m5<0).mean()*(m46<0).mean()*len(m5),1))
    for s in '買売':
        a_,b_=[x[[c for c in x if c[0]==s]].groupby(mon).sum().sum(axis=1) for x in(D5,pd.concat([D4,D6],axis=1))];print('  ',s,(a_<0).sum(),(b_<0).sum(),'両方',((a_<0)&(b_<0)).sum(),'独立なら',round((a_<0).mean()*(b_<0).mean()*len(a_),1))
    for nm,X in(('1時間足',H1),('全部',al),('種類ごと',fam(al))):
        print('■',nm,X.shape[1])
        for k in(5,10,20,40):
            if k>X.shape[1]*.6: continue
            for how in('補う','順位'):
                o=walk(X,k,how);rep(f'{how}{k}本',o,'2023-07')
                if how=='補う': rep(f'  既存の流れ+補う{k}本',q0+.5*o/max(o.std(),1e-9),'2023-07')
            r=[];
            for sd_ in range(40): M=walk(X,k,'無作為',sd_);M=M[M.index>='2023-07'];y=M.groupby(M.index.to_period('M')).sum();r.append(((y<0).sum(),cons(y<0),M.mean()/M.std()*252**.5))
            r=np.array(r);print(f'  無作為{k}本×40 マイナス月 中央{np.median(r[:,0]):.0f} 隣{np.median(r[:,1]):.0f} シャープ中央{np.median(r[:,2]):.2f} 95%点{np.percentile(r[:,2],95):.2f}')

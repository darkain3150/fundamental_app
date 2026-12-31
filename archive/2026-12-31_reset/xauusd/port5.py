"""T019 取り出し方: 紙の上の損益が負けている間だけ外す(仮説ごと/考え方の種類ごと)。前日までの損益だけを使う(R29)。"""
from port3b import *
from logics4 import L4
from logics5 import L5
from box import K
sg=lambda x:'買' if x[0]=='B' else '売'
D4=pd.read_pickle(S+'box4_day.pkl').reindex(ds).fillna(0);D5=pd.read_pickle(S+'box5h_day.pkl').reindex(ds).fillna(0)
cl={};
for x in L: cl[sg(x)+x[3]+x[1]+'旧']=sg(x)+str(x[2])
for x in N: cl[sg(x)+x[2]]=sg(x)+x[1]
a={x[2]:sg(x) for x in L4+L5};k={x[2]:x[1] for x in L4+L5}
for X in(D4,D5): X.columns=[a[c]+c+'時' for c in X]
for x in L4+L5: cl[sg(x)+x[2]+'時']=sg(x)+x[1]
al=pd.concat([old,new,D4,D5],axis=1);al=al.loc[:,~al.columns.duplicated()];kind=pd.Series([cl[c] for c in al],al.columns);print('=====');q0=q/q.std()
def on_trades(H,n):  # 紙の損益が、直近n回の取引の間の平均より上なら入れる。取引n回未満は入れない
    W=pd.DataFrame(0.,H.index,H.columns)
    for c in H:
        x=H[c];t=x[x!=0]
        if len(t)<n: continue
        e=t.cumsum();W[c]=(e>e.rolling(n).mean()).astype(float).where(e.rolling(n).mean().notna(),0).reindex(H.index).ffill().shift().fillna(0)
    return W
def combine(X,W):
    r=(X*W).sum(axis=1);sd=r.rolling(120,min_periods=30).std().shift();return (r/sd).replace([np.inf,-np.inf],np.nan).clip(-6,6).fillna(0)
def fam(X):
    k=kind[X.columns];return pd.DataFrame({g:X[k.index[k==g]].sum(axis=1) for g in k.unique()})
for nm,X in(('材料77',D5),('1時間足130',pd.concat([D4,D5],axis=1)),('全部',al)):
    print('■',nm,X.shape[1]);one=pd.DataFrame(1.,X.index,X.columns);R={'常に全部':combine(X,one)}
    for n in(10,20): R[f'仮説ごと{n}回']=combine(X,on_trades(X,n))
    f=fam(X);R['種類ごと20日']=combine(f,on_trades(f,20));R['種類ごと60日']=combine(f,on_trades(f,60))
    for s_ in'買売': R[f'{s_}だけ常に']=combine(X[[c for c in X if c[0]==s_]],one)
    for n,o in R.items(): rep(n,o,'2023-07')
    for n in('常に全部','仮説ごと10回','種類ごと20日','買だけ常に'): rep('  既存の流れ+'+n,q0+.5*R[n]/max(R[n].std(),1e-9),'2023-07')

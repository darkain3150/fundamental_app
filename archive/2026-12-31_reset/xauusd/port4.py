"""T018 個別の仮説550本を1つの箱にし、毎月初めに、それまでの口座の損益だけで取り出す(R29)。"""
import sys
from port3b import *
D4=pd.read_pickle(S+'box4_day.pkl').reindex(ds).fillna(0)
from logics4 import L4
sg={x[2]:('買' if x[0]=='B' else '売') for x in L4};D4.columns=[sg[c]+c+'時' for c in D4]
al=pd.concat([old,new,D4],axis=1);print('=====');q0=q/q.std()
def neg(H):   # マイナス月の少なさで選ぶ(負けの側を先に見る。F003)
    M=H.groupby(H.index.to_period('M')).sum();act=(H!=0).sum()>=10;r=(M<0).mean()/((M!=0).mean()+1e-9);return (act&(r<=.45)&(H.sum()>0)).astype(float)
def even(H):  # 買いと売りを同じ重みで持つ
    w=F_['利益>最大下落'](H);b=np.array([c[0]=='買' for c in H.columns]);w=w.copy()
    for k in(b,~b):
        if w[k].sum()>0: w[k]/=w[k].sum()
    return w
def riskw(H): # 過去の最大下落で割った重み
    return F_['利益>最大下落'](H)/(dd(H)+1)
for nm,X in(('時間足53',D4),('全部550',al)):
    print('■',nm,X.shape[1])
    for n,f in(('全部',F_['全部']),('利益>最大下落',F_['利益>最大下落']),('上位20',F_['上位20(利益/最大下落)']),('負け月45%以下',neg),('買い売り同じ重み',even),('最大下落で割る',riskw)):
        o,k=pick(X,f,1);rep(f'{n} 中央{k}本',o,'2023-07')
        if n in('上位20','負け月45%以下') and nm=='全部550': rep(f'  +既存の流れ',q0+.5*o/o.std(),'2023-07')

"""T028 wide_free.py の判定。選ぶのは CUT より前だけ、見るのは続く6か月をつないだ24か月。組み方は結果を見る前に固定。候補は why.gate。"""
import pickle,os,numpy as np,pandas as pd,why
S=why.S;TAG=os.environ.get('WTAG','widef');C=['2024-01-01','2024-07-01','2025-01-01','2025-07-01','2026-01-01'];U={};N={}
for t in(1,5,15,30,60):
    if not os.path.exists(S+f'{TAG}_{t}.pkl'): continue
    ds,O=pickle.load(open(S+f'{TAG}_{t}.pkl','rb'));N[t]=sum(x['条件'] for x in O)*8;mk=[np.asarray((ds>=a)&(ds<b)) for a,b in zip(C[:-1],C[1:])]
    for sd in '買売':
        for j,nm in((0,'全部を均等'),(1,'8通りとも黒字')):
            s=pd.Series(0.,ds)
            for k in range(4):
                P=[x['R'][k][j] for x in O if x['側']==sd and (j==0 or x['残し'][k]>0)]
                if P: s[mk[k]]=why.norm_(pd.Series(np.sum(P,0),ds))[mk[k]].values
            U[f'{t}分足 {sd} {nm}']=s[ds>='2024-01-01']
for nm in('全部を均等','8通りとも黒字'):
    for sd in('買','売',''): U[f'全部の足 {sd or "両方"} {nm}']=sum(v for k,v in U.items() if k.endswith(nm) and not k.startswith('全部の足') and sd in k)
G={}
for k,s in U.items(): b=why.brief(s);G[k]=why.gate(s);print(f"{k} シャープ{b['シャープ']:.2f} マイナス月{b['マイナス月']}/24 隣{b['隣り合う']} 続く設定{G[k]['続く設定']} 並べ替え{G[k]['並べ替え']:.2f} 候補{G[k]['候補']}")
print('組',N,'確認を通った',[k for k,v in G.items() if v['候補']])
why.write('wide_free' if TAG=='widef' else TAG,[why.report(k,U[k],start='2024-01') for k in sorted(U,key=lambda k:-why.sh(U[k]))[:4]],' wide_free.py の判定のうち、シャープの高い4つ。')

"""T025 wide.py の判定。選択に使っていない24か月の口座だけを見る。組み方は結果を見る前に固定(2026-12-31)。"""
import pickle,os,numpy as np,pandas as pd,why
S=why.S;Q=[pickle.load(open(S+f'wide_{w}.pkl','rb')) for w in range(4) if os.path.exists(S+f'wide_{w}.pkl')];ds=Q[0][0];O=[x for q in Q for x in q[1]];CUT=['2024-01-01','2024-07-01','2025-01-01','2025-07-01','2026-01-01'];mk=[np.asarray((ds>=a)&(ds<b)) for a,b in zip(CUT[:-1],CUT[1:])]
print('束',len(O),'組',sum(x['条件']*8 for x in O));ref=pd.read_pickle(S+'hunt_ref.pkl').reindex(ds).fillna(0);k0=ds>='2024-01-01';out={}
for sd in('買','売','両方'):
    Z=[x for x in O if sd in(x['側'],'両方')]
    for j,nm in((0,'全部を均等'),(1,'8通りとも黒字')):
        for sel in('束は全部','前の期間に未使用の月で黒字だった束'):
            s=pd.Series(0.,ds)
            for k in range(4):
                P=[x for x in Z if j==0 or x['残し'][k]>0]
                if sel!='束は全部' and k: P=[x for x in P if sum(x['R'][i][j][mk[i]].sum() for i in range(k))>0]
                if P: s[mk[k]]=why.norm_(pd.Series(np.sum([x['R'][k][j] for x in P],0),ds))[mk[k]].values
            s=s[k0]
            for t,v in((f'{sd} {nm} {sel}',s),(f'{sd} {nm} {sel} +当日の流れ',s+ref[k0])): b=why.brief(v);out[t]=v;print(f"{t} シャープ{b['シャープ']:.2f} マイナス月{b['マイナス月']}/24 隣{b['隣り合う']} 確認{why.gate(v)}")
pickle.dump(out,open(S+'wide_oos.pkl','wb'));f=[t for t,v in out.items() if why.gate(v)['候補']];print('確認を通った',f);open(S+'wide_found.txt','w').write('\n'.join(f))

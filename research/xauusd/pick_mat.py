"""T025 取り出しの探索の材料を保存。流れ=既存の当日の流れの部品10本と、1時間足の仮説(4〜9巡目)を「売買×考え方」でまとめたもの。XAU_TF=15。"""
from why9 import *
from logics9 import L9
t=why.load(FS+(('box9h_tr.pkl',L9),),ds);g=t.pivot_table(index='d',columns=['向き','考え方'],values='R',aggfunc='sum').reindex(ds).fillna(0);n=t.groupby(['向き','考え方']).size();g=g[[c for c in g.columns if n[c]>=150]];g.columns=[a+b for a,b in g.columns]
pd.concat([QQ.add_prefix('流れ_'),g],axis=1).to_pickle(S+'pick_streams.pkl');print(g.shape,list(QQ.columns))

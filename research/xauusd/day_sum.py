"""検査2の集計。"""
import pandas as pd,numpy as np,os
S=os.environ['XAU_WORK']+'/';O=pd.concat([pd.read_pickle(S+f'ds_T{i}.pkl') for i in range(6)]).reset_index(drop=True)
f=O[(O.flip==1)&~O.dir.isin(['無方向','常時買い','常時売り'])];ok=(f['23']>0)&(f['24']>0)&(f.tde>=2)&(f['25']>0)
print('方向10通り×執行の行数',len(f),'設計t≥2',(f.tde>=2).sum(),'設計t≤-2',(f.tde<=-2).sum(),'全年プラス',((f['23']>0)&(f['24']>0)&(f['25']>0)).sum(),'採用条件',ok.sum())
c=['T','dir','tp','sl','de','tde','23','24','25','t25','nde','n25','pde','p25','win','pw','pl','hr'];pd.set_option('display.width',250);pd.set_option('display.max_columns',30)
if ok.any(): print(f[ok][c].round(3).to_string())
print('■主指定(多数・固定、利確6$、損切り1倍)と比較対象');m=O[(O.tp==6)&(O.sl==1)];print(m[m.dir.isin(['固多数','無方向','常時買い','常時売り'])][['T','dir','flip']+c[4:]].round(3).to_string())
print('■方向別: 全執行・全幅の平均R(設計/2025) 順方向 と 逆にした場合')
g=O.groupby(['dir','flip'])[['de','25','pde','p25']].mean().unstack().round(3);print(g.to_string())
print('■執行別(方向は多数・固定)');print(f[f.dir=='固多数'].groupby('T')[['de','25','pde','p25']].mean().round(3).to_string())
print('■利確×損切り(全方向・全執行の平均pips 設計/2025)');print(f.groupby(['tp','sl'])[['pde','p25','win','pw','pl','hr']].mean().round(2).to_string())
print('■設計tの上位12');print(f.sort_values('tde',ascending=False)[c].head(12).round(3).to_string())

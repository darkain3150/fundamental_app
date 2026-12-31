"""5・6巡目の形を全期間で作る。出力 r56all.pq"""
import pandas as pd,numpy as np,r5,r7
M=pd.read_parquet(r7.P).sort_values('ts').reset_index(drop=True);O=[]
for n in('騒音帯・全日','騒音帯・COMEX','騒音帯戻り・全日','騒音帯戻り・COMEX','最後の30分','アジア買い','欧米売り'):
    z=r5.run(M.copy(),n);z['k']=n;z['u']=np.where(z.d>0,'買','売');z['rep']=-1;O.append(z)
Z=pd.concat(O);print(Z.groupby(['k','u']).size());Z.to_parquet(r7.D+'r56all.pq')

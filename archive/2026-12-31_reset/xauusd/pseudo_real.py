"""T057 見比べる実際の月(2024年6月)の4時間足とT046の取引。"""
from user_h4_chk import *
import user_h4,json,os
b=user_ch.BR['4時間'];e=b.nx.values-1;k=np.flatnonzero(t[e].to_period('M')==pd.Period('2024-06'));T,_=user_h4.run();T=T[t[T.i].to_period('M')==pd.Period('2024-06')];bi=lambda i:int(np.searchsorted(b.nx.values,i,side='right')-k[0])
last=t[e[k[0]-1]];print(len(k),last,b.c[k[0]-1]);Z=[(bi(r.i),min(bi(r.k),len(k)-1),float(r.入),float(r.入-r.R),float(r.入+2*r.R),1 if r.損益>0 else -1) for r in T.itertuples()];print(Z,[(t[r.i],t[r.k]) for r in T.itertuples()])
json.dump([b[['o','h','l','c']].values[k].tolist(),Z,[str(x.date()) for x in t[e[k]]]],open(os.environ['XAU_WORK']+'/real06.json','w'))

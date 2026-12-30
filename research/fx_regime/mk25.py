"""2025 panel, rollover removed; tick volume of a rebuilt pair = mean of its legs."""
import sys,os;sys.path.insert(0,'../fx_strength');import numpy as np,pandas as pd
from panel import PAIRS,path
S='/tmp/claude-0/s/676557179081/scratchpad';z=np.load(S+'/fx/panel.npz');t=pd.DatetimeIndex(z['t']);m=np.asarray(t.hour*60+t.minute);k=np.asarray((t>='2025-01-01')&(t<'2026-01-01'))&~((m>=23*60+45)|(m<65));T=t[k];R=z['real'][k]
c=pd.Series(1,T).groupby(T.normalize()).size();bad=c.index[c!=272];print('days',len(c),'not full',{str(d.date()):int(c[d]) for d in bad})
keep=~T.normalize().isin(bad);T2=T[keep]
np.savez(S+'/y25/fx/panel_c.npz',t=np.asarray(T2),**{x:z[x][k][keep] for x in('o','h','l','c','real')})
V={}
for p,n in enumerate(PAIRS):
    if R[0,p]:d=pd.read_pickle(f'{S}/fx/pkl/{n}.pkl');d=d[(d.ts>='2025-01-01')&(d.ts<'2026-01-01')];V[n]=d.set_index('ts').v.groupby(lambda x:x.floor('5min')).sum().reindex(T2).fillna(0).to_numpy()
W=np.column_stack([V[n] if n in V else np.mean([V[x] for x,_ in path(n[:3],n[3:],list(V))],0) for n in PAIRS]);np.save(S+'/y25/fx/vol26_c.npy',W);print(list(V),W.shape,'zero share',(W==0).mean().round(4))

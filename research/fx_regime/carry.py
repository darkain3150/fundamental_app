"""Does being good in 2025 say anything about 2026? Same cell (idea, side, way out, permission) in both years; no selection by hand. Control: 2025 with signals moved by 13 weeks, and 2026 moved by 7 weeks."""
import sys,numpy as np,pandas as pd
G=sys.argv[1] if len(sys.argv)>1 else ''
S='/tmp/claude-0/s/676557179081/scratchpad'
def T(d,sh):
    X=np.concatenate([np.load(f'{d}/cand_{G}{sh}_{i}.npy') for i in range(4)]);I=sum([pd.read_pickle(f'{d}/cand_{G}{sh}_{i}.pkl') for i in range(4)],[]);D=pd.DataFrame(I,columns='n f sg ex u c'.split());D['t']=X.mean(1)/(X.std(1)+1e-9)*X.shape[1]**.5;D['r']=X.sum(1)/(12 if X.shape[1]>220 else 9);return D
K=['n','f','sg','ex','u'];A,Ac,B,Bc=T(S+'/y25',0),T(S+'/y25',13),T(S,0),T(S,7);pd.to_pickle((A,B),S+f'/carry{G}.pkl')
for nm,a,b in(('REAL 2025 -> 2026',A,B),('moved 2025 -> 2026',Ac,B),('2025 -> moved 2026',A,Bc)):
    m=a.merge(b,on=K,suffixes=('','2'));o=[f'{nm:20s} cells {len(m)} rank corr {m.t.corr(m.t2,method="spearman"):+.3f}']
    for q in(.001,.01,.05):x=m[m.t>=m.t.quantile(1-q)];o.append(f'top {q:.1%}: 2025 t {x.t.mean():+.2f} -> 2026 t {x.t2.mean():+.2f}, positive {(x.t2>0).mean():.0%}')
    x=m;o.append(f'all: 2026 t {m.t2.mean():+.2f}, positive {(m.t2>0).mean():.0%}');print(' | '.join(o))
    for g,l in((['n','sg'],'idea+side'),(['u'],'permission'),(['ex'],'way out'),(['f','sg'],'family+side')):
        z=m.groupby(g)[['t','t2']].mean();print(f'      {l:12s} {len(z):4d} groups rank corr {z.t.corr(z.t2,method="spearman"):+.3f}  top tenth in 2025 -> 2026 mean t {z.t2[z.t>=z.t.quantile(.9)].mean():+.2f} vs all {z.t2.mean():+.2f}')

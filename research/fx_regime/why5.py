"""Is the fuel the crowded side? d = trade direction. mid = stretch AGAINST d (what would unwind), short = flow WITH d."""
import sys
from feat import *
stop,H=float(sys.argv[1]),int(sys.argv[2]);M=mkt();T,F,E=table(M,stop,H,4)
def ct(x,w):a=pd.Series(np.asarray(x)).groupby(np.asarray(w)).sum();return a.sum()/np.sqrt((a**2).sum())
Q=T.m.map(lambda m:(m-1)//3+1);T['pull']=T['chan_pos48']
pr=lambda k:f"{T.y[k].mean():+.2f} t{ct(T.y[k],T.w[k]):+.1f} n{k.sum()} "+'/'.join(f'{T.y[k&(Q==q)].mean():+.2f}' for q in(1,2,3))
print(f'== stop {stop} max {H}h, net R')
for mid in ('gap240','gap480','idx20'):
    s=-T[mid];b=pd.cut(s,[-9,-2,-1,0,1,2,9],labels=['<-2 (trend)','-2..-1','-1..0','0..1','1..2','>2 (unwind)'])
    for sh in ('gap24','gap72'):
        c=pd.cut(T[sh],[-9,-1,0,1,9],labels=['short against','weak against','weak with','short with']);print(mid,sh);print(pd.DataFrame({j:{i:pr((b==i)&(c==j)) for i in b.cat.categories} for j in c.cat.categories}).to_string())
u=(-T.gap480>1.5);print('\ninside unwind side (20d gap against > 1.5):',pr(u))
for f in F+E:
    if f in('gap480','rank480'):continue
    x=T[f];a,b=x[u].quantile([.25,.75]);print(f'{f:18s} low {pr(u&(x<=a)):58s} high {pr(u&(x>=b))}')

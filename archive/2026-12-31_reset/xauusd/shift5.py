"""T019 日次の材料だけを日付ごとずらして同じ手順を動かし、口座の損益の合計を比べる(材料が効いたのか、執行と相場の上昇だけか)。"""
import sys,io,contextlib
from box5b import *
from feat5 import daily
with contextlib.redirect_stdout(io.StringIO()): b,G=setup()
F=b.F;G={**G,**feats5(b.A,F)};rg=F['rng']
for k,x in(('uws','uw'),('lws','lw')): G[k]=lambda k_,x=x:rm(F[x]*rg,k_,'sum')/rm(rg,k_,'sum')
d=daily(b.A.D);names=set(d)-{'GC1','GC5','GC20'};U=[x for x in L5 if any(re.search(rf'\b{n}\b',x[4]) for n in names)];day=pd.DatetimeIndex(F['day'])
for s in map(int,sys.argv[1:]):
    q=d.copy()
    if s:
        k=d.index>='2022-12-01'
        for n in names: q.loc[k,n]=np.roll(d.loc[k,n].values,s)
    q=q.reindex(day);H={**G,**{n:q[n].values.astype(float) for n in names}};T,_=table(b,U,[run_one(b,H,x) for x in U]);g=T.groupby('売買')
    print(s,'仮説',len(U),{k:(round(v.計.sum(),1),int(v.回数.sum()),round(v.計.sum()/v.回数.sum(),3)) for k,v in g},flush=True)

"""T020 前日の量の分布の形だけを別の日のものに差し替え、同じ手順を動かした損益の合計を比べる(量の情報が効いたのか、値段と相場の上昇だけか)。"""
import sys,io,contextlib
from box6b import *
nm='vpoc vval vvah vp2 vr2 vthin vtr vpoc2 vah2 val2 vsh vw_ vmg pup pdn ovl nku nkd fab fbe fbD oz F_up'.split();U=[x for x in L6 if any(re.search(rf'\b{n}\b',x[4]) for n in nm)]
for s in map(int,sys.argv[1:]):
    with contextlib.redirect_stdout(io.StringIO()): b,G=G6(s)
    T,_=table(b,U,[run_one(b,G,x) for x in U]);print(s,'仮説',len(U),{k:(round(v.計.sum(),1),int(v.回数.sum()),round(v.計.sum()/v.回数.sum(),3)) for k,v in T.groupby('売買')},flush=True)

"""T021 銀・ドル円の値を別の日の同じ時刻のものに差し替え、同じ手順を動かした損益の合計を比べる。"""
import sys,io,contextlib
from box7 import *
Y=[x for x in L7 if x[1]=='円建て'];Z=[x for x in L7 if x[1]=='金銀比']
with contextlib.redirect_stdout(io.StringIO()): b,G0=G6()
for s in map(int,sys.argv[1:]):
    G={**G0,**feats7(b.A,b.F,G0,s)}
    for nm,U in(('円建て',Y),('金銀比',Z)): T,_=table(b,U,[run_one(b,G,x,cap=CAP) for x in U]);print(s,nm,len(U),{k:(round(float(v.計.sum()),1),int(v.回数.sum())) for k,v in T.groupby('売買')},flush=True)

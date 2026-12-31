"""T023 「いつもの」値だけを別の日のものに差し替え、同じ手順の損益を比べる。引数=ずらす営業日。"""
import io,contextlib
from box9 import *
with contextlib.redirect_stdout(io.StringIO()): base=G8()
for s in map(int,sys.argv[1:]):
    b,G=G9(s,base);T,_=table(b,L9,[run9(b,G,x) for x in L9]);print(s,{k:(round(float(v.計.sum()),1),int(v.回数.sum())) for k,v in T.groupby('売買')},{k:round(float(v.計.sum()),1) for k,v in T.groupby(['考え方','売買'])},flush=True)

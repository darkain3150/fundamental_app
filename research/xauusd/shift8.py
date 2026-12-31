"""T022 建玉の状態だけを別の日の同じ時刻のものに差し替え、同じ手順の損益を比べる。取り出しの比較用に、合図の時点の状態も保存する。"""
import sys,io,contextlib
from box8 import *
with contextlib.redirect_stdout(io.StringIO()): base=G7()
for s in map(int,sys.argv[1:]):
    b,G=G8(s,base);T,_=table(b,L8,[run_one(b,G,x,cap=CAP) for x in L8]);print(s,{k:(round(float(v.計.sum()),1),int(v.回数.sum())) for k,v in T.groupby('売買')},{k:round(float(v.計.sum()),1) for k,v in T.groupby(['考え方','売買'])},flush=True)
    pickle.dump({k:G[k] for k in [q+z for z in 'BS' for q in('g','q','k3','rr','n','mx')]},open(S+f'st8_{s}.pkl','wb'))

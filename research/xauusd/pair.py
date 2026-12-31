"""買いと売りを1つの決まりとして持った時の年率シャープ(時価、日ごと)。port9.py の後に使う"""
import pandas as pd,r7,port9
X=pd.read_parquet(r7.D+'port9.pq')
for k in sorted({c.rsplit('・',1)[0] for c in X}):
    c=[x for x in(k+'・買',k+'・売') if x in X]
    if len(c)==2: y=X[c].sum(axis=1);print(k,{s:round(port9.sh(y[a:b]),2) for s,(a,b) in port9.SEG.items()})

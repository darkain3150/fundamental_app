from slow import *;from base import PAIRS
x=W_=full['NOK'].diff(1).shift(-1) if 0 else full['NOK'].diff(1);r=x.rolling(60,min_periods=30);yr=np.asarray(ix.year);C=L.diff(3).shift(-3)
for nm,on in(('NOK up',x>r.quantile(.95).shift()),('NOK down',x<r.quantile(.05).shift())):
    for a,b in((2002,2012),(2013,2023),(2024,2024),(2025,2025),(2026,2026)):
        k=on.to_numpy()&(yr>=a)&(yr<=b);v=(C-C.mean())[k];print(nm,a,b,k.sum(),'bp next 3d:',' '.join(f'{c} {v[c].mean()*1e4:+.0f}(t{v[c].mean()/v[c].std()*k.sum()**.5:+.1f})' for c in C8))

"""T021 損切り幅の上限(4ATR)が、4〜6巡目の仮説でどれだけ合図を捨てていたか。上限10ATRと比べる。"""
from box7 import *
from logics5 import L5
from feat5 import feats5
b,G=G7();F=b.F;G={**G,**feats5(b.A,F)};rg=F['rng'];G['uws']=lambda k:rm(F['uw']*rg,k,'sum')/rm(rg,k,'sum');G['lws']=lambda k:rm(F['lw']*rg,k,'sum')/rm(rg,k,'sum')
for nm,L_ in(('4巡目',L4),('5巡目',L5),('6巡目',L6)):
    Q=[]
    for cp in(4.,10.): T,D_=table(b,L_,[run_one(b,G,x,cap=cp) for x in L_]);Q.append(T);D_.to_pickle(S+f'cap{int(cp)}_{nm[0]}.pkl')
    for s in '買売': print(nm,s,*[f'上限{c}: 合図{int(T[T.売買==s].合図.sum())} 回数{int(T[T.売買==s].回数.sum())} '+' '.join(f'{T[T.売買==s][y].sum():+.1f}' for y in('y23','y24','y25','計')) for c,T in zip((4,10),Q)],'| 半分以上捨てていた仮説',int((Q[0][Q[0].売買==s].回数<.5*Q[1][Q[1].売買==s].回数).sum()),flush=True)

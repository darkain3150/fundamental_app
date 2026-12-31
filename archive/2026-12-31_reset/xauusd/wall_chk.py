"""T032 点検: 既存の仮説に同じ形があったかと、16本の「余地での見送り」を同数の無作為な見送り2000通りと比べる。XAU_TF=15"""
import re,importlib
from box12 import *
Q=r'\b(ph|pl|pwh|pwl|h5|l5|dh20|dl20|r50|Qsh1|Qsl1|Qsh2|Qsl2|wH|wL|Qh|Ql|zh1|zl1|vvah|vval)\b';n=en=ex=0
for i,(m,nm) in enumerate([('logics','L'),('logics2','L2'),('logics3','L3')]+[(f'logics{j}',f'L{j}') for j in range(4,12)]):
    for x in getattr(importlib.import_module(m),nm):
        x=(x[0],)+tuple(x[2:]) if i==0 else tuple(x);n+=1;en+=bool(re.search(Q,x[4]));ex+=bool(re.search(Q,x[8] or ''))
print('全',n,'上位の水準: 入り口',en,'可変決済',ex)
M=Free();G=prep(M);g=np.random.default_rng(320);R=lambda r:(r[:,3]-.4)/(r[:,4]+.4)
for sd in 'BS':
    A=[];K=0
    for x in L12:
        if x[0]!=sd: continue
        r=play(M,G,x)[0];f=play(M,G,x,0,True)[0];A.append((R(r),R(f)))
    a=sum(u.sum() for u,_ in A)/sum(len(u) for u,_ in A);b=sum(v.sum() for _,v in A)/sum(len(v) for _,v in A);N=sum(len(u) for u,_ in A)
    z=np.array([sum(g.choice(v,min(len(u),len(v)),replace=False).sum() for u,v in A)/N for _ in range(2000)])
    print(sd,'見送り後1回R',round(a,3),'見送らない',round(b,3),'回数',N,sum(len(v) for _,v in A),'無作為の見送り 中央',round(np.median(z),3),'上位5%',round(np.quantile(z,.95),3),'実際以上の割合',round((z>=a).mean(),3))

"""点検: 力のない世界に1つの本物(年率約1.5)を仕込み、その系統の研究だけが、見ていない側でも良くなるか"""
import numpy as np,loop,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
loop.setup();r=np.random.default_rng(3);f='市場構造';t=int(loop.TF[f][4]);print('仕込む所',loop.J['T'][t//2],'上下'[t%2])
for S,s in((loop.A,11),(loop.B,12)):
    ok=S.N>0;x=(S.r0-np.mean(S.r0[ok]/S.N[ok])*S.N)*np.random.default_rng(s).choice([-1.,1.],S.nd)[S.di];g=dict(t=t,t2=0,k2=0,c=[],s=1,e=[-1,16,0,0,0,0,0]);S.run(g,True);h=S.w_>0;S.r0=x+.0052*S.N*h;S.world(0);y,n=S.run(g);print('仕込んだ形の費用後',S.whole(y).__round__(2),n)
def go(a): o,_,_=loop.study(a);return a[1]['系統'],o['r'],[(d['tr'],d['ir']) for d in o['d'] if d]
b=dict(場面の数=1,場面の種類='混ぜる',先の出来事=0,終わり方='混ぜる',向き='両方',試す数=1500,残す数=5);J=[(i,dict(b,系統=s),50+i,0) for i,s in enumerate([f]*4+['オシレーター','値幅','ローソク足','混ぜる'])]
with ProcessPoolExecutor(4,mp.get_context('fork')) as P: [print(x) for x in P.map(go,J)]

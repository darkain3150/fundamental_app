"""点検: 元の計算(mine/lexrun4.walk2 と cells.parts)との一致、候補2の値、先読み、仕込んだ本物を見つけるか。使い方: test_loop.py"""
import time,numpy as np,loop,engine
t=time.time();loop.setup();A,B=loop.A,loop.B;import cells,lexrun4
print('候補2 B',B.parts(B.c).round(2),'A',A.parts(A.c).round(2),'5分遅れ',loop.BL.parts(loop.BL.c).round(2),'きっかけ',len(loop.OT),'場面',len(loop.OF))
r=np.random.default_rng(1);bad=0;k=0;q0=0.;cut=0
for S in(A,B):
    w=np.zeros(len(S.x))
    for _ in range(150):
        c=loop.rand(r);g=loop.fresh(r,c);y,n=S.run(g,True);p=S.w_.copy();e=g['e'];sg=S.T[g['t']].copy()
        for f in g['c']: sg&=S.F[f]
        q=S.Q[2*e[0]+(g['s']<0)].copy() if e[0]>=0 else S.off.copy()
        if e[6] and g['c']: q|=~S.F[g['c'][0]]
        if g['k2']:
            i=np.arange(len(sg));l=np.r_[-10**9,np.maximum.accumulate(np.where(S.T[g['t2']],i,-10**9))[:-1]];s0=np.r_[0,np.maximum.accumulate(np.where(np.r_[False,S.b[1:]!=S.b[:-1]],i,0))[1:]];sg&=(i-l<=g['k2'])&(l>=s0)
        z=lexrun4.walk2(sg,q,float(g['s']),e[1],*map(float,e[2:6]),S.x,S.N,S.st,S.b,w);a=np.zeros(S.nd);b=np.zeros(S.nd);cells.parts(w,S.dO,S.fin,S.N,np.zeros(len(w),bool),S.b,np.zeros(3),S.di,engine.COST,a,b);bad+=int(not np.allclose(a-b,y,atol=1e-9)) ;bad+=int(z[0]!=n.sum());k+=1
        m=len(w)//2;S2=engine.Side.__new__(engine.Side);S2.__dict__.update(S.__dict__);S2.w_=np.zeros(m);[setattr(S2,v,getattr(S,v)[:m]) for v in('x','N','st','b','dO','fin','di','off','on','live')];S2.T=S.T[:,:m];S2.F=S.F[:,:m];S2.Q=S.Q[:,:m];S2.TI=[v[v<m] for v in S.TI]
        if k%10==0: S2.run(g,True);cut+=int((S2.w_!=p[:m]).any())
print('元の計算との食い違い',bad,'/',k,'途中で切ると変わる',cut,'秒',round(time.time()-t,1))
u=time.time();c=loop.rand(r);[A.run(loop.fresh(r,c)) for _ in range(500)];print('1本の秒(A)',round((time.time()-u)/500,5))

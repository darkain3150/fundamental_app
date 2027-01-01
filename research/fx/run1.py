"""1巡目: 12の考え方を、費用前・費用後で測る。使い方: run1.py A|B。結果は $XAU_WORK/fxd/r1_側.npz"""
import sys,numpy as np,fx,ideas
side=sys.argv[1];B=fx.Box(side);Y,G,C,W={},{},{},{}
print('広がり(pips 中央・90%点)',{c:[tuple(round(float(x),2) for x in v[y]) for y in sorted(v)][::4] for c,v in B.spr.items()});print('約定できる節目',B.live.mean(0).round(3),'片道の費用(1e-4)',(np.median(B.cost,0)*1e4).round(2))
for k,f in ideas.ALL.items():
    w=ideas.size(B,f(B));g,c,r=B.account(w,parts=True);Y[k]=(g-c+r).sum(1);G[k]=g.sum(1);C[k]=c.sum(1);W[k]=w
    print(k,ideas.NAME[k],'費用前',B.sr(G[k]),'費用後',B.sr(Y[k]),'費用の年率',round(float(c.sum(1)[B.wk].mean()/(g.sum(1)[B.wk].std()+1e-15)*fx.YR),2),'金利',round(float(r.sum(1)[B.wk].mean()/(g.sum(1)[B.wk].std()+1e-15)*fx.YR),2),'通貨買い側',B.sr(B.account(np.maximum(w,0))),'売り側',B.sr(B.account(np.minimum(w,0))),flush=True)
K=list(Y);np.savez(fx.W+f'fxd/r1_{side}.npz',Y=np.stack([Y[k] for k in K]),G=np.stack([G[k] for k in K]),C=np.stack([C[k] for k in K]),K=K,day=B.ud,db=B.db,wk=B.wk)

"""128巡目: 値動きの性質で、続く側と戻る側を切り替える。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,cells,ext124 as E
from score import Box
L=920;Q=5520;PN=('揺れの比1日','揺れの比4時間','まっすぐさ','値幅の大きさ','荒れの増減','平均からの離れ');KS=(8,46,230,920)
def sigs(x,N):
    """1つの続いた期間の値段から、節目ごとの持ち高(値幅で割る前)を24個返す"""
    s=pd.Series(x.astype(float));n=pd.Series(np.where(N>0,N,np.nan).astype(float));d=s.diff();v=lambda k:(s.diff(k)**2).rolling(L).mean()/k
    P=[v(46)/v(1),v(8)/v(1),s.diff(L).abs()/d.abs().rolling(L).sum(),n/n.rolling(Q,min_periods=Q//2).mean(),(d**2).rolling(230).mean()/v(1),(s-s.rolling(Q,min_periods=Q//2).mean()).abs()/n]
    R=[p.replace([np.inf,-np.inf],np.nan).rolling(Q,min_periods=Q//2).rank(pct=True)*2-1 for p in P];o=[]
    for r in R:
        for k in KS:
            z=(s.diff(k)/(n*(k/46)**.5)).clip(-1,1)*r;j=min(k,46);i=np.arange(len(x))//j*j;o.append(np.nan_to_num(z.values[i]))
    return np.array(o)
def pos(x,N,b):
    W=np.zeros((24,len(x)))
    for q in np.unique(b): r=np.flatnonzero(b==q);W[:,r]=sigs(x[r],N[r])
    return W/np.where(N>0,N,1)*(N>0)
def rows(B,S):
    W=pos(B.x,B.N,B.b);r=np.flatnonzero(B.b==1);f=0
    for c in(7001,12345,len(r)-777): f+=int((~np.isclose(pos(B.x[r[:c]],B.N[r[:c]],B.b[r[:c]])[:,:c],W[:,r[:c]],atol=1e-12)).sum())
    print('先読みの食い違い',f,'持っている割合',(W!=0).mean(1).round(2).min(),'買いの割合',((W>0).sum(1)/(W!=0).sum(1)).round(2))
    G=[];K=[]
    for w in W: g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,E.C,g,k);G.append(g);K.append(k)
    G=np.array(G);K=np.array(K);D=[B.wk&(B.db==i) for i in range(3)];c=np.array([[K[j][d].mean()/G[j][d].std()*252**.5 for d in D] for j in range(24)])
    print('費用の年率シャープ(4時間・1日・5日・20日)',[c[i::4].mean().round(2) for i in range(4)]);return G,K,W
if __name__=='__main__': E.rows=rows;E.run({(p,f'{k}本'):0 for p in PN for k in KS})

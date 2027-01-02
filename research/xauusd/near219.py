"""219巡目: 直前12か月だけで選ぶ方法と、それまで全部で選ぶ方法。決めごとは TICK_RESULTS.md。使い方: near219.py 形の数"""
import sys,os;NF=int(sys.argv[1]);H=os.path.dirname(os.path.abspath(__file__));sys.argv=['x'];sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np,pandas as pd,now,loop
from concurrent.futures import ProcessPoolExecutor
def job(a):
    sd,n=a;r=np.random.default_rng(21900+sd);Y=[];S=[];tr=0
    while len(Y)<n and tr<40*n:
        tr+=1;g=loop.fresh(r,loop.rand(r));y,c=loop.A.run(g)
        if c.min()<10: continue
        z,d=loop.B.run(g)
        if d.min()<10: continue
        Y.append(np.r_[y[loop.A.wk],z[loop.B.wk]].astype('f4'));S.append(g['s'])
    return np.array(Y),np.array(S)
if __name__=='__main__':
    loop.setup();D=pd.to_datetime(np.r_[np.unique(loop.A.day)[loop.A.wk],np.unique(loop.B.day)[loop.B.wk]],unit='D');assert D.is_monotonic_increasing
    with ProcessPoolExecutor(3) as Q: o=list(Q.map(job,[(i,NF//12) for i in range(12)]))
    Y=np.concatenate([x[0] for x in o]);G=np.concatenate([x[1] for x in o]);print('形',Y.shape,'日',D[0].date(),D[-1].date(),'買い',int((G>0).sum()),flush=True)
    sh=lambda X:X.mean(1)/(X.std(1)+1e-9)*252**.5;q0=pd.date_range('2023-01-01','2025-10-01',freq='QS');yr=lambda v:v.mean()/v.std()*252**.5
    SC=[]
    for a in q0:
        p=np.flatnonzero(D<a);h=len(p)//2;n=Y[:,np.flatnonzero((D<a)&(D>=a-pd.DateOffset(months=12)))];X=Y[:,p];m=(X!=0).sum(1)>=10;m&=(n!=0).sum(1)>=10;SC.append((m,X.std(1)+1e-9,dict(近=sh(n),全=sh(X),半=np.minimum(sh(X[:,:h]),sh(X[:,h:])))))
    for nm,g in(('全部',G!=0),('買い',G>0),('売り',G<0)):
        R={k:[] for k in('近','全','半','無作為')};dd=[];mix=[]
        for a,(m,sd,s) in zip(q0,SC):
            t=np.flatnonzero((D>=a)&(D<a+pd.DateOffset(months=3)));ok=np.flatnonzero(m&g);N=max(1,len(ok)//100);Z=Y[:,t];dd.append(t)
            for k in s: i=ok[np.argsort(-s[k][ok])[:N]];R[k].append((Z[i]/sd[i,None]).mean(0));k=='近' and mix.append((G[i]>0).mean())
            R['無作為'].append((Z[ok]/sd[ok,None]).mean(0))
        t=np.concatenate(dd);d=D[t];V={k:np.concatenate(v) for k,v in R.items()};L=len(t);r=np.random.default_rng(219);H_=np.array([(r.integers(0,L-20,L//21+1)[:,None]+np.arange(21)).ravel()[:L] for _ in range(1000)])
        print(nm,'| 年率 23・24・25年/通し',{k:[round(float(yr(v[d.year==y])),2) for y in(2023,2024,2025)]+[round(float(yr(v)),2)] for k,v in V.items()},'近の買いの割合',round(float(np.mean(mix)),2))
        for k in('全','半'): x=V['近']-V[k];b=x[H_].mean(1);print('   近-'+k,'日の平均の差(揺れ1の形の%)',round(float(x.mean()*100),2),'5〜95%',(np.percentile(b,[5,95])*100).round(2),'勝った四半期',sum(float((R['近'][i]-R[k][i]).mean())>0 for i in range(12)),'/12')

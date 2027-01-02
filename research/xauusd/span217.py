"""217巡目: 2021-10〜2022年を選ぶ条件に入れた影響。決めごとは TICK_RESULTS.md。使い方: span217.py 形の数"""
import sys,os;NF=int(sys.argv[1]);H=os.path.dirname(os.path.abspath(__file__));sys.argv=['x'];sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np,now,loop
from concurrent.futures import ProcessPoolExecutor
def job(a):
    sd,n=a;r=np.random.default_rng(21700+sd);P=[];Y=[];Sg=[];tr=0
    while len(P)<n and tr<40*n:
        tr+=1;g=loop.fresh(r,loop.rand(r));y,c=loop.A.run(g)
        if c.min()<10: continue
        z,d=loop.B.run(g)
        if d.min()<10: continue
        P.append(np.r_[loop.A.parts(y),loop.B.parts(z)]);b=z[loop.B.wk];Y.append((b/(b.std()+1e-12)).astype('f4'));Sg.append(g['s'])
    return np.array(P),np.array(Y),np.array(Sg),tr
if __name__=='__main__':
    loop.setup()
    with ProcessPoolExecutor(3) as Q: o=list(Q.map(job,[(i,NF//12) for i in range(12)]))
    P,Y,G=(np.concatenate([x[i] for x in o]) for i in range(3));print('形',len(P),'試した',sum(x[3] for x in o),'期間の平均',P.mean(0).round(2),'プラスの割合',(P>0).mean(0).round(3))
    a=(P[:,1:]>0).all(1);print('2023・24・25が全部プラス',int(a.sum()),f'{a.mean()*100:.2f}%','うち21-22がマイナス',int((a&(P[:,0]<=0)).sum()),f'{(P[a,0]<=0).mean()*100:.0f}%','(全体では',f'{(P[:,0]<=0).mean()*100:.0f}%)')
    D=Y.shape[1];r=np.random.default_rng(217);h=np.zeros((1000,D),int)
    for i in range(1000): h[i]=(r.integers(0,D-20,D//21+1)[:,None]+np.arange(21)).ravel()[:D]
    f=lambda v:v.mean(-1)/v.std(-1)*252**.5
    yB=loop.B.parts;cut=int((loop.B.P[0][loop.B.wk]).sum())
    for s,m in(('全部',G!=0),('買い',G>0),('売り',G<0)):
        for q in(.01,.05):
            p,y=P[m],Y[m];n=max(1,int(len(p)*q));top=lambda v:np.argsort(-v)[:n];T=dict(甲=top(p[:,:2].min(1)),乙=top(p[:,1]));x={k:y[i].mean(0) for k,i in T.items()};d=np.array([y[T[k]][:,:].mean(1)*252**.5 for k in T]).mean(1);b=(x['乙']-x['甲'])[h].mean(1)*252**.5
            t2=dict(丙=top(p[:,1:3].min(1)),丁=top(p[:,2]));print(s,f'上位{q:.0%}({n})','| 2024〜25年の形の平均 甲',d[0].round(2),'乙',d[1].round(2),'差',(d[1]-d[0]).round(2),'5〜95%',np.percentile(b,[5,95]).round(2),'| 束 甲',f(x['甲']).round(2),'乙',f(x['乙']).round(2),'| 2025年 丙',p[t2['丙'],3].mean().round(2),'丁',p[t2['丁'],3].mean().round(2),'全体',p[:,3].mean().round(2))

"""27巡目: 夜の買いを、日をまたがない形・夜だけ・元の組の向きに合わせる形に変える。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r15,r21,r25,acct11 as a
from r26 import *
def wt(j=0,cross=False,sell=-1.,dr=None):
    w=want(j,1.,sell).copy()
    if not cross: w[(mn>=1015)&(mn<1110)]=0
    if dr is not None:   # 建てる足での元の組の向き(その足が始まる前の節目)。同じ持ち高の間は変えない
        s=np.append(True,w[1:]!=w[:-1]);x=np.where(dr*w<0,.5,1.);g=np.maximum.accumulate(np.where(s,np.arange(len(w)),0));w=w*x[g]
    return w
def go(w): return sim(w,O,H,L,C,ST,NN,200.)
def off2(x): j,sell=x;y=r25.day(go(wt(j,False,sell))[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    R0,W0,o0=base();i=np.searchsorted(ts,r23.TS,side='right')-1;dr=np.where(i>=0,np.sign(o0)[np.maximum(i,0)],0);s0=cut(r15.day(R0)).std()
    F={'①元':wt(cross=True),'②またがない':wt(),'③またがない・夜だけ':wt(sell=0.),'④②+向き':wt(dr=dr)}
    with ProcessPoolExecutor(4) as P:
        for sell,nm in((-1.,'②'),(0.,'③')): T=np.array(list(P.map(off2,[(j,sell) for j in range(288)],chunksize=12)));print(nm,'時刻の順位 選ぶ',round((T[1:,0]<T[0,0]).mean()*100,1),'全期間',round((T[1:,1]<T[0,1]).mean()*100,1),'中央',np.median(T,0).round(2),'前後30分 全',T[range(-6,7),1].round(2))
        for nm,w in F.items():
            r,b,o,k=go(w);R1,W1=grid(r,b);s1=cut(r15.day(R1)).std();j=np.minimum(np.searchsorted(TE,ts,side='right')-1,len(o)-1);print('####',nm,'入った',k,f(r15.day(R1)),'元の組との相関',round(cut(r15.day(R1)).corr(cut(r15.day(R0))),2));ok=[]
            v=cut(r15.day(R0/s0+R1/s1)).std()*252**.5
            for rate in(0,.03,.06):
                c0,c1=swap(o0,rate),swap(o[j],rate) if nm=='①元' else 0.;R=(R0+c0)/s0+(R1+c1)/s1;W=(W0+c0)/s0+(W1+c1)/s1;D=a.day(R[:,None],W[:,None],np.ones(1)/v);X=pd.DataFrame(P.map(r21.cell,[(D.r.values,D.l.values,D.index,t,fl,1,3.5) for fl,t in itertools.product((0.,.2,.35),(16,18,20,22,24))]));print('スワップ年',rate,f(r15.day(R)));print(X[['揺れ','下限','到達','失格','年回数','やり直し失格','並替失格','並替中央月','通過']].to_string(),flush=True);ok.append((X.通過=='★').values.reshape(3,5))
            A=np.all(ok,0);print('3つのスワップの全部で通る',A.sum(),'隣り合う3つ',any(q[m:m+3].all() for q in A for m in range(3)),flush=True)
    print('終了')

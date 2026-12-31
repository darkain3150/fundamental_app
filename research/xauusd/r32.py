"""32巡目: 昼は夜の動きに続く。境目の時刻の実際のスプレッド。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,tk,r15,r25
from r26 import *
def legs(j=0):
    w=want(j);c=np.append(True,w[1:]!=w[:-1]);s=np.where(c)[0];return np.cumsum(c)-1,s,w[s]>0
def prev(s): return np.append(0,np.sign(C[s[1:]-1]-O[s[:-1]]))
def go(k,j=0,sf=0):
    l,s,nt=legs(j);x=prev(s);x=np.concatenate([np.zeros(2*sf),x[:-2*sf]]) if sf else x
    d=np.where(nt,0.,x) if k==1 else (np.where(nt,1.,x) if k==2 else np.where(nt,1.,np.minimum(x,0)))
    return sim(d[l],O,H,L,C,ST,NN,200.)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
def spr(fn):
    t,a,b,_,_=tk.load(fn);out=[];d0=pd.to_datetime(t[0],unit='ms').normalize()
    for d in pd.date_range(d0,periods=8):
        for hm in('08:20','13:30','18:30'):
            T=pd.Timestamp(f'{d.date()} {hm}',tz='America/New_York').tz_convert('UTC').value//10**6;i,j=np.searchsorted(t,[T,T+30000])
            if j>i: out.append((d.year,hm,float(np.mean(a[i:j]-b[i:j]))/100,float(a[i]-b[i])/100))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P:
        X=pd.DataFrame(sum(P.map(spr,tk.weeks('2022-01-01')),[]),columns=['年','時刻','平均','最初']);print('実際のスプレッド(pips) 中央・95%点');print(X.groupby(['時刻','年']).平均.agg(['median',lambda v:v.quantile(.95),'size']).round(1).to_string())
        R0,_,_=base();r,b,o,_=run();n=lambda R:R/cut(r15.day(R)).std();R1=grid(r,b)[0];print('今の組',f(r15.day(n(R0)+n(R1))))
        for k,nm in((1,'昼に続ける'),(2,'夜買い・昼は夜の向き'),(3,'夜買い・夜に下げた日だけ昼売り')):
            r,b,o,c=go(k);y=r25.day(r);A=np.array(list(P.map(sc,[(k,0,s) for s in range(201)],chunksize=10)));T=np.array(list(P.map(sc,[(k,j) for j in range(288)],chunksize=12)));q=lambda Z,m:round((Z[1:,m]<Z[0,m]).mean()*100,1);nb=T[range(-6,7),1];g=f(y);ok=g['選1']>0 and g['選2']>0 and q(A,0)>=95 and q(T,0)>=95 and (nb>0).all()
            print(nm,'建てた',c,g,'\n   条件の順位(選・全)',q(A,0),q(A,1),'時刻の順位',q(T,0),q(T,1),'前後30分 全',nb.round(2),'★選' if ok else '');print('   入れ替えた組',f(r15.day(n(R0)+n(grid(r,b)[0]))),flush=True)
    print('終了')

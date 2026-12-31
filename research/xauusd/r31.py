"""31巡目: 夜と昼の引っ張り合い。直前の区間の動きで、次の区間の向き・休みを決める。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25
from r26 import *
W0=want();leg=np.cumsum(np.append(True,W0[1:]!=W0[:-1]))-1;s=np.where(np.append(True,W0[1:]!=W0[:-1]))[0];nt=W0[s]>0   # nt: 夜の区間
mv=np.append(np.nan,(C[s[1:]-1]-O[s[:-1]]));pr=np.nan_to_num(np.sign(mv))   # 直前の区間の動きの向き(建てる足より前だけ)
def wants(k,x):
    d=np.zeros(len(s))
    if k==1: d=np.where(nt,-x,0)
    if k==2: d=np.where(~nt,-x,0)
    if k in(3,5): d=np.where(nt&(x<0),1,d)
    if k in(4,5): d=np.where(~nt&(x>0),-1,d)
    return d
def go(k,x):
    # 区間ごとに必ず建て直す(同じ向きが続いても境目で閉じる形はないので、向きが変わらない場合は持ち続ける)
    return sim(wants(k,x)[leg].astype(float),O,H,L,C,ST,NN,200.)
def sc(a):
    k,j=a;x=np.concatenate([np.zeros(2*j),pr[:-2*j]]) if j else pr;y=r25.day(go(k,x)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    print('区間',len(s),'夜',nt.sum(),'昼に下げた',(pr[nt]<0).mean().round(3),'夜に上げた',(pr[~nt]>0).mean().round(3));R0,_,_=base();r,b,o,_=run();R1,_=grid(r,b);n=lambda R:R/cut(r15.day(R)).std();B=n(R0)+n(R1);print('今の組',f(r15.day(B)))
    with ProcessPoolExecutor(4) as P:
        for k,nm in((1,'夜に戻す'),(2,'昼に戻す'),(3,'昼に下げた日だけ夜に買う'),(4,'夜に上げた日だけ昼に売る'),(5,'3と4')):
            r,b,o,c=go(k,pr);y=r25.day(r);g=f(y);T=np.array(list(P.map(sc,[(k,j) for j in range(201)],chunksize=10)));q=(T[1:,0]<T[0,0]).mean();ok=g['選1']>0 and g['選2']>0 and q>=.95;print(nm,'建てた',c,g,'条件の順位 選ぶ',round(q*100,1),'全期間',round((T[1:,1]<T[0,1]).mean()*100,1),'比較の中央',np.median(T[1:],0).round(2),'★選' if ok else '')
            if ok: X=grid(r,b)[0];print('   入れ替えた組',f(r15.day(n(R0)+n(X))),'足した組',f(r15.day(B+n(X))),flush=True)
    print('終了')

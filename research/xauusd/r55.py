"""55巡目: 元の組と③を1つの持ち高にまとめ、同じ向きに重なる時の大きさを変える。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25
from r51 import *
A,B=b0(),n3();s0,s3=cut(r15.day(grid(A[0],A[1])[0])).std(),cut(r15.day(grid(B[0],B[1])[0])).std();a_,b_=A[2]/s0,B[2]/s3;SM=a_+b_;same=a_*b_>0
FM={0:SM,1:np.where(same,np.sign(a_)*np.maximum(abs(a_),abs(b_)),SM),2:np.where(same,np.sign(a_)*np.hypot(a_,b_),SM)};FC={k:np.where(same,FM[k]/np.where(SM==0,1,SM),1.) for k in(1,2)}
def ev(w): r,b,o=walk(w,O,H,L,C,ST,200.);return r+carry(o),b+carry(o),o
def sc(a): k,j=a;m=276*j;q=FC[k];q=np.concatenate([np.ones(m),q[:-m]]) if m else q;return sh(r25.day(ev(SM*q)[0]))
if __name__=='__main__':
    T=grid(A[0]+carry(A[2]),A[1])[0]/s0+grid(B[0]+carry(B[2]),B[1])[0]/s3;print('別々に払う今の組',f(r15.day(T)),'重なる足の割合',round(float(same.mean()),3),'反対の割合',round(float((a_*b_<0).mean()),3));G={}
    with ProcessPoolExecutor(4) as P:
        for k,nm in((0,'まとめるだけ'),(1,'大きい方だけ'),(2,'2乗の和の平方根')):
            r,b,o=ev(FM[k]);g=G[k]=f(r15.day(grid(r,b)[0]));y=r25.day(r);p=0
            if k: X=np.array(list(P.map(sc,[(k,j) for j in range(101)],chunksize=5)));p=(X[1:]<X[0]).mean()
            print(nm,g,'最悪の日(揺れの何倍)',round(float((y/y.std()).min()),2),'順位',round(p*100),'★' if k and all(g[z]>G[0][z] for z in('選1','選2','全')) and sum(g[z]>G[0][z] for z in('確1','確2','最後'))>=2 and p>=.95 else '',flush=True)
    print('終了')

"""51巡目: 政策金利をスワップとして引く。水曜の持ち越しを避ける。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r10,r15,r25,r32
from r47 import *
_u=(r23.ny+pd.Timedelta('7h')).tz_localize(None).normalize();_d=_u.values.astype('datetime64[D]').astype(int);NT=np.where(np.append(False,_d[1:]!=_d[:-1]),np.where(np.append(0,_u.dayofweek[:-1])==2,3,1),0)
RT=r10.fred('DFF').reindex(_u).values;assert np.isfinite(RT).all()
def carry(o,add=0.): return -np.append(0,np.maximum(o[:-1],0)*C[:-1])*NT*(np.append(0,RT[:-1])+add)/36500     # o: 値幅あたりの持ち高。買いだけ払う
def off(d): return (r23.ny.dayofweek.values==d)&(mn>=1010)&(mn<1115)
l_,s_,nt_=r32.legs();W3=np.where(nt_,1.,np.minimum(r32.prev(s_),0))[l_]
def n3(d=None): return sim(W3 if d is None else np.where(off(d)&(W3>0),0,W3),O,H,L,C,ST,NN,200.)[:3]
def b0(d=None): return walk(Q if d is None else np.where(off(d)&(Q>0),0,Q),O,H,L,C,ST,200.)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();G=lambda x,add=0.:grid(x[0]+carry(x[2],add),x[1])[0];A,B=b0(),n3();s0,s3=cut(r15.day(grid(A[0],A[1])[0])).std(),cut(r15.day(grid(B[0],B[1])[0])).std()
    T=lambda a,b,add=0.:f(r15.day(G(a,add)/s0+G(b,add)/s3))       # 重みはスワップなしの揺れで固定
    print('日またぎの数',NT.sum(),(NT==3).sum(),(NT==1).sum());print('スワップ0の今の組',f(r15.day(grid(A[0],A[1])[0]/s0+grid(B[0],B[1])[0]/s3)));t0=T(A,B);print('①基準の費用の今の組',t0,'上乗せ年1%・2%',T(A,B,1.)['全'],T(A,B,2.)['全'],'\n 元の組だけ',f(r15.day(G(A))),'\n ③だけ',f(r15.day(G(B))))
    X={}
    for k,nm in((2,'③だけ避ける'),(3,'元の組も避ける')):
        for d,q in((2,'水'),(0,'月'),(1,'火'),(3,'木')): X[k,q]=T(b0(d) if k==3 else A,n3(d));print(nm,q,X[k,q],flush=True)
        t=X[k,'水'];print('  ','★' if all(t[z]>t0[z] for z in('選1','選2','全')) and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 and all(t['全']>X[k,q]['全'] for q in '月火木') else '')
    print('終了')

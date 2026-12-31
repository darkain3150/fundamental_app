"""39巡目: 同じ時間帯の最近の値動きの向きに乗る。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25,r32
from r26 import *
K2=np.where((mn>=500)&(mn<810),1,0);K4=np.where((mn>=1110)|(mn<180),0,np.where(mn<500,1,np.where(mn<810,2,np.where(mn<1015,3,-1))));KH=np.where((mn>=1015)&(mn<1110),-1,mn//60)
F={'夜と昼・60回':(K2,60),'4つ・60回':(K4,60),'4つ・20回':(K4,20),'1時間・60回':(KH,60)}
def seg(K): c=np.append(True,K[1:]!=K[:-1]);s=np.where(c)[0];e=np.append(s[1:],len(K))-1;return np.cumsum(c)-1,s,e,K[s]
def cond(K,n,j=0,own=True):
    l,s,e,k=seg(K);m=np.where(NN[s]>0,(C[e]-O[s])/np.where(NN[s]>0,NN[s],1),np.nan);m[k<0]=np.nan;d=np.zeros(len(s))
    if own:
        for q in np.unique(k[k>=0]):
            i=np.where(k==q)[0];v=np.sign(pd.Series(m[i]).rolling(n,min_periods=n).sum().shift(1+j).values);d[i]=np.nan_to_num(v)
    else:
        i=np.where(k>=0)[0];w=n*len(np.unique(k[k>=0]));d[i]=np.nan_to_num(np.sign(pd.Series(m[i]).rolling(w,min_periods=w).sum().shift(1).values))
    return d[l]
go=lambda k,j=0,own=True:sim(cond(*F[k],j,own),O,H,L,C,ST,NN,200.)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);G3=n(grid(r3,b3)[0]);b=f(r15.day(n(R0)+G3));print('今の組',b)
    full=sim((K2==0).astype(float),O,H,L,C,ST,NN,0.)[0];P3=[sim((K4==q).astype(float),O,H,L,C,ST,NN,0.)[0] for q in(0,1,3)];print('費用0 夜を通した買い',f(r25.day(full)),'合計',round(full.sum(),2),'アジア・欧州・引け前',[round(x.sum(),2) for x in P3],'差(16:55〜18:30 など)',round(full.sum()-sum(x.sum() for x in P3),2))
    with ProcessPoolExecutor(4) as P:
        for k in F:
            r,q_,o,c=go(k);g=f(r25.day(r));t=f(r25.day(go(k,0,False)[0]));T=np.array(list(P.map(sc,[(k,j) for j in range(201)],chunksize=10)));p=(T[1:,0]<T[0,0]).mean();ok=g['選1']>max(0,t['選1']) and g['選2']>max(0,t['選2']) and p>=.95;R1=n(grid(r,q_)[0])
            print(k,'建てた',c,g,'\n   分けない形',t,'\n   順位',round(p*100,1),round((T[1:,1]<T[0,1]).mean()*100,1),'★選' if ok else '')
            if ok: print('   入れ替えた組',f(r15.day(n(R0)+R1)),'\n   足した組',f(r15.day(n(R0)+G3+R1)),flush=True)
    print('終了')

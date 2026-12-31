"""43巡目: 42巡目の2つの形の数値をならす。決めごとは TICK_RESULTS.md"""
import numpy as np,r42
from r42 import *
TH=(.25,.5,.75,1.);LN=(20,60,120)
def first(th):
    o=[];e=np.append(s[1:],len(C))
    for a_,z in zip(s,e):
        if mn[a_]<1110 or mn[a_]>1125 or not NN[a_]>0: continue
        k=a_+np.where(np.abs(C[a_:z]-O[a_])>=th*NN[a_])[0];x=a_+np.where((mn[a_:z]>=1015)&(mn[a_:z]<1110))[0];x=x[0] if len(x) else z
        if len(k)==0 or k[0]+1>=x or x>=len(C): continue
        i=k[0]+1;d=np.sign(C[k[0]]-O[a_]);b=i+np.where((C[i:x]-O[a_])*d<=0)[0];o.append((i,d,min(x,b[0]+1) if len(b) else x))
    return o
FS=[first(t) for t in TH];assert FS[1]==r42.FT
GS=[np.nan_to_num(np.sign(lag(g_,n))) for n in LN];YS=[np.nan_to_num(-np.sign(lag(y10,n))) for n in LN]
def add(L): X=[np.sum(z,0) for z in zip(*[(r,b,o,np.array(k)) for r,b,o,k in L])];return X[0]/len(L),X[1]/len(L),X[2]/len(L),int(X[3])
def one(ft_,j):
    w=np.zeros(len(C))
    for i,d,x in ft_:
        if x+276*j<len(C): w[i+276*j:x+276*j]=d
    return sim(w,O,H,L,C,ST,NN,200.)
def go(k,j=0): return add([one(z,j) for z in FS]) if k==1 else add([hold(np.where(g==y,g,0),j) for g,y in zip(GS,YS)])
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);B=n(R0)+n(grid(r3,b3)[0]);b=f(r15.day(B));c0=f(r25.day(add([hold(g) for g in GS])[0]));print('今の組',b,'\n比較用 金だけ',c0)
    with ProcessPoolExecutor(4) as P:
        for k,nm,m in((1,'最初の大きい動き',101),(2,'金と国債',201)):
            r,q_,o,c=go(k);g=f(r25.day(r));X=np.array(list(P.map(sc,[(k,j) for j in range(m)],chunksize=5)));p=(X[1:,0]<X[0,0]).mean();ok=g['選1']>0 and g['選2']>0 and p>=.95 and (k==1 or (g['選1']>c0['選1'] and g['選2']>c0['選2']));t=n(grid(r,q_)[0]);z=f(r15.day(B+t))
            print(nm,'建てた(合計)',c,g,'順位',round(p*100,1),round((X[1:,1]<X[0,1]).mean()*100,1),'今の組との相関',round(cut(r15.day(t)).corr(cut(r15.day(B))),2),'★選' if ok else '')
            if ok: print('   足した組',z,'★組' if z['全']>b['全'] and sum(z[q]>b[q] for q in('確1','確2','最後'))>=2 else '',flush=True)
    print('終了')

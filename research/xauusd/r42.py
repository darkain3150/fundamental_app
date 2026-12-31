"""42巡目: 金と国債の流れ、日の始まりからの最初の大きい動き。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r10,r15,r25,r32
from r26 import *
from numba import njit
SDN=(r23.ny+pd.Timedelta('5h30min')).normalize().tz_localize(None) if r23.ny.tz is not None else (r23.ny+pd.Timedelta('5h30min')).normalize()   # 18:30 で変わる日。日曜18:00〜18:30 だけの区間は、前の金曜のセッションに含める
key=SDN.values.astype('datetime64[D]').astype(int);key=np.where((key+4)%7==0,key-2,key);c_=np.append(True,key[1:]!=key[:-1]);l=np.cumsum(c_)-1;s=np.where(c_)[0];D=pd.DatetimeIndex(pd.to_datetime(key[s],unit='D'));g_=O[s].astype(float)
y10=r10.asof(r10.fred('DGS10'),3).reindex(D).values
def lag(v,n): return np.append(np.full(n,np.nan),v[n:]-v[:-n])
G=np.nan_to_num(np.sign(lag(g_,60)));Y=np.nan_to_num(-np.sign(lag(y10,60)));W1=np.where(G==Y,G,0)
def hold(w,j=0): w=np.concatenate([np.zeros(j),w[:-j]]) if j else w;return sim(w[l],O,H,L,C,ST,NN,200.)
def first():
    """日ごとの (入る足, 向き, 出る足)"""
    o=[];e=np.append(s[1:],len(C))
    for a_,z in zip(s,e):
        if mn[a_]<1110 or mn[a_]>1125 or not NN[a_]>0: continue       # 18:30 台に始まらない日は使わない
        k=a_+np.where(np.abs(C[a_:z]-O[a_])>=.5*NN[a_])[0];x=a_+np.where((mn[a_:z]>=1015)&(mn[a_:z]<1110))[0];x=x[0] if len(x) else z
        if len(k)==0 or k[0]+1>=x or x>=len(C): continue
        i=k[0]+1;d=np.sign(C[k[0]]-O[a_]);b=i+np.where((C[i:x]-O[a_])*d<=0)[0];o.append((i,d,min(x,b[0]+1) if len(b) else x))
    return o
FT=first()
def ft(j=0):
    w=np.zeros(len(C))
    for i,d,x in FT:
        if x+276*j<len(C): w[i+276*j:x+276*j]=d
    return sim(w,O,H,L,C,ST,NN,200.)
def sc(a): y=r25.day((hold(W1,a[1]) if a[0]==1 else ft(a[1]))[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);B=n(R0)+n(grid(r3,b3)[0]);b=f(r15.day(B));print('今の組',b,'\n日数',len(s),'買い・売り・なし',[(W1==v).sum() for v in(1,-1,0)],'金利なし',np.isnan(y10).sum(),'最初の動き',len(FT))
    c0=f(r25.day(hold(G)[0]));print('比較用 金だけ',c0)
    with ProcessPoolExecutor(4) as P:
        for k,nm,m in((1,'金と国債',201),(2,'最初の大きい動き',101)):
            r,q_,o,c=hold(W1) if k==1 else ft();g=f(r25.day(r));e=np.where((np.sign(o)!=np.append(0,np.sign(o[:-1])))&(o!=0))[0];d=pd.Series(1,index=r23.UD[e]).sort_index();cn=sum(len(d[a_:z]) for a_,z in(SG['選1'],SG['選2']));X=np.array(list(P.map(sc,[(k,j) for j in range(m)],chunksize=5)));p=(X[1:,0]<X[0,0]).mean();ok=g['選1']>0 and g['選2']>0 and p>=.95 and cn>=20 and (k==2 or (g['選1']>c0['選1'] and g['選2']>c0['選2']));t=n(grid(r,q_)[0])
            print(nm,'建てた',c,'選ぶ2区間',cn,g,'順位',round(p*100,1),round((X[1:,1]<X[0,1]).mean()*100,1),'今の組との相関',round(cut(r15.day(t)).corr(cut(r15.day(B))),2),'★選' if ok else ('判定不能' if cn<20 else ''))
            if ok: print('   足した組',f(r15.day(B+t)),flush=True)
    print('終了')

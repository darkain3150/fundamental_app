"""54巡目: 内側の日・NR7 の翌日の抜け。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25
from r51 import *
dk=(r23.ny+pd.Timedelta('6h')).tz_localize(None).normalize().values.astype('datetime64[D]').astype(int);cg=np.append(True,dk[1:]!=dk[:-1]);ds=np.where(cg)[0];de=np.append(ds[1:],len(C));dl=np.cumsum(cg)-1;nd=len(ds)
hi=np.maximum.reduceat(H,ds);lo=np.minimum.reduceat(L,ds);rg=hi-lo;full=(de-ds)>=200      # 祝日で短い日は判定に使わない
ph,pl=np.append(np.nan,hi[:-1]),np.append(np.nan,lo[:-1]);ins=(hi<=ph)&(lo>=pl)&full&np.append(False,full[:-1]);nr=np.array([i>=6 and full[i-6:i+1].all() and rg[i]==rg[i-6:i+1].min() for i in range(nd)])
def trades():
    o={}
    for d in range(1,nd):
        if not full[d-1]: continue
        a,z=ds[d],de[d];k=np.where((C[a:z]>hi[d-1])|(C[a:z]<lo[d-1]))[0]
        if len(k)==0: continue
        i=a+k[0]+1;x=a+np.where((mn[a:z]>=1010)&(mn[a:z]<1080))[0];x=x[0] if len(x) else z
        if i>=x or (960<=mn[i]<1115): continue
        o[d]=(i,1. if C[i-1]>hi[d-1] else -1.,x)
    return o
TR=trades()
def run(D,cost=200.):
    w=np.zeros(len(C))
    for d in D: i,s,x=TR[d];w[i:x]=s
    return sim(w,O,H,L,C,ST,NN,cost)
SET={'内側の日':[d for d in TR if ins[d-1]],'NR7':[d for d in TR if nr[d-1]],'条件なし(比較用)':list(TR)}
def rnd(a): k,s=a;y=r25.day(run(np.random.default_rng(s).choice(list(TR),len(SET[k]),replace=False))[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();A,B=b0(),n3();s0,s3=cut(r15.day(grid(A[0],A[1])[0])).std(),cut(r15.day(grid(B[0],B[1])[0])).std();T=grid(A[0]+carry(A[2]),A[1])[0]/s0+grid(B[0]+carry(B[2]),B[1])[0]/s3;t0=f(r15.day(T));print('今の組',t0);wdy=pd.to_datetime(dk[ds],unit='D').dayofweek;print('日数',nd,'短い日',(~full).sum(),'曜日',np.bincount(wdy,minlength=7),'内側の日',ins.sum(),'NR7',nr.sum())
    with ProcessPoolExecutor(4) as P:
        for k,D in SET.items():
            r,b,o,c=run(D);y=r25.day(r);g=f(y);q=pd.Series(1,index=r23.UD[[TR[d][0] for d in D]]).sort_index();cn=sum(len(q[a:z]) for a,z in(SG['選1'],SG['選2']));t=f(r15.day(T+n(grid(r,b)[0])));up=[f(r25.day(run([d for d in D if TR[d][1]==s])[0]))['全'] for s in(1,-1)];p=pa=0
            if k[0]!='条': X=np.array(list(P.map(rnd,[(k,s) for s in range(200)],chunksize=5)));p,pa=(X[:,0]<sh(cut(y))).mean(),(X[:,1]<sh(y)).mean()
            ok=k[0]!='条' and g['選1']>0 and g['選2']>0 and p>=.95 and cn>=20
            print(k,'日',len(D),'建てた',c,'選ぶ2区間',cn,g,'費用0',f(r25.day(run(D,0.)[0]))['全'],'買い・売り',up,'順位',round(p*100,1),round(pa*100,1),'金利',round(float(carry(o).sum()),4),'\n   相関',round(cut(y).corr(cut(r15.day(T))),2),'足した組',t,('★選'+('★組' if t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 else '')) if ok else '',flush=True)
    print('終了')

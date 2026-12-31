"""28巡目: 元の組+夜昼を、5分足ごとの口座(実ロット・3%のオープンリスク・日次・全体)に通す。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r15,r23
from r26 import *
TS=r23.TS;UD=TS//86400000;NY=r23.ny;SDi=((NY+pd.Timedelta('6h')).normalize().values.astype('datetime64[D]').astype(int));NG=np.append(0,np.maximum(np.diff(SDi),0))
@njit
def acct(A,Bk,O,H,L,C,LV,ST,UD,NG,i0,scale,fl,rate,risk,dk,fee=200.,z=93.):
    """A,Bk: 2つの持ち高(価格1単位=0.001$ あたり資金の%、満額の時)。戻り: 結果(1到達/-1失格/0途中), 終わりの足, 最悪の日, 最低, 最大の含み損, 売買回数, 3%の守りの回数"""
    E=100.;base=100.;f=1.;day=-1;rest=False;lk=np.zeros(2);blk=np.array([9.,9.]);lot=np.zeros(2);ent=np.zeros(2);wd=0.;mn=100.;mo=0.;nt=0;ng=0;rs=True
    K=15./1e5   # 1lot・0.001$ = 15円 = 0.00015%
    for i in range(i0,len(C)):
        if UD[i]!=day:
            day=UD[i];base=E;rest=False;rs=True;f=min(1.,max(fl,(E-z)/(100.-z)))
            if E>106.: f=min(f,.5)
        # 建て直し
        tot=0.
        for k in range(2):
            w=(A[i] if k==0 else Bk[i]);sg=np.sign(w)
            if blk[k]!=9. and sg!=blk[k]: blk[k]=9.
            if rest or blk[k]!=9.: w=0.
            same=np.sign(lot[k])==np.sign(w) and lot[k]!=0
            t=lot[k] if same and not(rs and not ST[i]) else np.sign(w)*np.floor(abs(w)*scale*f/K*100)/100
            t=max(-15.,min(15.,t))
            if ST[i]: # 増やさない
                if same: t=lot[k]
                else: t=0.
            if t!=lot[k]:
                q=abs(t-lot[k]);E-=q*fee*K;nt+=1
                if same and abs(t)>abs(lot[k]): ent[k]=(ent[k]*lot[k]+O[i]*(t-lot[k]))/t
                elif not same: ent[k]=O[i]
                lot[k]=t
        if not ST[i]: rs=False
        # E は足の始値での有効証拠金。含み損は建てた値から
        fo=0.;wm=0.
        for k in range(2): fo+=min(0.,lot[k]*(O[i]-ent[k])*K);wm+=(lot[k]*(L[i]-O[i]) if lot[k]>0 else lot[k]*(H[i]-O[i]))*K
        fw=0.
        for k in range(2): p=L[i] if lot[k]>0 else H[i];fw+=min(0.,lot[k]*(p-ent[k])*K)
        lo=E+wm;sw=0.
        for k in range(2): 
            if lot[k]>0 and i+1<len(C): sw+=lot[k]*LV[i]*K*NG[i+1]/365*rate
        cut=9e9;why=0
        ld=E-base*(1-dk)   # 日次の守りまでの余地
        if lo<=base*(1-dk): cut=max(0.,ld);why=1
        if risk>0 and fw<=-risk:
            c=max(0.,risk+fo)
            if c<cut: cut=c;why=2
        if why:
            E-=cut
            if E<base*.95 or E<90.: return -1,i,min(wd,E/base-1),min(mn,E),mo,nt,ng
            wd=min(wd,E/base-1);mn=min(mn,E);mo=min(mo,fo-cut)
            for k in range(2):
                if lot[k]!=0: E-=abs(lot[k])*fee*K;nt+=1;blk[k]=np.sign(lot[k]);lot[k]=0.
            if why==1: rest=True;blk[:]=9.
            else: ng+=1
            continue
        wd=min(wd,lo/base-1);mn=min(mn,lo);mo=min(mo,fw)
        if lo<base*.95 or lo<90.: return -1,i,wd,mn,mo,nt,ng
        E+=(lot[0]+lot[1])*(C[i]-O[i])*K
        if E-(abs(lot[0])+abs(lot[1]))*fee*K>=108.: return 1,i,wd,mn,mo,nt+(lot[0]!=0)+(lot[1]!=0),ng
        if i+1<len(C): E+=(lot[0]+lot[1])*(O[i+1]-C[i])*K-sw
    return 0,len(C),wd,mn,mo,nt,ng
def books():
    R0,W0,o0=base();r,b,o,k=run();R1,_=grid(r,b);s0,s1=cut(r15.day(R0)).std(),cut(r15.day(R1)).std();v=cut(r15.day(R0/s0+R1/s1)).std()*252**.5;i=np.searchsorted(ts,TS,side='right')-1
    return np.where(i>=0,o0[np.maximum(i,0)],0)/s0/v,o/s1/v
def one(x):
    A,B,t,fl,rate,risk=x;g=lambda i:acct(A,B,O,H,L,C,C,ST,UD,NG,i,float(t),fl,rate,risk,.035);S=np.searchsorted(TS,(pd.date_range('2023-01-01','2026-11-01',freq='MS')+pd.Timedelta('5min')).values.astype('datetime64[ms]').astype('int64'));h=[g(i) for i in S];z=[];i=0
    while i<len(C):
        q=g(i);z.append(q);i=q[1]+1
        while i<len(C) and UD[i]==UD[q[1]] and q[1]<len(C): i+=1
    c=np.array([q[0] for q in h]);Y=sum(q[0]==1 for q in z)/3.92;m=[(TS[min(q[1],len(C)-1)]-TS[s])/86400000/30.4 for q,s in zip(h,S) if q[0]==1]
    return dict(揺れ=t,下限=fl,スワップ=rate,含み損の守り=risk,到達=(c==1).sum(),失格=(c==-1).sum(),年回数=round(Y,2),やり直し失格=sum(q[0]==-1 for q in z),中央月=round(np.median(m),1) if m else None,最悪日=round(min(q[2] for q in h+z)*100,2),最低=round(min(q[3] for q in h+z)-100,2),最大含み損=round(min(q[4] for q in h+z),2),売買月=round(sum(q[5] for q in z)/47,1),守り発動=sum(q[6] for q in z),通過='★' if (c==-1).sum()==0 and all(q[0]!=-1 for q in z) and Y>=3 else '')
if __name__=='__main__':
    A,B=books();print('満額20%の時のロット 元の組 最大',round(np.abs(A).max()*20/1.5e-4,2),'夜昼 最大',round(np.abs(B).max()*20/1.5e-4,2),'元の組が同時に持つ割合',(A!=0).mean().round(2))
    with ProcessPoolExecutor(4) as P: X=pd.DataFrame(P.map(one,[(A,B,t,fl,rate,risk) for risk,rate,fl,t in itertools.product((2.1,0.),(0.,.03,.06),(0.,.2),(14,16,18,20))]))
    print(X.to_string());print('終了')

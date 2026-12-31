"""累計+8%と失格の競争(R44)。使い方: goal8.py"""
import numpy as np,pandas as pd,nofail as nf
from numba import njit
@njit
def race(q,mae,fl,S,day,rows,risk,mode):
    """rows の順に取引する。q・mae・fl(00:00の含み損益の最大)は0.001$。戻り: 1到達 -1失格 0途中, 使った取引数, 最悪日%, 最低%, 1回の最大逆行%"""
    B=1e7;base=1e7;pd_=-1;wd=0.;mn=0.;w1=0.;n=0
    for i in rows:
        n+=1
        if day[i]!=pd_: base=B;pd_=day[i]
        r=risk if mode==0 else risk*min(1.,max(0.,(B/1e7-.93)/.07))
        y=min(30.,np.floor(1e7*r/100/(S[i]/1000*15000)*100+1e-9)/100)*15
        if y<=0: continue
        b=max(base,B+fl[i]*y);low=B+mae[i]*y;wd=min(wd,(low/b-1)*100);mn=min(mn,(low/1e7-1)*100);w1=min(w1,mae[i]*y/1e5)
        if low<.95*b or low<9e6: return -1,n,wd,mn,w1
        B+=q[i]*y
        if B>=1.08e7: return 1,n,wd,mn,w1
    return 0,n,wd,mn,w1
@njit
def boot(q,mae,fl,S,day,a,risk,mode,N,H,seed):
    np.random.seed(seed);res=np.zeros(N);mo=np.zeros(N);k=len(a)-1
    for r in range(N):
        B=0;o=np.zeros(0,np.int64);ms=np.random.randint(0,k,H);c=0
        n=0
        for m in ms: n+=a[m+1]-a[m]
        R=np.empty(n,np.int64);E=np.empty(H,np.int64);D=np.empty(n,np.int64)
        for j in range(H):
            for i in range(a[ms[j]],a[ms[j]+1]): R[c]=i;c+=1
            E[j]=c
        x=race(q,mae,fl,S,day,R,risk,mode);res[r]=x[0];mo[r]=np.searchsorted(E,x[1])+1
    return res,mo
def arr(z,P):
    fl=[max([t[4]*(P[x]-P[t[0]])-400 for x in range((t[0]//nf.DAY+1)*nf.DAY,t[1]+1,nf.DAY)] or [0]) for t in z[['ti','to','q','mae','d']].itertuples(index=False,name=None)]
    m=pd.to_datetime(z.ti,unit='ms');m=((m.dt.year-2023)*12+m.dt.month-1).values
    return [z.q.values.astype(float),z.mae.values.astype(float),np.array(fl,float),z.S.values.astype(float),(z.to//nf.DAY).values.astype(np.int64)],m
if __name__=='__main__':
    N=pd.read_csv('NOFAIL.csv');ok=set(N[(N.間隔日<=30)&(N.秒未満<=10)].形);C={};O=[]
    for g in range(1,7):
        Z=nf.load(nf.G[g]);P=nf.px(Z)
        for (k,u),z in Z.groupby(['k','u'],sort=False):
            if k+u in ok: C[k+u]=arr(z,P)+(z,P)
    x,y='騒音帯戻り・COMEX買','アジア買い買';z=pd.concat([C[x][2],C[y][2]]).sort_values('ti').reset_index(drop=True);assert (z.ti.values[1:]>=z.to.values[:-1]).all();C['組: COMEX買+アジア買い']=arr(z,{**C[x][3],**C[y][3]})+(z,None)
    print('形',len(C))
    for nm,(A,m,z,_) in C.items():
        st=np.searchsorted(m,np.arange(48))
        for mode in(0,1):
            for r in(.25,.5,.75,1.,1.5,2.):
                h=[race(*A,np.arange(st[i],len(m)),r,mode)+(st[i],) for i in range(47) if st[i]<len(m)];e=np.array([v[0] for v in h]);ln=[m[v[5]+v[1]-1]-m[v[5]]+1 for v in h if v[0]==1]
                w1=min(v[4] for v in h);d=dict(形=nm,ロット='一定' if mode==0 else '余裕',率=r,開始=len(h),到達=(e==1).sum(),失格=(e==-1).sum(),途中=(e==0).sum(),月数=np.median(ln) if ln else np.nan,最悪日=min(v[2] for v in h),最低=min(v[3] for v in h),最大逆行=w1)
                if d['失格']==0 and w1>=-3 and d['到達']>0:
                    def b(A,st,t): s,mo=boot(*A,st,r,mode,5000,240,1);d.update({t+'到達%':(s==1).mean()*100,t+'失格%':(s==-1).mean()*100,t+'月':np.median(mo[s==1]) if (s==1).any() else np.nan,t+'12月内%':((s==1)&(mo<=12)).mean()*100})
                    b(A,st,'並替');c=(A[0]/A[3]).mean()*A[3];b([A[0]-c,np.minimum(A[1],A[0]-c)]+A[2:],st,'平均0')
                    if 'COMEX' in nm:
                        k=(m<36)|(m>42);i=np.where(k)[0];mm=m[i];mm=np.where(mm>42,mm-7,mm);b([v[i] for v in A],np.searchsorted(mm,np.arange(41)),'除')
                O.append(d)
    R=pd.DataFrame(O).round(1);R.to_csv('GOAL8.csv',index=False);G=R[(R.失格==0)&(R.最大逆行>=-3)]
    print('行',len(R),'フィルター通過',len(G),'うち到達あり',(G.到達>0).sum());print(G[G.到達>0].to_string())

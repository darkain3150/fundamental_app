"""53巡目: 切りの良い値段の抜けを、16:50 まで持つ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25
from numba import njit
from r51 import *
CLM=(mn>=1010)&(mn<1115);NOE=(mn>=960)&(mn<1115)
HF={1:288,2:1380};LV={m:(pd.Series(H).rolling(v,min_periods=v).max().shift().values,pd.Series(L).rolling(v,min_periods=v).min().shift().values) for m,v in HF.items()}
@njit
def pos(O,H,L,C,h24,l24,CLM,NOE,ST,S,off,mode):
    """i の終値で判断し、i+1 の始値から持つ。w[i]: その足で持つ向き"""
    n=len(C);w=np.zeros(n);c=0.;lv=0.;k=0
    for i in range(n-1):
        if c!=0:
            k+=1
            if (C[i]-lv)*c*(1. if mode==1 else 1.)<=0 or CLM[i+1]: c=0.
        elif np.isfinite(h24[i]) and not NOE[i+1] and not ST[i+1] and not CLM[i+1]:
            u=(np.floor((h24[i]-off)/S)+1)*S+off;d=(np.ceil((l24[i]-off)/S)-1)*S+off     # 直前24時間に届いていない一番近い節目
            if True:
                if C[i]>u: c=1.;lv=np.floor((C[i]-off)/S)*S+off;k=0
                elif C[i]<d: c=-1.;lv=np.ceil((C[i]-off)/S)*S+off;k=0
            else:
                if H[i]>=u and C[i]<u: c=-1.;lv=u;k=0
                elif L[i]<=d and C[i]>d: c=1.;lv=d;k=0
        w[i+1]=c
    return w
SS=(10000.,25000.,50000.)
def go(mode,j=0,cost=200.):
    X=[sim(pos(O,H,L,C,*LV[mode],CLM,NOE,ST,S,S*j/20,1),O,H,L,C,ST,NN,cost) for S in SS];return [np.mean([x[i] for x in X],0) for i in range(3)]+[[x[3] for x in X]]
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();A,B=b0(),n3();s0,s3=cut(r15.day(grid(A[0],A[1])[0])).std(),cut(r15.day(grid(B[0],B[1])[0])).std();T=grid(A[0]+carry(A[2]),A[1])[0]/s0+grid(B[0]+carry(B[2]),B[1])[0]/s3;t0=f(r15.day(T));print('①今の組',t0)
    for m,nm in((1,'24時間・16:50まで'),(2,'5営業日・16:50まで')):
        Y=[go(m,j) for j in range(20)];g=[f(r25.day(y[0])) for y in Y];sl=np.array([sh(cut(r25.day(y[0]))) for y in Y]);al=np.array([sh(r25.day(y[0])) for y in Y]);r,b,o,k=Y[0];p=r[r!=0];t=f(r15.day(T+n(grid(r,b)[0])))
        ok=g[0]['選1']>0 and g[0]['選2']>0 and sl[0]>sl[1:].max() and al[0]>al[1:].max()
        print(nm,'建てた',k,'日またぎの金利',round(float(carry(o).sum()),4),g[0],'費用0',f(r25.day(go(m,0,0.)[0])),'\n   ずらした19通り 選ぶ 中央・最高',np.median(sl[1:]).round(2),sl[1:].max().round(2),'本物',sl[0].round(2),'順位',int((sl[1:]<sl[0]).sum()),'/19 全',np.median(al[1:]).round(2),al[1:].max().round(2),al[0].round(2),int((al[1:]<al[0]).sum()),'/19\n   相関',round(cut(r25.day(r)).corr(cut(r15.day(T))),2),'足した組',t,('★選'+('★組' if t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 else '')) if ok else '',flush=True)
    print('終了')

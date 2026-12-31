"""44巡目: ③の負けの大きさを区切る。決めごとは TICK_RESULTS.md"""
import numpy as np,r15,r25,r32
from numba import njit
from r26 import *
l_,s_,nt_=r32.legs();x_=r32.prev(s_);W=np.where(nt_,1.,np.minimum(x_,0))[l_];T3=(mn==180)
@njit
def sim2(want,leg,O,H,L,C,ST,NN,cost,stop,trail,t3):
    """r26.sim に損切りを足したもの。stop,trail は20日の値幅の倍数(0=なし)。t3: この足の始まりで負けていれば閉じる(買いだけ)"""
    n=len(C);r=np.zeros(n);b=np.zeros(n);o=np.zeros(n);pos=0.;u=1.;prev=9.;pl=-1;k=0;cx=0;e=0.;best=0.;i0=0
    for i in range(n):
        g=0.
        if i and pos!=0: g=pos*(O[i]-C[i-1])/u
        if want[i]!=prev or (leg[i]!=pl and want[i]!=0 and pos==0 and prev==want[i]):
            if pos!=0: g-=cost/u
            prev=want[i];pos=0. if (ST[i] or NN[i]<=0) else want[i]
            if pos!=0: u=NN[i];g-=cost/u;k+=1;e=O[i];best=O[i];i0=i
        pl=leg[i]
        if pos>0 and t3[i] and O[i]<e: g-=cost/u;pos=0.;cx+=1
        if pos!=0 and i>i0 and (stop>0 or trail>0):
            lv=-9e18
            if stop>0: lv=pos*e-stop*u
            if trail>0: lv=max(lv,pos*best-trail*u)
            w=(L[i] if pos>0 else H[i])*pos
            if w<=lv:
                q=min(lv,O[i]*pos);r[i]=g+(q-O[i]*pos)/u-cost/u;b[i]=min(r[i],g);pos=0.;cx+=1;o[i]=0.;continue
        w=(L[i]-O[i] if pos>0 else (O[i]-H[i] if pos<0 else 0.))/u
        r[i]=g+pos*(C[i]-O[i])/u;b[i]=min(g+w,r[i]);o[i]=pos/u
        if pos!=0: best=max(best*pos,(H[i] if pos>0 else L[i])*pos)*pos
    return r,b,o,k,cx
NO=np.zeros(len(C),np.bool_)
F={'なし':(0.,0.,NO),'損切り0.5':(.5,0.,NO),'損切り1.0':(1.,0.,NO),'追う損切り1.0':(0.,1.,NO),'3:00に負けなら閉じる':(0.,0.,T3)}
go=lambda k:sim2(W,l_,O,H,L,C,ST,NN,200.,*F[k])
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3=r32.go(3);a=go('なし');print('③との一致',np.abs(a[0]-r3[0]).max(),a[3],r3[3])
    for k in F:
        r,b,o,c,cx=go(k);y=r25.day(r);g=f(y);t=f(r15.day(n(R0)+n(grid(r,b)[0])));d=y/cut(y).std()
        if k=='なし': g0,t0=g,t
        ok=k!='なし' and all(g[z]>g0[z] for z in('選1','選2','全')) and t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2
        print(k,'建てた',c,'途中で閉じた',cx,g,'最悪の日(揺れの何倍)',round(float(d.min()),2),'\n   組',t,'★' if ok else '')
    print('終了')

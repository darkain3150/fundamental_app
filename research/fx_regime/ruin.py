"""Averaging down / martingale / hedge lock: money at risk is the account's, so measure the account. Start any hour on a cheap pair and coin side, add against the move every `gap` day ranges with lots x`mult`, close all at `tp` day ranges beyond the average price. First lot risks nothing on paper; size = 0.1% of equity per day range. Lines: open loss 3% (one idea), day 5%, equity -10%."""
from bk import *
@njit(cache=True)
def grid(q,p,d,gap,mult,tp,mx,o,h,l,at,sp,sl,lim,maxadd,base):
    n=len(q);R=np.zeros(n);B=np.zeros(n);N=len(o)
    for i in range(n):
        k=p[i];D=d[i];a=at[q[i],k];u=base/a;cost=sp[k]+2*sl[k];lot=u;L=u;px=o[q[i],k];avg=px;nx=px-D*gap*a;c=u*cost;ad=0;w=0.;done=False
        for j in range(q[i],min(q[i]+mx,N-1)):
            ad_=l[j,k] if D>0 else h[j,k];fa=h[j,k] if D>0 else l[j,k]
            while ad<maxadd and D*(ad_-nx)<=0:
                lot*=mult;avg=(avg*L+nx*lot)/(L+lot);L+=lot;c+=lot*cost;ad+=1;nx-=D*gap*a
            w=min(w,L*D*(ad_-avg)-c)
            if w<=-lim:R[i]=-lim;B[i]=1;done=True;break
            if D*(fa-(avg+D*tp*a))>=0 and j>q[i]:R[i]=L*tp*a-c;done=True;break
        if not done:R[i]=L*D*(o[j,k]-avg)-c
    return R,B
rng=np.random.default_rng(2);ok=np.flatnonzero(costA<.09);q=rng.integers(3000,N-6000,20000);k=~lv.bad[q];q=q[k];p=rng.choice(ok,len(q));d=rng.choice([-1,1],len(q));g=~np.isnan(AT5[q,p]);q,p,d=q[g],p[g],d[g]
for nm,gap,m,add in(('no averaging',9.,1.,0),('same lots every 0.25 day',.25,1.,20),('same lots every 0.5 day',.5,1.,20),('lots x1.5 every 0.5 day',.5,1.5,10),('lots x2 every 0.25 day',.25,2.,10),('lots x2 every 0.5 day',.5,2.,10)):
    R,B=grid(q,p,d,gap,m,.25,5440,M.o,M.h,M.l,AT5,M.sp,M.sl,.03,add,.001);pr=B.mean();print(f'{YEAR} {nm:26s} win {(R>0).mean()*100:.1f}% avg win {R[R>0].mean()*100:+.3f}% avg {R.mean()*100:+.4f}% per cycle | hits the 3% line {pr*100:.2f}% of cycles | chance to hit it in a year of 20 cycles a month {(1-(1-pr)**240)*100:.0f}% | month from 20 cycles {R.mean()*2000:+.2f}%',flush=True)

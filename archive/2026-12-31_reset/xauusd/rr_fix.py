"""T054 入り口・注文・損切りはそのまま、可変決済と追従を外して「損切り幅のN倍で確定」だけにした比較。XAU_TF=60/15。元の決済は水準を固定した形B(life.py)。"""
from life import *
import why,sys
@njit(cache=True)
def simr(o,h,l,c,bar,i0,sig,mode,opx,sd,rr,sgn,dm,nd,no):
    T=[];free=0;n=len(o);D=np.zeros(nd)
    for q in range(len(sig)):
        b=sig[q]
        if b+1>=len(i0): break
        i=i0[b+1]
        if i<free or i>=n: continue
        st=sd[b]
        if mode==0: j=i;px=o[i]
        else:
            lim=opx[b];j=-1;px=0.
            for k in range(i,min(n-1,i+59)+1):
                if no[k]: continue
                if mode==1 and ((sgn>0 and l[k]+.3<=lim) or (sgn<0 and h[k]>=lim)): j=k;px=min(o[k]+.3,lim)-.3 if sgn>0 else max(o[k],lim);break
                if mode==2 and ((sgn>0 and h[k]+.3>=lim) or (sgn<0 and l[k]<=lim)): j=k;px=max(o[k]+.3,lim)-.3 if sgn>0 else min(o[k],lim);break
            if j<0: continue
        e=px+(.35 if sgn>0 else -.05);R=sgn*(e-st)
        if not (st==st) or (sgn>0 and st>=px) or (sgn<0 and st<=px+.3): continue
        tp=e+sgn*rr*R;k=j;mk=e
        while True:
            if k>=n: k=n-1;x=c[k]+(-.05 if sgn>0 else .35);why_=5;break
            if sgn>0 and l[k]<=st: x=(min(o[k],st) if k>j else st)-.05;why_=1;break
            if sgn<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>j else st)+.05;why_=1;break
            if k>j and ((sgn>0 and h[k]>=tp) or (sgn<0 and l[k]+.3<=tp)): x=tp;why_=6;break
            if k+1<n and dm[k+1]!=dm[k]:
                m=c[k] if sgn>0 else c[k]+.3
                if dm[k]>=0: D[dm[k]]+=sgn*(m-mk)/R
                mk=m
            k+=1
        if dm[k]>=0: D[dm[k]]+=sgn*(x-mk)/R
        T.append((b,j,k,sgn*(x-e),R,why_));free=k+1
    return T,D
def prep(M,x):
    en=np.nan_to_num(M.f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&M.ok;md,px=(0,M.b.nan) if not x[5] else (1 if x[5][0]=='L' else 2,M.f(x[5][2:]));return np.flatnonzero(en),md,px,M.f(x[6]),1 if x[0]=='B' else -1
def fix(M,a,rr,delay=0): T,D=simr(*M.raw,M.i0+delay,*a[:4],rr,a[4],M.dm,len(M.ds),M.no);return np.array(T,float).reshape(-1,6),D
if __name__=='__main__':
    M,H=load();L=Life(M);A=[(x,prep(M,x)) for _,x in H];nz=lambda D:why.norm_(pd.Series(D,M.ds)).loc['2023-07-01':];S_={};X_=[]
    for f in('元',1.,2.,3.):
        Z=[(L.one(x,'B') if f=='元' else fix(M,a,f)) for x,a in A];Z1=[(L.one(x,'B',1) if f=='元' else fix(M,a,f,1))[1] for x,a in A]
        for sd,nm in(('B','買い'),('S','売り')):
            k=[i for i,(x,_) in enumerate(A) if x[0]==sd];T=np.concatenate([Z[i][0] for i in k]);D=sum(Z[i][1] for i in k);h=(T[:,2]-T[:,1])/60;w=T[:,3]>0;ov=(M.dm[T[:,1].astype(int)]!=M.dm[T[:,2].astype(int)]).mean()*100;s=nz(D);S_[f,sd]=s;b=why.brief(s);y=pd.Series(D,M.ds)
            print(TF,nm,'決済',f if f=='元' else f'{f:.0f}R',f'{len(k)}本 {len(T)}回 勝率{w.mean()*100:.0f}% pips {T[w,3].mean()*10:+.0f}/{T[~w,3].mean()*10:+.0f} 保有{h.mean():.0f}h 最長{h.max()/24:.0f}日 日またぎ{ov:.0f}% 計{D.sum():+.0f}R',y.groupby(y.index.year).sum().round(0).astype(int).tolist(),f'黒字{sum(Z[i][1].sum()>0 for i in k)}本 シャープ{b["シャープ"]:.2f} マイナス月{b["マイナス月"]} 連続{b["隣り合う"]} gate',why.gate(s,nz(sum(Z1[i] for i in k)))['候補'],flush=True)
    pickle.dump((M.ds,S_),open(S+f'rrfix{TF}.pkl','wb'));why.write(f'rr_fix{TF}',[why.report(f'{TF}分足 {n_} 決済{f}',S_[f,sd]) for sd,n_ in(('B','買い'),('S','売り')) for f in('元',2.)],' rr_fix.py。')

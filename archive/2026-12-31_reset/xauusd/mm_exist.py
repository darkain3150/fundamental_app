"""M: 既存 C1/C3/C4 の実際の勝敗順に分解管理を当て、日単位のブロック抽出で多数の経路を作る。"""
from base3 import *
from bets import *
@njit(cache=True)
def boot(ds,de,st,R,mae,k,u,NP,MO,seed,actual):
    np.random.seed(seed);nd=len(ds);dq=0;hit=0;brk=0;stk=0;T=np.zeros(NP);mx=0.;alls=0
    for q in range(NP):
        S=np.zeros((3,ML),np.int64);Z=np.zeros((3,5),np.int64)
        for j in range(3): S[j,1]=1;Z[j,0]=2;Z[j,3]=1
        eq=1.;wd=0.;dead=False;x=0 if actual else np.random.randint(nd);pl=False;pz=False;bad=False;st_=False;h=0
        for m in range(MO):
            if eq>=1.1: wd+=eq-1;eq=1.
            ms=eq
            for d in range(21):
                if not actual and np.random.random()<.05: x=np.random.randint(nd)
                e0=eq;rk=0.
                for i in range(ds[x],de[x]):
                    if dead: break
                    j=st[i];lim=min(.03-rk,min(eq-.935,eq-e0*.97)-rk);U=int(np.floor(lim/u+1e-9))
                    if U<1:
                        if eq-.935<u: st_=True
                        continue
                    b=min(want(k,S[j],Z[j]),U);rk+=b*u;mx=max(mx,b*u)
                    w=eq+b*u*min(R[i],mae[i])
                    eq+=b*u*R[i]
                    if w<e0*.95 or w<.9: dead=True
                    step(k,S[j],Z[j],b,R[i]>0)
                x=(x+1)%nd
            g=eq/ms-1;a=g<0;z=(g>=0)&(g<.01)
            if (a and pl) or (z and pz): bad=True
            pl=a;pz=z;h+=g>=.02
        dq+=dead;stk+=st_;hit+=h;brk+=bad;alls+=h==MO;T[q]=(eq+wd-1)/MO
    return dq/NP,stk/NP,hit/NP/MO,brk/NP,alls/NP,T,mx
A,e=load();D=A.D.index[A.D.atr.notna()]
for ver in('元の決済','利確=損切り'):
    L=[]
    for j,s in enumerate(('C1','C3','C4')):
        z=e[e.s==s];q=A.bt(z.ei,z.d,z.sl,tp=0 if ver[0]=='元' else z.sl+.05,xi=z.xi);q['j']=j;L.append(q);print(ver,s,f'n{len(q)} 勝率{(q.R>0).mean()*100:.1f}% 平均R{q.R.mean():+.3f} 平均勝ち{q.R[q.R>0].mean():.2f} 平均負け{q.R[q.R<=0].mean():.2f} 最大連敗',int((q.R<=0).groupby((q.R>0).cumsum()).sum().max()))
    q=pd.concat(L).sort_values('ei');q['day']=pd.DatetimeIndex(q.t).normalize();a=np.searchsorted(q.day.values,D.values);b=np.searchsorted(q.day.values,D.values,side='right');mae=np.maximum(q.mae/q.sl,-1.02).values
    for u in(.0025,.005):
        for k,n in((0,'等倍'),(2,'分解MC'),(3,'分解管理MC')):
            r=boot(a,b,q.j.values.astype(np.int64),q.R.values,mae,k,u,4000,36,1,False);T=r[5]*100
            print(f" {ver} 単位{u*100:.2f}% {n:7s} 失格{r[0]*100:.1f} 売買不能{r[1]*100:5.1f} 月2%達成{r[2]*100:5.1f} 連続破棄{r[3]*100:5.1f} 全月{r[4]*100:.1f} | 初期資金比の月平均{T.mean():+.2f} 下位5%{np.percentile(T,5):+.2f} 最大リスク{r[6]*100:.1f}%",flush=True)

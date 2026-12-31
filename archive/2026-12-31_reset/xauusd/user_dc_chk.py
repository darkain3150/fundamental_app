"""T047の確認: ①別に書いた計算と照合 ②同じ合図に決済だけを変えて比べる(同時1建玉の影響を除く) ③区切り+3h・2R・最初の抜けの買い(表を見た後に見つけた形)の厳しい確認 ④別の日へのずらし"""
from user_dc import *
def slow(ex,off=0):
    H,L,C,A,E,en=HB[off];H=H.values;L=L.values;bx=BX[off];b=C>pd.Series(H).shift().rolling(20).max().values;b=b&~np.r_[False,b[:-1]]&(C>E)&np.isfinite(A);out=[];free=-1
    for j in np.flatnonzero(b):
        i=int(en[j])
        if i>=n or i<free or no[i]: continue
        e=o[i]+.35;R=2*A[j];s=e-R;tp=e+2*R if EXs[ex][2] else 1e9;tl=s;k0=i;done=None
        for q in range(bx[i],len(C)):
            a_=max(i,np.searchsorted(bx,q));z=np.searchsorted(bx,q+1);st=s
            if q>bx[i]:
                tl=max(tl,h[i:a_].max()-3*A[q-1])
            if EXs[ex][0]: st=max(st,tl)
            if EXs[ex][1]: st=max(st,L[q-10:q].min())
            lo=np.flatnonzero(l[a_:z]<=st);hi=np.flatnonzero(h[a_:z]>=tp);x=lo[0] if len(lo) else 10**9;y=hi[0] if len(hi) else 10**9
            if min(x,y)<10**9: k=a_+min(x,y);done=(i,k,tp if y<x else ((min(o[k],st) if k>i else st)-.05));break
        if not done: break
        out.append(done+(e,));free=done[1]+1
    return [r for r in out if dm[r[0]]>=0]
print('①照合(買い・EMA)')
for off in(0,3):
    for ex in EXs: S=slow(ex,off);T=run(ex,side='買い',off=off)[0];print(' ',off,ex,len(S),len(T),'入出の一致',sum(a[0]==b and a[1]==c_ for a,b,c_ in zip(S,T.i,T.k)),'損益差の最大$',round(max(abs(a[2]-a[3]-p) for a,p in zip(S,T.損益)),6))
print('②同じ合図・決済だけの違い(買い・EMA、全合図を1つずつ独立に建てる)')
for off in range(4):
    H,L,C,A,E,en=HB[off];b=C>H.shift().rolling(20).max().values;b=b&~np.r_[False,b[:-1]]&(C>E)&np.isfinite(A)&(en<n);J=np.flatnonzero(b);r={x:[] for x in EXs}
    for j in J:
        if dm[en[j]]<0 or no[en[j]]: continue
        for ex in EXs:
            g=np.zeros(len(C),np.int64);g[j]=1;T=sim(o,h,l,c,BX[off],H.values,L.values,A,L.rolling(10).min().values,H.rolling(10).max().values,en.astype(np.int64),g,2.,3.,np.array(EXs[ex]),2.,dm,ND,no,0,.3,.05)[0][0];r[ex].append((T[4]-T[3])/T[5])
    r=pd.DataFrame(r);print(f'  区切り+{off}h 合図{len(r)}',{x:f'1回{r[x].mean():.3f}R 勝率{(r[x]>0).mean()*100:.0f}% 最大{r[x].max():.1f}R ばらつき{r[x].std():.2f}' for x in r},'2Rが10本より良い回',int((r['2R']>r['10本チャネル']).sum()),'トレイルより良い回',int((r['2R']>r['トレイル']).sum()))
print('③区切り+3h・2R・最初の抜け');K=dict(ex='2R',side='買い',off=3);T,D=run(**K);s_=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
print('  gate',why.gate(s_(D),s_(run(**K,delay=1)[1])));print('  1.25%',jd(T,.0125,2));m=ac(T,.0125)[0][2:];print('  月次%',dict(zip([str(x) for x in pd.period_range('2023-03','2025-12',freq='M')],np.round(m*100,1).tolist())))
for nm,a in {'1分遅れ':dict(delay=1),'EMAなし':dict(ema=False),'N18':dict(N=18),'N19':dict(N=19),'N21':dict(N=21),'N22':dict(N=22),'RR1.8':dict(rr=1.8),'RR1.9':dict(rr=1.9),'RR2.1':dict(rr=2.1),'RR2.2':dict(rr=2.2)}.items(): q,e=best(run(**{**K,**a})[0],2);print('  ',nm,'基準を満たすリスク',q,'最大',e and {x:e[x] for x in('リスク','達成','平均','マイナス','マイナス連続','小月連続','混在連続')})
nt=(t[T.k].normalize()-t[T.i].normalize()).days.values
for sw in(.25,.5,1.): U=T.copy();U['出']=U.出-nt*sw;q,e=best(U,2);print('   スワップ仮',sw,'基準を満たすリスク',q,'最大',{x:e[x] for x in('リスク','平均','マイナス','マイナス連続','混在連続')})
g=np.random.default_rng(1);cnt=pd.Series(1,index=t[T.k].to_period('M')).groupby(level=0).sum().reindex(pd.period_range('2023-03','2025-12',freq='M'),fill_value=0).values;r=(T.損益/T.R).values
for f in(.0125,.015):
    z=[]
    for _ in range(3000):
        y=r[g.integers(0,len(r),len(r))];EQ=1.;M=[];j=0
        for c_ in cnt:
            if EQ>=1.1: EQ=1.
            s0=EQ
            for _ in range(c_): EQ*=1+f*y[j];j+=1
            M.append(EQ/s0-1)
        M=np.array(M);a=M<0;b=(M>=0)&(M<.01);z.append(con(a)+con(b)==0 and M.mean()>=.02)
    print('   引き直し3000通りで基準を満たす割合%',f*100,round(np.mean(z)*100,1))
print('④別の日へずらした買い(EMAあり、区切り0、決済別)');P={(a,b):i for i,(a,b) in enumerate(zip(day,mi))}
H,L,C,A,E,en=HB[0]
for ex in EXs:
    T=run(ex,side='買い')[0];jj=np.searchsorted(en,T.i.values)
    def one(i,R):
        q=BX[0][i]-1;A2=A.copy();A2[q]=R/2;g_=np.zeros(len(C),np.int64);g_[q]=1;e2=en.astype(np.int64).copy();e2[q]=i;W=sim(o,h,l,c,BX[0],H.values,L.values,A2,L.rolling(10).min().values,H.rolling(10).max().values,e2,g_,2.,3.,np.array(EXs[ex]),2.,dm,ND,np.zeros(n,no.dtype),0,.3,.05)[0][0];return (W[4]-W[3])/W[5]
    V=[round(float(np.mean([one(P[day[i]+k,mi[i]],R) for i,R in zip(T.i,T.R) if (day[i]+k,mi[i]) in P])),2) for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21)];w=(T.損益/T.R).mean();print('  ',ex,'実際',round(w,3),V,'実際以上',sum(x>=w for x in V))

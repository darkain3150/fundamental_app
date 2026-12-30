import sys
from newsig import *
from events import events,blocked
from sig import signals
A=Data('2025-12-31 23:59');E=events();E=E[E.t<'2026'];T=table(A,gen(A),E)
e=signals(A);e=e[~blocked(A.t[e.ei],E)];cal=A.D.index
def daily(b): return b.groupby(pd.DatetimeIndex(b.xt).normalize()).R.sum().reindex(cal).fillna(0)
base=0
for s in('C1','C2L','C3','C4'): q=e[e.s==s];base=base+daily(A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi))
print('ID    設計:平均R t 件数 (2023,2024) 最小差 | 確認2025:平均R t 件数 | 買/売(23-25) | 既存との日次相関 | 判定');N=0;P=0
for k in sorted(T,key=lambda s:(int(re.findall(r'\d+',s)[0]),s)) if (re:=__import__('re')) else []:
    b=T[k];y=pd.DatetimeIndex(b.t).year;f=lambda x:(x.mean(),x.mean()/x.std()*len(x)**.5,len(x));a=b.R[y<2025];c=b.R[y==2025];m,t,n=f(a);m2,t2,n2=f(c);y1,y2=b.R[y==2023].mean(),b.R[y==2024].mean()
    r=np.corrcoef(daily(b),base)[0,1];ok=t>=2 and y1>0 and y2>0;p=ok and m2>0 and r<.3;N+=1;P+=p
    print(f'{k:5s} {m:+.3f} {t:+.1f} {n:4d} ({y1:+.3f},{y2:+.3f}) {2.8*a.std()/n**.5:.2f} | {m2:+.3f} {t2:+.1f} {n2:4d} | {b.R[b.d>0].mean():+.3f}/{b.R[b.d<0].mean():+.3f} | {r:+.2f} | {"通過" if p else "設計のみ" if ok else "-"}')
print('変形数',N,'通過',P,'偶然に通る見込み(優位性ゼロ、独立と仮定) 約%.2f'%(N*.0228*.5))

import re,sys,time
from lst import *
A=Data('2025-12-31 23:59');E=events();E=E[E.t<'2026'];G=gen27(A);cal=A.D.index
def daily(b): return b.groupby(pd.DatetimeIndex(b.xt).normalize()).R.sum().reindex(cal).fillna(0)
e=signals(A);e=e[(e.s!='C2')&~blocked(A.t[e.ei],E)];base=sum(daily(A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi)) for _,q in e.groupby('s'))
print('#      決済 | 設計:平均R t 件数 (2023,2024) 最小差 | 2025:平均R t 件数 | 買/売 | 相関 | コスト前の平均R | 判定');N=P=0;ALL={}
for k in sorted(G,key=lambda s:(int(re.match(r'\d+',s)[0]),s)):
    q=G[k];x=q.attrs.get('x');q=q[~blocked(A.t[q.ei],E)].reset_index(drop=True)
    if x: q.attrs['x']=x
    for z in['提示','時刻','2R','TR','反対']+(['1.5R'] if k=='21' else []):
        if z!='提示' and q['xs'].iloc[0]==z: continue
        b=exits(A,k,q,z)
        if b is None: continue
        if k[0]=='3' and len(k)==2: b=cap2(A,q,b)
        y=pd.DatetimeIndex(b.t).year;f=lambda r:(r.mean(),r.mean()/r.std()*len(r)**.5 if len(r)>2 else np.nan,len(r));a=b.R[y<2025];m,t,n=f(a);m2,t2,n2=f(b.R[y==2025]);y1,y2=b.R[y==2023].mean(),b.R[y==2024].mean();r=np.corrcoef(daily(b),base)[0,1];N+=1
        ok=t>=2 and (y1>0 or k=='26') and y2>0;p=ok and m2>0 and r<.3;P+=p;j='通過' if p else '相関高い' if ok and m2>0 else '設計のみ' if ok else '両期間+' if m>0 and m2>0 and t<2 else '-';ALL[(k,z)]=b;g=(b.R+.4/b.sl).mean()
        print(f'{k:5s} {z:3s} {m:+.3f} {t:+.1f} {n:5d} ({y1:+.3f},{y2:+.3f}) {2.8*a.std()/max(n,1)**.5:.2f} | {m2:+.3f} {t2:+.1f} {n2:4d} | {b.R[b.d>0].mean():+.3f}/{b.R[b.d<0].mean():+.3f} | {r:+.2f} | {g:+.3f} | {j}')
print('検査数',N,'通過',P,'優位性ゼロで通る見込み(独立と仮定)約%.1f'%(N*.0228*.5));import pickle;pickle.dump(ALL,open(S+'list_all.pkl','wb'))

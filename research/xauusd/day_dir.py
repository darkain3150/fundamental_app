"""検査1: 方向だけの予測力。期間に合う先の値動きを、強気の日と弱気の日で比べる(ATR単位)。"""
from fund import *
A=Data('2025-12-31 23:59');D=A.D;H=dirs(D,A);F,w=factors(D,A);y=D.index.year
at=lambda m:pd.Series(A.o[np.minimum(np.searchsorted(A.t,(D.index+pd.Timedelta(minutes=m)).values.astype(A.t.dtype)),len(A.t)-1)],D.index)
o9=at(540);cl=D.c;fw={'当日9→引け':((cl-o9)/D.atr,1),'5日':((cl.shift(-4)-o9)/D.atr,5),'20日':((cl.shift(-19)-o9)/D.atr,20)}
print('指標結果の件数',macro().groupby(['s',macro().d.dt.year]).size().unstack().to_string())
print('適応の重みの年平均',{k:v.groupby(y).mean().round(2).to_dict() for k,v in w.items()})
def tst(s,x,h):
    a,b=x[s>0].dropna(),x[s<0].dropna()
    if min(len(a),len(b))<10: return f'件数不足({len(a)},{len(b)})'
    se=(a.var()/len(a)+b.var()/len(b))**.5*h**.5;return f'差{a.mean()-b.mean():+.2f}(t{(a.mean()-b.mean())/se:+.1f} 最小差{2.8*se:.2f} {len(a)},{len(b)})'
P=(('2023',y==2023),('2024',y==2024),('2025',y==2025));wd=(y>=2023)&D.atr.notna()
def show(n,s):
    s=np.sign(s)
    for h,(x,k) in fw.items(): print(f'  {n:10s}{h:8s} 設計 {tst(s[wd&(y<2025)],x[wd&(y<2025)],k)} | '+' | '.join(f'{a} {tst(s[m&wd],x[m&wd],k)}' for a,m in P))
for h,fs in F.items():
    print('■材料',h)
    for n,(k,x) in fs.items(): show(n,x)
print('■期間の合成')
for (ad,h),s in H.items(): show('固適'[ad]+h,s)

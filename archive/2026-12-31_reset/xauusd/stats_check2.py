"""S の後半: 執行の遅れ、変動予測でのロット調整、常時保有(T)を足した時のシャープ。"""
from base3 import *
from crit import *
A,e=load();mix={'A':(1,1,1,0,0),'A+E5':(1,1,1,0,2)};K=dict(dlim=.03,tlim=.065);sr=lambda x:x.mean()/x.std()*252**.5;D=A.D
last=np.flatnonzero(np.r_[A.day[1:]!=A.day[:-1],True]);yr=pd.DatetimeIndex(A.day[last]).year[1:]
print('■執行の遅れ(平均R 0/1/5/30分)')
for s in('C1','C2L','C3','C4','C2'):
    w=e[e.s==s];print(f'  {nm(s):3s}',' '.join(f"{A.bt(np.minimum(w.ei+k,len(A.t)-2),w.d,w.sl,tr=w.tr,xi=w.xi).R.mean():+.3f}" for k in(0,1,5,30)))
print('■変動予測(HAR、1・5・22日、過去だけで再推定)でロットを調整');v=.5*np.log(D.h/D.l)**2-(2*np.log(2)-1)*np.log(D.c/D.o)**2+np.log(D.o/D.c.shift())**2;v=v.clip(lower=1e-8)
F=pd.DataFrame({'a':np.log(v),'b':np.log(v.rolling(5).mean()),'c':np.log(v.rolling(22).mean())}).shift();y=np.log(v);h=pd.Series(np.nan,D.index);ok=F.notna().all(axis=1)
for i in range(82,len(D)):
    tr=ok.values.copy();tr[i:]=False;b=np.linalg.lstsq(np.c_[np.ones(tr.sum()),F[tr]],y[tr],rcond=None)[0];h.iloc[i]=np.exp(b[0]+F.iloc[i].values@b[1:])**.5
real=v**.5;at=(D.atr/D.c.shift());m=h.notna();print(f'  翌日の変動との相関 HAR{np.corrcoef(np.log(h[m]),np.log(real[m]))[0,1]:.2f} ATR20 {np.corrcoef(np.log(at[m]),np.log(real[m]))[0,1]:.2f}')
ra=at/h;mu=(ra/ra.expanding(20).mean()).clip(.5,2).fillna(1.);M=pd.Series(mu.reindex(pd.DatetimeIndex(A.day[e.ei])).fillna(1.).values,e.index)
from crit import *
for n in('A','A+E5'):
    for t,mm in(('なし',None),('あり',M)): r=go(A,e,[.005*v for v in mix[n]],mult=mm,**K);q=r['q'].copy();q[0]=1e7;x=np.diff(q[last])/1e7;print(f"  {n:5s} 調整{t} シャープ{sr(x):.2f} "+' '.join(f'{y}:{sr(x[yr==y]):.2f}' for y in(2023,2024,2025))+f" DD{r['mdd']*100:.1f} {txt(r['m'])}")

from mm_real import always
blk=blocked(A.t,events());u=A.d.utc;at_=D.atr.reindex(pd.DatetimeIndex(A.day)).values;r=go(A,e,[.005*v for v in mix['A+E5']],**K);q=r['q'].copy();q[0]=1e7;x=np.diff(q[last])/1e7
print('■追従型の常時保有を A+E5 に足す(決済日で集計、0.5%)')
for wm in(.5,1.):
    t=pd.DataFrame(always(A.o,A.h,A.l,at_,blk,(u.dt.hour*60+u.dt.minute).values,wm,1,False),columns=['i','x','d','R','mae','res']);y=pd.Series(t.R.values*.005).groupby(A.day[t.x]).sum().reindex(A.day[last[1:]]).fillna(0).values;v=y*x.std()/y.std()
    print(f'  幅{wm}ATR 単独{sr(y):.2f} 相関{np.corrcoef(x,y)[0,1]:+.2f} A+E5 {sr(x):.2f} → 変動を半分にそろえて追加 {sr(x+.5*v):.2f} 年別 '+' '.join(f'{a}:{sr(x[yr==a]):.2f}→{sr((x+.5*v)[yr==a]):.2f}' for a in(2023,2024,2025)))

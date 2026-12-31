"""T012 予定・暦×時間帯の地図(方向は常に買いとして測り、符号を見る)。同じ年・時間帯の平均を引く。偶然=日付の入れ替え。"""
from eng import *
from events import events
A=Data('2025-12-31 23:59');D=A.D;days=D.index[D.index>='2023-01-20'];n=len(days);yr=days.year.values;atr=D.atr.reindex(days).values;o=pd.Series(A.o,A.t);o=o[~o.index.duplicated()]
px=lambda m:o.reindex(days+pd.Timedelta(minutes=m),method='bfill',tolerance=pd.Timedelta('10min')).values
B={'アジア':(195,540),'欧州朝':(540,870),'指標の前まで':(195,869),'指標後の米国':(961,1290),'米国昼':(1080,1290),'終日':(195,1410)}
F_=np.array([(px(b)-px(a))/atr for a,b in B.values()]).T
ev=events();ed={k:set(g.t.dt.normalize()) for k,g in ev.groupby('n')};C={}
for k,s in ed.items():
    x=np.array([d in s for d in days]);C[k+'当日']=x;C[k+'前日']=np.r_[x[1:],False];C[k+'翌日']=np.r_[False,x[:-1]];C[k+'2日前']=np.r_[x[2:],False,False]
al=np.any([C[k+'当日'] for k in ed],0);C['指標なしが3日続く']=~al&~np.r_[False,al[:-1]]&~np.r_[False,False,al[:-2]]
for i,w in enumerate('月火水木金'): C[w]=days.dayofweek.values==i
mo=pd.Series(days.year*12+days.month);r1=mo.groupby(mo).cumcount().values;r2=mo.groupby(mo).cumcount(ascending=False).values
C|={'月初1〜2日':r1<2,'月初3〜5日':(r1>=2)&(r1<5),'月末1〜2日':r2<2,'月末3〜5日':(r2>=2)&(r2<5),'月の中日':(r1>=9)&(r2>=9),'第3金曜の週':np.array([15<=(d+pd.Timedelta(days=4-d.dayofweek)).day<=21 for d in days]),'四半期末の週':(days.month.isin([3,6,9,12]))&(r2<5)}
pr=pd.Series((D.c/D.c.shift()-1)).shift().reindex(days).values;pa=((D.c-D.c.shift())/D.atr).shift().reindex(days).values;cl=((D.c-D.l)/(D.h-D.l)).shift().reindex(days).values
C|={'前日大幅高':pa>.8,'前日大幅安':pa<-.8,'前日が高値引け':cl>.9,'前日が安値引け':cl<.1,'前日の値幅が小':((D.h-D.l)/D.atr).shift().reindex(days).values<.6,'前日の値幅が大':((D.h-D.l)/D.atr).shift().reindex(days).values>1.5}
nm=list(C);X=np.array([np.asarray(C[k],bool) for k in nm]).T;V=np.nan_to_num(F_)
for y in(2023,2024,2025): V[yr==y]-=V[yr==y].mean(0)
def T(X):
    t=[]
    for y in(2023,2024,2025):
        k=yr==y;x=X[k].astype(float);c=x.sum(0);t.append((x.T@V[k])/np.sqrt(np.maximum(c,1))[:,None]/V[k].std(0))
    return np.array(t)
sel=lambda t:np.where((np.sign(t)==np.sign(t[0])).all(0),np.abs(t).min(0),0);t=T(X);a=sel(t);r=np.random.default_rng(0);Z=[]
for _ in range(500):
    p=np.arange(n)
    for y in(2023,2024,2025): k=np.flatnonzero(yr==y);p[k]=r.permutation(k)
    q=sel(T(X[p]));Z.append(((q>=.7).sum(),(q>=1).sum(),q.max()))
Z=np.array(Z);print('検査',a.size,'最小|t|≥0.7/1.0/最大 実際',(a>=.7).sum(),(a>=1).sum(),a.max().round(2),'偶然の中央',np.median(Z,0).round(2),'95%点',np.percentile(Z,95,0).round(2))
for i in np.argsort(-a.ravel())[:16]:
    u,v=np.unravel_index(i,a.shape);k=X[:,u];print(f'{nm[u]:12s} {list(B)[v]:8s} t {t[0,u,v]:+.1f} {t[1,u,v]:+.1f} {t[2,u,v]:+.1f} 平均{np.nanmean(F_[k,v]):+.3f}ATR(年{k.sum()/3:.0f}回) 全日平均{np.nanmean(F_[:,v]):+.3f}')

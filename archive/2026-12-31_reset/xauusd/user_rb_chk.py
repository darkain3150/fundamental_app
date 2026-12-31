"""T043の点検: 主の値の各取引を、同じ損切り幅・RRのまま別の日の同じ時刻へずらす/同時リスク3%/甘い判定だけ通った組の内訳"""
from user_rb import *
T,D,_=run();day=pd.factorize(t.normalize())[0];mi=np.asarray(t.hour*60+t.minute);P={(a,b):i for i,(a,b) in enumerate(zip(day,mi))}
def one(i,g,R,rr=2.,sp=.3,sl_=.05):
    e=o[i]+sp+sl_ if g>0 else o[i]-sl_;st=e-g*R;tp=e+g*rr*R;b=min(n,i+140000);f=0 if g>0 else sp
    a=np.flatnonzero((l[i:b]<=st) if g>0 else (h[i:b]+sp>=st));z=np.flatnonzero((h[i:b]>=tp) if g>0 else (l[i:b]+sp<=tp));a=a[0] if len(a) else 10**9;z=z[0] if len(z) else 10**9
    if a==z==10**9: return g*(c[b-1]+f-e)/R
    if a<=z: k=i+a;x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if a>0 else st)-g*sl_;return g*(x-e)/R
    return rr
for nm,g in(('買い',1),('売り',-1)):
    q=T[T.側==g];base=[one(i,g,R) for i,R in zip(q.i,q.R)];V=[]
    for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21):
        v=[one(P[day[i]+k,mi[i]],g,R) for i,R in zip(q.i,q.R) if (day[i]+k,mi[i]) in P];V.append(round(float(np.mean(v)),2))
    print(nm,'1回あたりR 実際(計算の照合)',round((q.損益/q.R).mean(),3),round(np.mean(base),3),'ずらし11通り',V,'実際以上',sum(x>=np.mean(base) for x in V))
for lot in(.05,.1,.2): print('固定',lot,'同時リスク3%超',int((T.R*lot*15000>300000).sum()),'/',len(T))
g=np.random.default_rng(43)
print('損切り幅 年別中央$',T.R.groupby(t[T.i].year).median().round(1).to_dict(),'保有 中央h',round((T.k-T.i).median()/60,1),'最長日',round((t[T.k]-t[T.i]).days.max(),1),'利確の回の暦日中央',float(np.median((t[T.k]-t[T.i]).days[(T.理由==2).values])))

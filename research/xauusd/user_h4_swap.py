"""T046: スワップを1オンス1晩あたり仮に引いた時の感度(実際の値は未指定。土日も1晩ずつ数える)。取引の並びは変えず、決済時にまとめて引く。区切り+3hの内訳も出す"""
from user_h4_chk import *
for off in(0,3):
    T,D=run(off=off);nt=(t[T.k].normalize()-t[T.i].normalize()).days.values;line(f'区切り+{off}h',T,D);print('  晩の数 平均',round(nt.mean(),1))
    for sw in(0.,.25,.5,1.):
        U=T.copy();U['出']=U.出-nt*sw;X=[row(U,r)[0] for r in RS];b=[d for d in X if lim(d)];e=max(b,key=lambda d:d['平均']);print(f'  スワップ{sw}$/晩 計{((U.出-U.入)/U.R).sum():.1f}R 上限内で基準(原文の読み)を満たすリスク%',[float(d['リスク']) for d in X if ok(d) and lim(d)],'混在も数えて満たす',[float(d['リスク']) for d in X if ok(d) and lim(d) and d['混在連続']==0],'上限内の最大 リスク',float(e['リスク']),'平均',float(e['平均']),'達成',float(e['達成']),'マイナス',e['マイナス'],'連続',e['マイナス連続'],'落込',float(e['初期比の落込']))
T,D=run(off=3);r=(T.損益/T.R).values;P={(a,b):i for i,(a,b) in enumerate(zip(day,mi))};nz=np.zeros(n,no.dtype)
def one(i,R): q,_,_=play(o,h,l,c,np.array([i]),np.array([1]),np.array([R/2]),2.,4.,dm,ND,nz,0,.3,.05);return (q[0][4]-q[0][3])/q[0][5]
V=[round(float(np.mean([one(P[day[i]+k,mi[i]],R) for i,R in zip(T.i,T.R) if (day[i]+k,mi[i]) in P])),2) for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21)];print('+3h ずらし 実際',round(r.mean(),3),V,'実際以上',sum(x>=r.mean() for x in V))
m=row(T,.013)[1];print('+3h 月次% リスク1.3',dict(zip([str(x) for x in pd.period_range('2023-03','2025-12',freq='M')],np.round(m*100,1).tolist())))

"""T011 性質の違う当日決済の損益の流れを合わせると、基準(シャープ約5)に近づくか。s3〜s6 は2023〜2025年を見て選んだので実力より良く出る(上限の目安)。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from map_tod import *
from fund import dirs,intraday
from base3 import load
from events import events,blocked
from box_net import pnl as npnl,sg as ssg,D as DD
from crit import txt
ev=events();q={}
def seg(nm,T_,H,p):
    """1日1回。p=過去の動きの標準化値(±)。損益はその日の普段の値幅(ATR)で割る。R14の停止を適用。"""
    i=ix[T_];e=G[:,ix[1410]] if H=='引け' else G[:,ix[T_+H]];b=blocked((days+pd.Timedelta(minutes=T_+1)).values,ev);w=np.clip(np.nan_to_num(p),-2,2);w[b]=0;r=w*(e-ent[:,i])/atr-np.abs(w)*.4/atr;q[nm]=q.get(nm,0)+np.nan_to_num(r)
for T_ in(750,840,930,990): seg('当日の流れに乗る',T_,'引け',P[T_,'前日終値から'])
for T_ in(420,450): seg('銀が先に動いた後',T_,120,P[T_,'銀-金60'])
seg('上海の朝の戻り',240,120,-P[240,'金15'])
for T_ in(990,1080): seg('銀の行き過ぎの戻り',T_,240 if T_==990 else 120,-P[T_,'銀-金480'])
seg('昼前の買い',750,60,np.ones(n))
Q=pd.DataFrame(q,index=days)
_,e=load();e=e[e.s.isin(['C1','C3','C4'])].copy();last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();e['xi']=np.minimum(e.xi,last.reindex(pd.DatetimeIndex(A.day[e.ei])).values-5);e=e[e.xi-e.ei>=30].reset_index(drop=True)
b=A.bt(e.ei.values,e.d.values,e.sl.values,xi=e.xi.values,ov=True);ag=intraday(dirs(D,A),A,e.ei.values)[0]['適多数'].values==e.d.values;dd=pd.DatetimeIndex(b.t).normalize()
for nm,w in(('C1C3C4',np.ones(len(b))),('C1C3C4 材料一致は3倍',np.where(ag,3.,1.))): Q[nm]=(b.R*w).groupby(dd).sum().reindex(days,fill_value=0.)
M=np.load(S+'pos_15_1.npy');Q['箱の買い(差引)']=pd.Series(npnl(M[:,ssg>0].sum(1)),DD).reindex(days).fillna(0)
sh=lambda x:x.mean()/x.std()*252**.5
print('年率シャープ(コスト後)');print(pd.DataFrame({y:Q[yr==y].apply(sh) for y in(2023,2024,2025)}|{'全体':Q.apply(sh)}).round(2).to_string());print(Q.corr().round(2).to_string())
sd=Q.rolling(120,min_periods=40).std().shift()
def comb(c,nm):
    U=(Q[c]/sd[c]).iloc[60:].fillna(0).sum(axis=1);m=U.groupby(U.index.to_period('M')).sum();o=f'{nm} シャープ {sh(U):.2f} (23 {sh(U[U.index.year==2023]):.2f} 24 {sh(U[U.index.year==2024]):.2f} 25 {sh(U[U.index.year==2025]):.2f})'
    for v in(2,3): x=m/m.mean()*v/100;c_=U.cumsum()/m.mean()*v;o+=f'\n    月平均{v}%にそろえた時: 最悪月{x.min()*100:.1f}% 最大下落{(c_.cummax()-c_).max():.1f}% {txt(x)}'
    print(o)
new=['当日の流れに乗る','銀が先に動いた後','上海の朝の戻り','銀の行き過ぎの戻り','昼前の買い'];comb(new,'新しい5つ');comb(new+['C1C3C4 材料一致は3倍'],'新5+C');comb(new+['C1C3C4 材料一致は3倍','箱の買い(差引)'],'全部');Q.to_pickle(S+'streams.pkl')

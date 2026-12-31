"""T012 「当日の流れ」を1回の売買ではなく連続した持ち高にし、確度(材料の一致・値幅の拡大・金固有の強さ)で大きさを変える。1分空けて約定。R14の停止、当日決済。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from eng import *
    from feat import feats
    from events import events,blocked
    from goal import path,judge,z_,cdf
A=Data('2025-12-31 23:59');F=feats(A);t=F['t'];n=len(t);P=pd.read_pickle(S+'xpred.pkl').reindex(t+pd.Timedelta('15min'))
o=A.o[np.minimum(F['i1']+2,len(A.o)-1)];day=t.normalize();ds=pd.factorize(day)[0];dD=pd.DatetimeIndex(pd.unique(day));m=F['m'];yr=dD.year;blk=blocked((t+pd.Timedelta('16min')).values,events());da=F['da']
dp=np.r_[np.diff(o),0.];endb=np.r_[ds[1:]!=ds[:-1],True];dp[endb]=0
s1=lambda x:x.mean()/x.std()*252**.5 if x.std()>0 else 0
def run(sig,m0=540,m1=1400,step=2,band=.25,cost=.2):
    x=np.nan_to_num(sig/da);q=np.zeros(n);c=0.;u=1/np.where(np.isfinite(da),da,np.inf)
    for i in range(n):
        if endb[i] or m[i]>=m1 or (i and ds[i]!=ds[i-1]): c=0.
        elif m[i]>=m0 and m[i]%(15*step)==0 and abs(x[i]-c)>band*u[i] and not(blk[i] and abs(x[i])>abs(c)): c=x[i]
        q[i]=c
    return np.bincount(ds,q*dp-np.abs(np.diff(np.r_[0.,q]))*cost,len(dD)),q
mv=(F['c']-F['pc'])/da;sgn=np.sign(mv);fd=(F['fL']+F['fM']+F['fS'])*sgn;big=lambda th:np.where(np.abs(mv)>th,sgn,0.);vr=F['datr5'];idio=np.nan_to_num(P['金の説明できない分480'].values)*sgn
W={'一定':1.,'材料':np.where(fd>=1,1,.25),'値幅':np.where(vr>1,1,.3),'金固有':np.where(idio>0,1,.3)};W['材料×値幅']=W['材料']*W['値幅'];W['3つ']=W['材料×値幅']*W['金固有']
C_={'前日終値から |動き|>0.3':big(.3),'|動き|>0.6':big(.6),'連続 ±1まで':np.clip(mv*1.5,-1,1),'アジアの範囲を抜けた側':np.where(F['c']>F['ah'],1.,np.where(F['c']<F['al'],-1.,0.)),'前日高安を抜けた側':np.where(F['c']>F['ph'],1.,np.where(F['c']<F['pl'],-1.,0.))}
C_['5つの平均']=np.mean(list(C_.values()),0);R={}
if __name__=='__main__':
    for a,x in C_.items():
        for w,z in W.items(): r,q=run(x*z);R[a,w]=r;print(f'{a:16s} {w:6s} '+' '.join(f'{y} {s1(r[yr==y]):+.2f}' for y in(2023,2024,2025))+f' 全体{s1(r):+.2f}')
    Q=pd.read_pickle(S+'streams2.pkl')
    for w in('材料','材料×値幅','3つ'):
        X=pd.DataFrame({'流れ':pd.Series(R['5つの平均',w],dD)}).join(Q[['上海の朝の戻り','銀の行き過ぎの戻り','箱']]).fillna(0);sd=X.rolling(120,min_periods=30).std().shift().replace(0,np.nan);u=(X/sd).loc['2023-04-01':].fillna(0).sum(axis=1);u=u/u.rolling(120,min_periods=20).std().shift().fillna(u.iloc[:60].std());nd=u.groupby(u.index.to_period('M')).size().values
        M,lo,_=path(u.values,nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1);j=judge(M);print(f'合成[{w}] シャープ{s1(u):.2f}',{y:round(s1(u[u.index.year==y]),2) for y in(2023,2024,2025)},f'到達型ロット 達成{j[0]*100:.0f}% 平均{j[1]*100:+.2f}% マイナス連続{int(j[2])} 0.x連続{int(j[3])} 最低{(lo-1)*100:.1f}%')

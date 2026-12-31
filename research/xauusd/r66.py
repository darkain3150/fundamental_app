"""66巡目: 暦の日と日をまたぐ戻り。2015〜2021年で選び、2023〜2026年で確かめる。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r60,r59,rb_sig as g
from pandas.tseries.holiday import USFederalHolidayCalendar,GoodFriday
import datetime
from r61 import load,rates,SEG
from r63 import opens
def noon(which):
    F,ms,w,st=load(which);N=r60.width(F);mo,h=opens(which,F);q=g.ny(ms);i=np.flatnonzero((q.hour==12)&(q.minute==0)&(q.dayofweek<5));D=pd.DataFrame(dict(p=mo[i],h=h[i],N=N[i],st=st[i]),index=q[i].normalize());assert D.index.is_unique and not D.st.any();return D
def events(which):
    if which=='now':
        import events as e;E=e.events();c='n' if 'n' in E.columns else [x for x in E.columns if x!='t'][0];return E.rename(columns={c:'n'})[['n','t']]
    return r60.ev_old()
def sigs(D,E):
    """日ごとの向き(その日の12:00から次の行の12:00まで)"""
    d=D.index;S={};m=pd.Series(d.to_period('M'),index=d);a=m.groupby(m.values).cumcount().values+1
    # 月末からの数は、将来の行を見ず、暦(平日−米国の祝日)から決める
    hol=pd.DatetimeIndex(USFederalHolidayCalendar().holidays('2014-01-01','2027-12-31'));gf=pd.DatetimeIndex(GoodFriday.dates('2014-01-01','2027-12-31'));H=hol.union(gf);bd=pd.bdate_range('2014-01-01','2027-12-31').difference(H);M=pd.Series(bd.to_period('M'),index=bd);z=pd.Series(M.groupby(M.values).cumcount(ascending=False).values+1,index=bd).reindex(d).values;a=pd.Series(M.groupby(M.values).cumcount().values+1,index=bd).reindex(d).values
    def add(k,x): S[('買い',)+k]=x.astype(float);S[('売り',)+k]=-x.astype(float)
    for n in range(1,6): add(('月初',n),a==n);add(('月末',n),z==n)
    for n in range(5): add(('曜日',n),d.dayofweek==n)
    ds=d.values;prev=lambda t:np.searchsorted(ds,t.values,side='left')-1
    for nm in('祝日','CPI','NFP','PCE','FOMC'):
        t=(H if nm=='祝日' else pd.DatetimeIndex(sorted(set(E[E.n==nm].t.dt.normalize()))));t=t[(t>d[0])&(t<=d[-1])];b=np.zeros(len(d),bool);c=np.zeros(len(d),bool);b[prev(t)]=True;j=np.searchsorted(ds,t.values,side='right' if nm=='祝日' else 'left');c[j[j<len(d)]]=True;add((nm,'前'),b);add((nm,'後'),c)
    p,N=D.p.values,D.N.values
    for L in(1,2,3,5):
        mv=(p-np.r_[np.full(L,np.nan),p[:-L]])/(N*L**.5)
        for th in(.5,1.):
            for sgn,nm in((1,'買い'),(-1,'売り')):
                x=np.nan_to_num(-sgn*mv)>th
                for h in(1,2,3): S[(nm,'戻り',L,th,h)]=sgn*(pd.Series(x).rolling(h,min_periods=1).max().values)
    return pd.DataFrame(S,index=d) if False else (d,S)
def pnl(D,w,dff,cost,fixed=True,real=False):
    """w: 向き(値幅で割る前)。戻り: 日ごとの損益(値幅単位の大きさ)"""
    x=np.nan_to_num(w/D.N.values);p=D.p.values;mv=np.r_[np.diff(p),0.];ca=np.r_[np.diff(D.index.values).astype('timedelta64[D]').astype(int),0];r=dff.reindex(D.index).values/36500;assert np.isfinite(r).all()
    wd=D.index.dayofweek.values;nt=np.where(wd==2,3,np.where(wd==4,1,1))+np.maximum(ca-np.where(wd==4,3,1),0);c=(cost if fixed else cost*np.nan_to_num(D.N.values))/2+(D.h.values if real else 0)   # 週末の分は水曜に数える。休みで延びた日は足す
    dx=np.abs(np.diff(x,prepend=0.));return pd.Series(x*mv-dx*c-np.maximum(x,0)*p*r*nt,index=D.index)
sh=lambda y:float(y.mean()/y.std()*252**.5) if y.std()>0 else np.nan
if __name__=='__main__':
    dff=rates();T={k:(D:=noon(k),*sigs(D,events(k))) for k in('old','22','now')}
    for k,(D,d,S) in T.items(): print(k,'日数',len(D),D.index[0].date(),D.index[-1].date(),'年ごと',D.groupby(D.index.year).size().to_dict(),'最大の空き',int(np.diff(d.values).max()/np.timedelta64(1,'D')))
    D,d,S=T['old'];m1=(d>='2015-04-01')&(d<'2018-07-01');m2=(d>='2018-07-01')&(d<'2021-07-01');s={};cnt={}
    for k,w in S.items(): y=pnl(D,w,dff,.0106,False);s[k]=min(sh(y[m1]),sh(y[m2]));cnt[k]=min((w[m1]!=0).sum(),(w[m2]!=0).sum())
    s=pd.Series(s.values(),index=pd.Index(list(s),tupleize_cols=False));K=list(s.index);s2=s[[cnt[k]>=30 for k in K]];top=list(s2.sort_values(ascending=False).index[:8]);print('通り',len(s),'回数で外れた',len(s)-len(s2),'両方プラス',int((s2>0).sum()))
    yr=lambda k,a,b,w,**q:pnl(T[k][0],w,dff,400.,**q)[a:str((pd.Timestamp(b)-pd.Timedelta('1D')).date())];nw=('now','2023-01-31','2026-12-01');v2=('22','2021-10-01','2023-01-01');f=lambda y:round(sh(y),2)
    for k in top: print(k,'選ぶ',round(s[k],2),'回数(半分の少ない方)',cnt[k],'2023-26',f(yr(*nw,T['now'][2][k])),'21-22',f(yr(*v2,T['22'][2][k])))
    al=pd.Series([sh(yr(*nw,T['now'][2][k])) for k in s2.index],index=s2.index);print('全体の中央',round(al.median(),2),'順位相関',round(float(s2.rank().corr(al.rank())),2))
    grp={}
    for k in s2.index: grp.setdefault((k[0],k[1] if k[1] in('月初','月末','曜日','戻り') else '出来事'),[]).append(al[k])
    print({k:round(float(np.median(v)),2) for k,v in grp.items()})
    W=lambda k,ks:sum(T[k][2][x] for x in ks)/len(ks);w=W('now',top);seg={k:f(yr('now',a,b,w)) for k,a,b in SEG};v=f(yr(*v2,W('22',top)));rng=np.random.default_rng(66);L=list(s2.index);z=np.array([sh(yr(*nw,W('now',[L[i] for i in rng.choice(len(L),8,replace=False)]))) for _ in range(1000)]);p=float((z<seg['全']).mean()*100)
    F,ms,w0,st=load('now');y0=r60.daily(r60.run(w0.astype(float),*[F[c].values.astype(float) for c in('bo','bc')],st,np.full(len(F),200.),np.zeros(len(F))),ms);y=yr(*nw,w);co=float(pd.concat([y,y0],axis=1).dropna().corr().iloc[0,1]);co5=float(pd.concat([y.resample('W').sum(),y0.resample('W').sum()],axis=1).dropna().corr().iloc[0,1])
    print('上位8をまとめた形',seg,'21-22',v,'実際の気配',f(pnl(T['now'][0],w,dff,100.,real=True)['2023-01-31':'2026-11-30']),'無作為 中央',round(float(np.median(z)),2),'順位',round(p,1),'今の組との相関 日',round(co,2),'週',round(co5,2))
    print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and v>0 and p>=95 and co<=.4 else '通過なし');print('終了')

"""173巡目: 月末の為替予約と仲値を疑い、候補2に足す。決めごとは ../xauusd/TICK_RESULTS.md。元の5分足から、節目の表を使わずに組み直す。使い方: month173.py"""
import os,sys,numpy as np,pandas as pd,fx
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../xauusd/loop',H+'/../xauusd/mine',H+'/../xauusd']
NY,LO,JP='America/New_York','Europe/London','Asia/Tokyo'
class Px:
    """1組の5分足。at(時刻)=その時刻に始まる足の始値(Bid・Ask)。足がなければ値なし(補わない)"""
    def __init__(s,j,yrs):
        t,b,a=fx.raw(fx.PAIR[j],yrs);s.j=j;s.t=t;s.m=(b[:,0]+a[:,0])/2;s.sp=a[:,0]-b[:,0];s.inv=-1. if fx.INV[j] else 1.;L=pd.to_datetime(t*60000,unit='ms',utc=True);yr=L.year.values;q=pd.Series(s.sp).groupby(yr).quantile(.9);s.cs=(np.maximum(s.sp,q.reindex(yr).values)/2+.5*fx.PIP[j])/s.m
        mc=(b[:,3]+a[:,3])/2;d=(L.tz_convert(NY)+pd.Timedelta(hours=7)).tz_localize(None).normalize();x=pd.Series(np.log(mc),index=d).groupby(level=0).last();x=x[x.index.dayofweek<5];s.v=x.diff().rolling(60,min_periods=40).std()
    def at(s,T,late=0):
        k=pd.DatetimeIndex(T).asi8//(60*10**9) if pd.DatetimeIndex(T).unit=='ns' else pd.DatetimeIndex(T).as_unit('ns').asi8//(60*10**9);k=k+late;i=np.searchsorted(s.t,k);i=np.minimum(i,len(s.t)-1);ok=s.t[i]==k;return i,ok
    def trade(s,a,z,w,late=0,cm=1.):
        """w>0=その通貨を買う(ドルを売る)。戻り: 日付、費用前、費用後(1日の揺れの倍数)"""
        i,o1=s.at(a,late);j,o2=s.at(z,late);w=np.asarray(w,float);act=(pd.DatetimeIndex(a).tz_convert(NY)+pd.Timedelta(hours=4)).tz_localize(None).normalize();V=s.v.values[np.maximum(np.searchsorted(s.v.index.values,act.values,'left')-1,0)];k=o1&o2&(w!=0)&np.isfinite(V)&(V>0)&~np.isin(pd.DatetimeIndex(a).as_unit('ms').asi8,STOP);i,j,w,V=i[k],j[k],w[k],V[k]
        g=w*s.inv*np.log(s.m[j]/s.m[i])/V;c=np.abs(w)*(s.cs[i]+s.cs[j])*cm/V;return pd.DataFrame(dict(a=pd.DatetimeIndex(a)[k],g=g,y=g-c,w=w))
STOP=np.zeros(0,'int64')                                                                   # R14・N16: 新規を止める節目(UTC、ミリ秒)
def stops(*files):
    global STOP;o=[]
    for f in files: Z=np.load(fx.W+'mine/'+f);o.append(Z['ms'][Z['st'].astype(bool)])
    STOP=np.unique(np.concatenate(o))
nq=pd.read_csv(fx.W+'fxd/NASDAQCOM.csv',index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna();lr=np.log(nq)
def days(a,b):
    """ロンドンの営業日(元日・クリスマス・土日を除く)。月の最後の営業日を暦だけで決める"""
    d=pd.bdate_range(a,b);return d[~(((d.month==1)&(d.day==1))|((d.month==12)&(d.day==25)))]
def sign(d):
    q=lr[:d-pd.offsets.BDay(2)];s0=lr[:d-pd.offsets.MonthBegin(1)] if d.day>1 else lr[:d-pd.offsets.BDay(21)];n=max((q.index>s0.index[-1]).sum(),1);return float(np.clip((q.iloc[-1]-s0.iloc[-1])/(q.diff().tail(60).std()*n**.5),-1,1))
def month(P,a,b,shift=0,late=0,cm=1.,sg=None,legs='両方'):
    D=days(a,b);M=pd.Series(D,index=D).groupby(D.to_period('M')).agg(list);E=[L[-1-shift] for L in M if len(L)>15];W=np.array([sign(d) for d in E]) if sg is None else sg(E);loc=lambda d,h:pd.DatetimeIndex([x+pd.Timedelta(hours=h) for x in d]).tz_localize(LO).tz_convert('UTC');pv=[D[D.get_loc(d)-1] for d in E];z=loc(E,16);o=[]
    for p in P:
        if legs!='後': o+=[p.trade(t,z,W/3,late,cm).assign(j=p.j,k=k) for k,t in enumerate((loc(pv,16),loc(E,8),loc(E,13)))]
        if legs!='前': o+=[p.trade(z,z+pd.Timedelta(hours=n),-W/3,late,cm).assign(j=p.j,k=3+k) for k,n in enumerate((2,4,6))]
    return pd.concat(o)
def fix(p,a,b,late=0,cm=1.):
    D=pd.bdate_range(a,b);D=D[~(((D.month==1)&(D.day<=3))|((D.month==12)&(D.day==31)))];c=pd.date_range(a,b);c=c[((c.day%5==0)&(c.day<=30))|c.is_month_end];i=np.unique(D.searchsorted(c,'right')-1);d=D[i[i>=0]];loc=lambda h:pd.DatetimeIndex(d+pd.Timedelta(hours=h)).tz_localize(JP).tz_convert('UTC');z=loc(10);o=[p.trade(loc(h),z,-np.ones(len(d))/3,late,cm).assign(j=1,k=k) for k,h in enumerate((-3,3,8))]
    return pd.concat(o+[p.trade(z,loc(h),np.ones(len(d))/3,late,cm).assign(j=1,k=3+k) for k,h in enumerate((12,15,18))])
def daily(t,a,b,c='y'):
    d=pd.DatetimeIndex(t.a).tz_localize(None).normalize();return pd.Series(t[c].values,index=d).groupby(level=0).sum().reindex(pd.bdate_range(a,b),fill_value=0.)
sr=lambda y:float(y.mean()/(y.std()+1e-15)*252**.5)
PER=dict(A=('2006-02-01','2014-12-31',range(2005,2015)),B=('2015-04-01','2024-12-31',range(2014,2025)))
OUT=[('2021-07-01','2023-01-31')]   # 後半のうち、伏せている 2021-10〜2022-12 の前後(選ぶ期間でない所)は数えない
def cut(t): a=pd.DatetimeIndex(t.a).tz_localize(None);k=np.ones(len(t),bool);[k.__iand__(~((a>=pd.Timestamp(x))&(a<=pd.Timestamp(y)))) for x,y in OUT];return t[k]
def main():
    stops('lex_past.npz','lex_select.npz')
    for s,(a,b,yr) in PER.items():
        P=[Px(j,yr) for j in range(7)];U=pd.bdate_range(a,b);U=U[~np.any([(U>=x)&(U<=y) for x,y in OUT],0)];dy=lambda t,c='y':daily(cut(t),a,b,c).reindex(U)
        for n,G in(('月末3',[P[0],P[1],P[3]]),('月末7',P)):
            t=cut(month(G,a,b));y=dy(t);print(s,n,'日数',int((y!=0).sum()),'費用前',round(sr(dy(t,'g')),2),'費用後',round(sr(y),2),'前だけ',round(sr(dy(month(G,a,b,legs='前'))),2),'後だけ',round(sr(dy(month(G,a,b,legs='後'))),2),'5分遅れ',round(sr(dy(month(G,a,b,late=5))),2),'費用1.5倍',round(sr(dy(month(G,a,b,cm=1.5))),2),'いつもドル売り',round(sr(dy(month(G,a,b,sg=lambda E:np.ones(len(E))))),2),flush=True)
            print('  月末からN営業日前',[round(sr(dy(month(G,a,b,shift=k))),2) for k in range(1,11)],'年ごと',(y.groupby(y.index.year).sum()).round(1).to_dict())
            m=pd.DatetimeIndex(t.a).tz_localize(None).to_period('M');e=(t.g-t.y).values;r=np.random.default_rng(0);u=np.unique(m);ix=np.searchsorted(u,m);di=U.searchsorted(pd.DatetimeIndex(t.a).tz_localize(None).normalize());ok=di<len(U);Z=[]
            for _ in range(2000): h=np.bincount(di[ok],((t.g.values*r.choice([-1.,1.],len(u))[ix])-e)[ok],minlength=len(U));Z.append(sr(h))
            print('  向きを入れ替えた2000通り 中央',round(float(np.median(Z)),2),'95%点',round(float(np.quantile(Z,.95)),2),'位置',round(float(np.mean(np.array(Z)<sr(y))*100),2),flush=True)
        t=fix(P[1],a,b);print(s,'仲値 費用前',round(sr(dy(t,'g')),2),'費用後',round(sr(dy(t)),2),'5分遅れ',round(sr(dy(fix(P[1],a,b,5))),2),'費用1.5倍',round(sr(dy(fix(P[1],a,b,cm=1.5))),2),'年ごと',(lambda y:y.groupby(y.index.year).sum().round(1).to_dict())(dy(t)),flush=True)
if __name__=='__main__': main()

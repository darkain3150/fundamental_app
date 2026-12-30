"""T002 地合いスコアの検証。計画は PREREG_REGIME.md。使い方: XAU_WORK=... python regime.py 2025-12-31"""
import sys,json
from eng import *
from sig import signals
from pandas.tseries.offsets import BDay
X2=S+'ext2/'
def fr(n): x=pd.read_csv(X2+n+'.csv',index_col=0,parse_dates=True).iloc[:,0]; return pd.to_numeric(x,errors='coerce').dropna()
def dxy():
    e=pd.read_csv(X2+'ecb.csv',usecols=['CURRENCY','TIME_PERIOD','OBS_VALUE'],parse_dates=['TIME_PERIOD']).pivot(index='TIME_PERIOD',columns='CURRENCY',values='OBS_VALUE').astype(float).dropna()
    u=e.USD; return 50.14348112*u**-.576*(e.JPY/u)**.136*(u/e.GBP)**-.119*(e.CAD/u)**.091*(e.SEK/u)**.042*(e.CHF/u)**.036
def scores(D):
    """D.index の各日の取引開始前に分かる値だけで作る"""
    al=lambda x,lag,lim=7:(lambda y:y[~y.index.duplicated(keep='last')].reindex(D.index,method='ffill',tolerance=pd.Timedelta(days=lim)))(x.set_axis(x.index+(BDay(lag) if lag<5 else pd.Timedelta(days=lag))))
    z=lambda x,k:(lambda c:c/c.rolling(250).std())(x.diff(k))
    q=pd.concat([z(fr('DFII10'),20),z(fr('DGS2'),20)],axis=1,sort=True).mean(axis=1,skipna=False).dropna()
    f=pd.DataFrame(index=D.index);rz=al(q,2);f['L1']=np.where(rz<-.5,1,np.where(rz>.5,-1,0));f.loc[rz.isna(),'L1']=np.nan
    x=dxy();w=x.ewm(span=50,min_periods=50).mean();dz=al(x-w,1);f['L2']=-np.sign(dz)
    c=D.c.shift();gm=c>D.c.ewm(span=50,min_periods=50).mean().shift();r20=al(fr('DFII10').diff(20),2);f['L2b']=((dz>0)&(r20>0)&gm)*1.
    o=al(fr('DCOILWTICO').where(lambda v:v>0).pct_change(20),2,10);b=al(fr('T10YIE').diff(20),2);t2=al(fr('DGS2').diff(20),2);f['L3']=np.where((o>0)&(b>0),-np.sign(t2),0.)
    v=al(z(pd.read_csv(S+'ext/VIXCLS.csv',index_col=0,parse_dates=True).iloc[:,0].pipe(pd.to_numeric,errors='coerce').dropna(),5),2);d5=al(x.pct_change(5),1);f['L4']=np.where(v>1,np.where(d5>0,-1,1),0.)
    k=pd.DataFrame(json.load(open(X2+'cot.json')));k.index=pd.to_datetime(k.report_date_as_yyyy_mm_dd);k=k.sort_index();k=k[~k.index.duplicated()]
    m=(k.m_money_positions_long_all.astype(float)-k.m_money_positions_short_all.astype(float))/k.open_interest_all.astype(float)
    p=m.rolling(156,min_periods=100).rank(pct=True);p[(p.index>='2025-10-01')&(p.index<'2026-01-01')]=np.nan;p=al(p.dropna(),6,9);f['L5']=np.where(p>=.9,-1,np.where(p<=.1,1,0));f.loc[p.isna(),'L5']=np.nan
    f['TOTAL']=f[['L1','L2','L2b','L3','L4','L5']].fillna(0).sum(axis=1);f.loc[D.index<D.index[60],:]=np.nan
    return f
def welch(a,b):
    if min(len(a),len(b))<8: return np.nan,np.nan,np.nan
    se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b));return a.mean()-b.mean(),(a.mean()-b.mean())/se,2.8*se
if __name__=='__main__':
    END=sys.argv[1];A=Data(END+' 23:59');D=A.D;f=scores(D);yr=D.index.year
    print('0) スコアの日数 (-1/0/+1/欠損)');[print('  ',c,[int((np.sign(f[c])==k).sum()) for k in(-1,0,1)],int(f[c].isna().sum()),'年別平均',f[c].groupby(yr).mean().round(2).to_dict()) for c in f]
    print('   合成DXY',dxy().iloc[[0,-1]].round(1).to_dict())
    print('1) 同じ日の相関(年別)');g=np.log(D.c).diff();ge=A.d[A.m<=15*60+15].groupby(A.day[A.m<=15*60+15]).c.last();ge=np.log(ge).diff()
    for n,s in (('実質10年',fr('DFII10').diff()),('名目10年',fr('DGS10').diff()),('2年',fr('DGS2').diff()),('期待インフレ10年',fr('T10YIE').diff()),('原油',fr('DCOILWTICO').pct_change())):
        j=pd.concat([g,s],axis=1,sort=True).dropna();print('  ',n,{y:round(q.iloc[:,0].corr(q.iloc[:,1]),2) for y,q in j.groupby(j.index.year)})
    j=pd.concat([ge,np.log(dxy()).diff()],axis=1,sort=True).dropna();print('   合成DXY(同時刻)',{y:round(q.iloc[:,0].corr(q.iloc[:,1]),2) for y,q in j.groupby(j.index.year)})
    fw={'1日':(D.c-D.o)/D.atr,'5日':(D.c.shift(-4)-D.o)/D.atr,'20日':(D.c.shift(-19)-D.o)/D.atr};rg=(D.h-D.l)/D.atr;P=[('設計23-24',yr<2025),('確認25',yr==2025)]
    if END>'2026': P.append(('26',yr==2026))
    print('2) 方向: +1の日 と -1の日 の平均(ATR) [件数]  4) 値幅/ATR')
    for c in f:
        for nm,m in P:
            s=np.sign(f[c]);o=f'   {c:5s} {nm} '
            for h,x in fw.items(): o+=f"{h} {x[(s>0)&m].mean():+.2f}/{x[(s==0)&m].mean():+.2f}/{x[(s<0)&m].mean():+.2f} "
            print(o,[int(((s==k)&m).sum()) for k in(1,0,-1)],'値幅 '+'/'.join('%.2f'%rg[(s==k)&m].mean() for k in(1,0,-1)))
    print('3) 確度調整: 一致 - 不一致 の平均R');e=signals(A);B={}
    for s in('C1','C3','C4','C2L'):
        q=e[e.s==s];b=A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi);b['day']=pd.DatetimeIndex(b.t).normalize();B[s]=b
    B['C1+C3+C4']=pd.concat([B[k] for k in('C1','C3','C4')]);F=f.values;ix={k:D.index.get_indexer(b.day) for k,b in B.items()}
    def tab(F,show):
        T=[]
        for k,b in B.items():
            y=pd.DatetimeIndex(b.t).year;R=b.R.values;d=b.d.values
            for j,c in enumerate(f.columns):
                v=F[ix[k],j]*d;r=[]
                for nm,m in (('23-24',y<2025),('25',y==2025),('26',y==2026),('23-25',y<2026)):
                    if nm=='26' and END<'2026': continue
                    a_,n_,b_=R[(v>0)&m],R[(v==0)&m],R[(v<0)&m];x,t,md=welch(a_,b_);r.append((nm,x,t,md,len(a_),len(n_),len(b_),a_.mean() if len(a_) else np.nan,n_.mean() if len(n_) else np.nan,b_.mean() if len(b_) else np.nan))
                T.append(r[-1][2])
                if show and not np.isnan(r[0][1]): print(f'   {k:9s}{c:6s}'+' | '.join(f'{q[0]} 差{q[1]:+.3f} t{q[2]:+.1f} 最小差{q[3]:.2f} ({q[7]:+.2f}/{q[8]:+.2f}/{q[9]:+.2f}; {q[4]},{q[5]},{q[6]})' for q in r))
        return np.array(T,float)
    t0=tab(F,True);rng=np.random.default_rng(1);n=len(F);mx=[]
    import warnings;warnings.simplefilter('ignore')
    for _ in range(300): mx.append(np.nanmax(np.abs(tab(np.vstack([F[:60],np.roll(F[60:],rng.integers(20,n-80),axis=0)]),False))))
    k=int(np.nanargmax(np.abs(t0)));print(f'検定数 {np.isfinite(t0).sum()} 最大|t|={np.nanmax(np.abs(t0)):.2f} ({list(B)[k//len(f.columns)]},{f.columns[k%len(f.columns)]}) 偶然の確率(最大値基準)={np.mean(np.array(mx)>=np.nanmax(np.abs(t0))):.3f} 5%境界|t|={np.quantile(mx,.95):.2f}')

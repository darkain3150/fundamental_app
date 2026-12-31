"""T009 方向(ファンダメンタル)と執行シグナル(5分足)。計画は PREREG_DAY.md。"""
from port import *
from events import events,blocked
from regime import fr,dxy,BDay,json
import pandas as pd
def gld():
    g=pd.read_excel(S+'ext/gldh.bin',sheet_name='US GLD Historical Archive');g.index=pd.to_datetime(g['Date'],format='%d-%b-%Y');return pd.to_numeric(g['Tonnes of Gold'],errors='coerce').dropna().sort_index()
def macro():
    """発表日ごとの『発表当時の値 − 直近の平均』。+は金に強気(弱い・鈍化)。"""
    R=[]
    for s,k,sg,how in(('CPILFESL',3,-1,'pct'),('PCEPILFE',3,-1,'pct'),('PAYEMS',12,-1,'diff'),('UNRATE',3,1,'lvl'),('RSAFS',3,-1,'pct')):
        x=pd.read_csv(S+f'ext3/{s}.csv',index_col=0).apply(pd.to_numeric,errors='coerce');p=None
        for c in x:
            v=x[c].dropna();l=v.index[-1]
            if p is not None and l!=p:
                y=v.pct_change() if how=='pct' else v.diff() if how=='diff' else v;y=y.dropna();R.append((s,pd.Timestamp(c[-8:]),sg*(y.iloc[-1]-y.iloc[-1-k:-1].mean())))
            p=l
    r=pd.DataFrame(R,columns=['s','d','x']);r['z']=r.x/r.groupby('s').x.transform(lambda q:q.abs().expanding().mean());return r.sort_values('d').reset_index(drop=True)
def factors(D,A,win=60,cut=.1):
    ix=D.index
    def al(x,lag,lim=7,bd=True): y=x.dropna().copy();y.index=y.index+(BDay(lag) if bd else pd.Timedelta(days=lag));y=y[~y.index.duplicated(keep='last')].sort_index();return y.reindex(ix,method='ffill',tolerance=pd.Timedelta(days=lim))
    r10,r2,r1=fr('DFII10'),fr('DGS2'),fr('DGS1');dx=np.log(dxy());g=np.log(gld());g=g[g.index>='2020'];pol=fr('DFEDTARU');lg=np.log(D.c)
    F={'長':{'実質10年':('r10',-al(r10.diff(60),2)),'ドル':('dx',-al(dx.diff(60),1)),'GLD':('g',al(g.diff(60),2)),'利下げ織込み':(None,-al((r1-pol.reindex(r1.index,method='ffill')),2))},
       '中':{'2年':('r2',-al(r2.diff(20),2)),'実質10年':('r10',-al(r10.diff(20),2)),'ドル':('dx',-al(dx-dx.ewm(span=50,min_periods=50).mean(),1)),'GLD':('g',al(g.diff(20),2))},
       '短':{'2年':('r2',-al(r2.diff(5),2)),'ドル':('dx',-al(dx.diff(5),1)),'GLD':('g',al(g.diff(5),2))}}
    k=pd.DataFrame(json.load(open(X2C)));k.index=pd.to_datetime(k.report_date_as_yyyy_mm_dd);k=k.sort_index();k=k[~k.index.duplicated()]
    m=(k.m_money_positions_long_all.astype(float)-k.m_money_positions_short_all.astype(float))/k.open_interest_all.astype(float);p=m.rolling(156,min_periods=100).rank(pct=True);p[(p.index>='2025-10-01')&(p.index<'2026-01-01')]=np.nan
    p=al(p,6,9,False);F['長']['投機筋']=(None,pd.Series(np.where(p>=.9,-1.,np.where(p<=.1,1.,0.)),ix).where(p.notna()))
    q=macro();z=pd.Series(0.,ix)
    for d,v in zip(q.d,q.z):
        i=ix.searchsorted(d,side='right');z.iloc[i:i+5]+=np.clip(v,-3,3)
    F['短']['指標']=(None,z)
    # 適応の重み: 金の日次変化と材料の日次変化の60日相関(理屈の符号に合わせる)。使う材料と同じ遅れで参照
    k15=A.m<=915;ge=np.log(pd.Series(A.c[k15]).groupby(A.day[k15]).last())   # ECBのレートと同じ頃(サーバー15:15)の金
    w={}
    for n,x,sg in(('r10',r10,-1),('r2',r2,-1),('dx',dx,-1),('g',g,1)):
        j=pd.concat([(ge if n=='dx' else lg).diff(),x.diff()],axis=1,sort=True).dropna();c=sg*j.iloc[:,0].rolling(win,min_periods=win*2//3).corr(j.iloc[:,1]);w[n]=al(c.where(c>=cut,0.).where(c.notna()),2)
    return F,w
X2C=S+'ext2/cot.json'
def dirs(D,A,win=60,cut=.1):
    F,w=factors(D,A,win,cut);O={};H={}
    for ad in(0,1):
        for h,fs in F.items():
            a=pd.DataFrame({n:np.sign(x) for n,(k,x) in fs.items()});b=pd.DataFrame({n:(w[k] if (ad and k) else pd.Series(1.,D.index)) for n,(k,x) in fs.items()}).where(a.notna())
            H[ad,h]=((a*b).sum(axis=1)/b.sum(axis=1).replace(0,np.nan))   # 当日ドル円は時刻ごとに足す
    return H
def intraday(H,A,ei):
    """シグナル時刻ごとの向き10通り。短期に当日のドル円(前日終値比)を1票として足す。"""
    D=A.D;day=pd.DatetimeIndex(A.day[ei]);t=pd.DatetimeIndex(A.t[ei]);u=pd.read_parquet(S+'USDJPY_u.pq').set_index('srv').c
    pc=u.resample('1D').last().dropna();pc=pc.shift().reindex(day).values;v=u.reindex(t-pd.Timedelta('1min'),method='ffill',tolerance=pd.Timedelta('10min')).values;jp=-np.sign(v/pc-1);R={}
    ns={'短':4}
    for ad in(0,1):
        L=np.sign(H[ad,'長'].reindex(day).values);M=np.sign(H[ad,'中'].reindex(day).values);s=H[ad,'短'].reindex(day).values*4;Sx=np.sign(np.nansum([s,jp],axis=0));L,M=np.nan_to_num(L),np.nan_to_num(M);z=L+M+Sx;n='固適'[ad]
        R[n+'長期']=L;R[n+'中期']=M;R[n+'短期']=Sx;R[n+'多数']=np.where(abs(z)>=2,np.sign(z),0);R[n+'全一致']=np.where(abs(z)==3,np.sign(z),0)
    return pd.DataFrame(R),np.isnan(jp).sum()
def triggers(A):
    d=A.d.assign(i=np.arange(len(A.d)));g=d.groupby(d.srv.dt.floor('5min')).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),v=('v','sum'),i=('i','last'))
    c=g.c;T={};em=c.ewm(span=20,adjust=False).mean();up=em>em.shift(12);T['T1',1]=(g.l<=em)&(c>em)&up&(c.shift()>em.shift());T['T1',-1]=(g.h>=em)&(c<em)&(em<em.shift(12))&(c.shift()<em.shift())
    x=c.diff();r=100-100/(1+x.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()/(-x.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean());T['T2',1]=(r>=30)&(r.shift()<30);T['T2',-1]=(r<=70)&(r.shift()>70)
    hh=g.h.rolling(12).max().shift();ll=g.l.rolling(12).min().shift();T['T3',1]=(c>hh)&(c.shift()<=hh.shift());T['T3',-1]=(c<ll)&(c.shift()>=ll.shift());T['T4',1]=(g.l<ll)&(c>ll);T['T4',-1]=(g.h>hh)&(c<hh)
    dy=g.index.normalize();tp=(g.h+g.l+c)/3;cv=g.v.groupby(dy).cumsum();vw=(tp*g.v).groupby(dy).cumsum()/cv;sd=(((tp*tp*g.v).groupby(dy).cumsum()/cv-vw**2).clip(lower=0))**.5;T['T5',1]=(c>vw-sd)&(c.shift()<(vw-sd).shift());T['T5',-1]=(c<vw+sd)&(c.shift()>(vw+sd).shift())
    m=g.index.hour*60+g.index.minute;T['T0',1]=T['T0',-1]=pd.Series(np.isin(m,(595,970)),g.index)
    last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();E=events();O=[]
    for (n,s),k in T.items():
        ei=g.i.values[np.asarray(k)]+1;ei=ei[ei<len(A.t)-1];q=pd.DataFrame(dict(T=n,ei=ei,d=s));mm=A.m[ei];q=q[(mm>=540)&(mm<=1290)];O.append(q)
    q=pd.concat(O).sort_values(['T','ei'],kind='stable').reset_index(drop=True);q['xi']=last.reindex(pd.DatetimeIndex(A.day[q.ei])).values-5
    q=q[(q.xi-q.ei>=30)&~blocked(A.t[q.ei],E)];return q.reset_index(drop=True)
def dstat(b,m=None):
    """日ごとに合計して t を出す。単位は R。"""
    if m is not None: b=b[m]
    if len(b)<20: return np.nan,np.nan,len(b)
    s=b.R.groupby(pd.DatetimeIndex(b.t).normalize()).agg(['sum','size']);mu=b.R.mean();e=s['sum']-mu*s['size'];return mu,mu*len(b)/(e**2).sum()**.5,len(b)

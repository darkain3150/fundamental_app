"""T019 材料(金利・ドル・期待インフレ・原油・警戒・持ち高・発表)の状態量。1時間足で使う。日次の値は台帳の遅れ(FREDは2営業日、ドルは1営業日、COTは6日)を入れてから足す。"""
from feat4 import *
from fund import gld,macro,fr,dxy,BDay,json,X2C
def daily(D):
    ix=D.index;R={}
    def al(x,lag,lim=7,bd=True):
        y=x.dropna().copy();y.index=y.index+(BDay(lag) if bd else pd.Timedelta(days=lag));y=y[~y.index.duplicated(keep='last')].sort_index();return y.reindex(ix,method='ffill',tolerance=pd.Timedelta(days=lim))
    z=lambda x,k,n=250:x.diff(k)/x.diff(k).rolling(n,min_periods=n//2).std();pr=lambda x,n:x.rolling(n,min_periods=n//2).rank(pct=True)
    r10,r2,be,oil,vix=fr('DFII10'),fr('DGS2'),fr('T10YIE'),fr('DCOILWTICO'),fr('VIXCLS') if __import__('os').path.exists(S+'ext2/VIXCLS.csv') else pd.to_numeric(pd.read_csv(S+'ext/VIXCLS.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();n10=fr('DGS10')
    dx=np.log(dxy());g=np.log(gld());g=g[g.index>='2020'];gv=pd.to_numeric(pd.read_csv(S+'gvz_t.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna()
    for n,x,lag in(('R',r10,2),('N',r2,2),('BE',be,2),('DX',dx,1),('OI',oil,2),('GL',g,2),('VX',vix,2),('GV',gv,2)):
        for k in(1,5,20): R[f'{n}{k}']=al(z(x,k),lag)
        R[n+'p']=al(pr(x,60),lag)
    cu=(n10-r2).dropna();R['CU20']=al(z(cu,20),2);R['DXE']=al(dx-dx.ewm(span=50,min_periods=50).mean(),1)*100;R['VXl']=al(pr(vix,250),2);R['GVl']=al(pr(gv,250),2)
    s=np.sign(g.diff().round(6)).values;q=np.zeros(len(s))
    for i in range(1,len(s)): q[i]=q[i-1] if s[i]==0 or s[i]!=s[i] else (q[i-1]+s[i] if q[i-1]*s[i]>0 else s[i])
    R['GLn']=al(pd.Series(q,g.index),2)
    k=pd.DataFrame(json.load(open(X2C)));k.index=pd.to_datetime(k.report_date_as_yyyy_mm_dd);k=k.sort_index();k=k[~k.index.duplicated()];oi=k.open_interest_all.astype(float);L_,S_=k.m_money_positions_long_all.astype(float),k.m_money_positions_short_all.astype(float)
    off=lambda p:p.where(~((p.index>='2025-10-01')&(p.index<'2026-01-01')))
    for n,x in(('CP',pr((L_-S_)/oi,156)),('CL',z(L_/oi,4,104)),('CS',z(S_/oi,4,104)),('CO',z(np.log(oi),4,104)),('CSp',pr(S_/oi,156))): R[n]=al(off(x),6,9,False)
    lc=np.log(D.c)
    for k_ in(1,5,20): R[f'GC{k_}']=(lc.diff(k_)/lc.diff(k_).rolling(250,min_periods=60).std()).shift()
    q=macro();w=pd.Series(0.,ix)
    for d,v in zip(q.d,q.z):
        i=ix.searchsorted(d,side='right');w.iloc[i:i+5]+=np.clip(v,-3,3)
    R['MZ']=w;rg=(D.h-D.l)/D.c.shift()*100;iv=al(gv/252**.5,2)/rg.rolling(20).mean().shift();R['IV']=iv;R['IVp']=iv.rolling(250,min_periods=60).rank(pct=True);return pd.DataFrame(R)
def feats5(A,F):
    day=pd.DatetimeIndex(F['day']);X=daily(A.D).reindex(day);X={k:X[k].values.astype(float) for k in X}
    # 発表: 直前の値段と、発表から60分の高安・終値(60分たった後だけ)。次の発表までの時間(日程は事前に公表)
    E=events();ts=A.d.srv.values.astype('datetime64[ns]');te=(F['t']+pd.Timedelta('60min')).values.astype('datetime64[ns]');ev=E.t.values.astype('datetime64[ns]');kd=E.n.map(dict(CPI=1,NFP=2,PCE=3,FOMC=4)).values;H=np.timedelta64(60,'m');W=np.full((6,len(ev)),np.nan)
    for i,e in enumerate(ev):
        p,q=np.searchsorted(ts,e),np.searchsorted(ts,e+H)
        if p>0 and q>p and ts[p]-e<np.timedelta64(5,'m'): W[:,i]=A.c[p-1],A.h[p:q].max(),A.l[p:q].min(),A.c[q-1],kd[i],i
    j=np.searchsorted(ev+H,te,side='right')-1;ok=j>=0
    for n,r in zip(('ep','eh','el','ec','ek'),W): X[n]=np.where(ok,r[np.maximum(j,0)],np.nan)
    X['eA']=np.where(ok,(te-ev[np.maximum(j,0)])/np.timedelta64(1,'h'),np.nan);j2=np.searchsorted(ev,te,side='left');X['nx']=np.where(j2<len(ev),(ev[np.minimum(j2,len(ev)-1)]-te)/np.timedelta64(1,'h'),np.nan);X['nk']=np.where(j2<len(ev),kd[np.minimum(j2,len(ev)-1)],np.nan).astype(float);return X
if __name__=='__main__':
    def g(e): A=Data(e);F=feats(A);return F,feats5(A,F)
    Fa,Xa=g('2025-12-31 23:59');bad={}
    k=Fa['t']>='2023-01-20';print('欠損%',{n:round(np.isnan(x[k]).mean()*100,1) for n,x in Xa.items() if np.isnan(x[k]).mean()>.005})
    for e in('2024-03-13 15:59','2025-06-19 11:59'):
        Fb,Xb=g(e);n=len(Fb['c'])
        for k in Xb:
            x,y=np.asarray(Xa[k],float)[:n],np.asarray(Xb[k],float);d=~(np.isclose(x,y,atol=1e-6)|(np.isnan(x)&np.isnan(y)))
            if d.any(): bad[k,e]=(int(d.sum()),str(Fa['t'][np.flatnonzero(d)[0]]))
    print('状態量',len(Xa),'不一致',bad)

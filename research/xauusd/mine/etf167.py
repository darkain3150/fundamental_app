"""167巡目: 倍率型ETFの注文の量で、反動を取る日を選ぶ。決めごとは TICK_RESULTS.md"""
import os,glob,force165 as f,numpy as np,pandas as pd
sr=f.sr;R=os.environ['XAU_WORK']+'/';rd=lambda t:pd.read_csv(R+f'etf167/{t}.csv')
def aum(t):
    d=rd(t);d['d']=pd.to_datetime(d.Date);d=d.sort_values('d').set_index('d');a=pd.to_numeric(d['Assets Under Management'],errors='coerce');chk=(a/(pd.to_numeric(d.NAV)*pd.to_numeric(d['Shares Outstanding (000)'],errors='coerce')*1000)-1).abs();print(t,'日数',len(d),d.index[0].date(),d.index[-1].date(),'重複',d.index.duplicated().sum(),'欠け',int(a.isna().sum()),'最大の空き',d.index.to_series().diff().dt.days.max(),'残高=単価×口数 のずれの最大',round(float(chk[a.notna()].max()),4),'残高 年の中央 百万$',(a.groupby(a.index.year).median()/1e6).round().astype(int).to_dict());return a.dropna()
U,V=aum('UGL'),aum('GLL');K=(2*U+6*V).dropna();P5=np.load(f.M+'past_05.npz');LO=np.load(f.M+'late.npy').astype(float)
for fn in('lex_past.npz','lex_select.npz'):
    X=f.prep(f.open_(fn));c2=P5['W'][np.searchsorted(P5['ms'],X.ms)] if 'past' in fn else f.judge.cand2(X);wk=X.wk;P=[wk&(X.db==i) for i in range(3)]+[wk];F=lambda v:[round(float(sr(v[p])),2) for p in P]
    b,c=f.at(X,810),f.at(X,930);d=pd.DataFrame(dict(b=b,c=c,e=b.shift())).dropna().astype(int);d=d[(d.e<d.b)&(d.b<d.c)];k=K.reindex(K.index.union(d.index)).ffill(limit=5).shift().reindex(d.index)
    d['r']=X.x[d.b]/X.x[d.e]-1;d['k']=k;d['F']=d.k*d.r;d['m']=(X.x[d.b]-X.x[d.e])/np.where(X.N[d.b]>0,X.N[d.b],np.nan);q=lambda s:s.abs()>s.abs().rolling(250,min_periods=200).quantile(.8).shift();ok=d.k.notna()&d.m.notna();y=d[ok];print('==',fn,'使える日',len(y),'量の見積もり 年の80%点 百万$',(y.F.abs().groupby(y.index.year).quantile(.8)/1e6).round(1).to_dict())
    base=f.bd(X,c2);n=lambda w:(lambda z:z[0]-z[1])(f.run(X,w));a0=n(base)
    for nm,s in(('量で選ぶ',y.F),('動きだけで選ぶ',y.m)):
        on=q(s);z=y[on];w=f.hold(X,z.b,z.c,-np.sign(z.r));g,c=f.run(X,w);h=.5*f.run(X,c2)[0][wk].std()/g[wk].std();a1=n(base+h*w);print(nm,'日数',len(z),'費用前',F(g),'費用後',F(g-c),'5分遅れ 費用後' if 'select' in fn else '',(lambda t:F(t[0]-t[1]))(f.run(X,w,LO)) if 'select' in fn else '','足した差',[round(float(sr(a1[p])-sr(a0[p])),3) for p in P])
    o=q(y.F)&q(y.m);print('両方で選ばれた日の割合',round(float(o.sum()/q(y.F).sum()),2))

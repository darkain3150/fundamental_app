"""Own views held for weeks, from information not used before. Each score: + = this currency should gain. Known-time lags: market 2 business days, weekly +7 days, monthly +50 days after month end.
OECD leading/confidence indicators are left out: they are recomputed backwards and would leak the future."""
import json,warnings;warnings.filterwarnings('ignore');from lf27 import *;import ext
D=ext.D;fr=lambda s:ext.fr(s)[:ext.END];nan=np.nan
def day(s,lag=2):s=s[~s.index.duplicated()].sort_index();return s.reindex(ix.union(s.index)).ffill(limit=12).reindex(ix).shift(lag)
def wk(s,lag=7):s=s.copy();s.index=s.index+pd.Timedelta(days=lag);s=s[~s.index.duplicated()];return s.reindex(ix.union(s.index)).ffill(limit=12).reindex(ix)
def mth(s,lag=50):
    s=s[~s.index.duplicated()].copy();s.index=s.index+pd.offsets.MonthEnd(1)+pd.Timedelta(days=lag);u=ix.union(s.index);return s.reindex(u).ffill(limit=130).reindex(ix)
def ctry(pat,f=lambda s:s,m=None,lag=50):
    o={}
    for c in C8:
        a,b=dict(USD=('US','US'),EUR=('EZ','XM'),JPY=('JP','JP'),GBP=('GB','GB'),CHF=('CH','CH'),AUD=('AU','AU'),CAD=('CA','CA'),NZD=('NZ','NZ'))[c]
        for q in([m[c]] if m and c in m else [pat.format(a=a,b=b)]):
            try:o[c]=mth(f(fr(q)),lag)
            except Exception:o[c]=pd.Series(nan,ix)
    return pd.DataFrame(o)[C8]
v2=lambda s,vec:pd.DataFrame(np.outer(s.to_numpy(float),vec),ix,C8);usd=lambda s:v2(s,[1]+[-1/7]*7)
def ts(s,k=750):return ((s-s.rolling(k,min_periods=250).mean())/s.rolling(k,min_periods=250).std()).clip(-3,3)
chg=lambda s,k:s-s.shift(k);lg=np.log;VW={}
def add(f,n,s):VW[f,n]=s
risk=np.array([B[c] for c in C8],float)*-1.;risk=np.array([0,-.1,.2,1,-1,.6,-1,.8])
# 1 real value
RB=ctry('RB{b}BIS',np.log);RN=ctry('RN{b}BIS',np.log)
for k in(60,120):add('real value',f'cheap against own {k//12}y real average',-ctry('RB{b}BIS',lambda s,k=k:lg(s)-lg(s).rolling(k,min_periods=k//2).mean()))
add('real value','cheap and no longer falling',(-ctry('RB{b}BIS',lambda s:lg(s)-lg(s).rolling(60,min_periods=30).mean())).where(m(60)*-ctry('RB{b}BIS',lambda s:lg(s)-lg(s).rolling(60,min_periods=30).mean())>0,0));add('real value','real value rising 12m',chg(RB,250));add('real value','inflation gap erodes 3y',-(chg(RB,750)-chg(RN,750)))
# 2 inflation & policy reaction
cp=ctry('CPALTT01{a}M659N',m=dict(EUR='CP0000EZ19M086NEST',AUD='CPALTT01AUQ659N',NZD='CPALTT01NZQ659N'));cp['EUR']=mth((lg(fr('CP0000EZ19M086NEST'))*100).diff(12));cp['AUD']=mth(fr('CPALTT01AUQ659N'),140);cp['NZD']=mth(fr('CPALTT01NZQ659N'),140)
add('inflation','high inflation -> tighter policy',z0(cp).clip(-4,4));add('inflation','inflation accelerating 6m',z0(chg(cp,125)));add('inflation','high real 3m rate',R3-cp);add('inflation','high real 10y yield',Y10-cp);add('inflation','policy behind the curve gets punished',z0(R3-cp).where(z0(cp)>0,0))
# 3 growth & jobs
un=ctry('LRHUTTTT{a}M156S');add('growth','unemployment falling 6m',-chg(un,125));add('growth','unemployment falling 12m',-chg(un,250));sp=ctry('SPASTT01{a}M661N',np.log,lag=20)
for k in(60,250):add('growth',f'own stock market leads {k}d',z0(chg(sp,k)));add('stock hedging',f'own stocks up -> foreign holders sell currency {k}d',-z0(chg(sp,k)))
# 4 trade
xp,im=ctry('XTEXVA01{a}M667S'),ctry('XTIMVA01{a}M667S');tb=(xp-im)/(xp+im);add('trade','surplus countries',tb.rolling(250,min_periods=100).mean());add('trade','balance improving 12m',chg(tb.rolling(60,min_periods=20).mean(),250));add('trade','export growth 12m',chg(np.log(xp),250));add('trade','surplus when fear rises',z(tb.rolling(250,min_periods=100).mean()).mul(vz.clip(-1,1),axis=0));add('trade','deficit paid by high rates',z(R3)+z(tb.rolling(250,min_periods=100).mean()))
# 5 neighbours outside the eight
em_=pd.read_csv(D+'/ecb_em.csv').pivot(index='TIME_PERIOD',columns='CURRENCY',values='OBS_VALUE');em_.index=pd.to_datetime(em_.index);E_=(-np.log(em_)).reindex(ix).ffill(limit=5);E_=E_.add(-np.log(1.),axis=0);full=E_.sub((-np.log(pd.read_csv(D+'/ecb_fx.csv').pivot(index='TIME_PERIOD',columns='CURRENCY',values='OBS_VALUE').rename(index=pd.to_datetime).reindex(ix).assign(EUR=1.)[C8])).mean(axis=1),axis=0)
near=dict(AUD=['KRW','CNY','SGD'],NZD=['KRW','CNY','SGD'],JPY=['KRW','CNY'],CAD=['MXN','NOK'],EUR=['PLN','HUF','SEK'],CHF=['SEK','NOK'],GBP=['NOK','SEK','ZAR'])
for k in(5,20,60):
    d_=chg(full,k);q=pd.DataFrame({c:(d_[near[c]].mean(axis=1)-chg(L,k)[c]) if c in near else 0. for c in C8});add('outside neighbours',f'neighbours moved, this one not yet {k}d',z0(q)/V)
    add('outside neighbours',f'emerging currencies lead risk {k}d',v2(ts(d_[['MXN','ZAR','KRW','BRL','PLN'] if 'BRL' in d_ else ['MXN','ZAR','KRW']].mean(axis=1)),risk))
add('outside neighbours','yuan weakens -> AUD NZD weak 60d',v2(ts(chg(full['CNY'],60)),[0,0,0,1,-.5,0,-.5,1]))
# 6 central bank balance sheets
bs=pd.DataFrame({'USD':wk(lg(fr('WALCL'))),'EUR':wk(lg(fr('ECBASSETSW'))),'JPY':mth(lg(fr('JPNASSETS')),20)}).reindex(columns=C8)
for k in(60,250):add('central bank money',f'balance sheet growing fastest falls {k}d',-chg(bs,k).sub(chg(bs,k).mean(axis=1),axis=0).fillna(0))
add('central bank money','Fed growth -> dollar down, risk up',v2(ts(chg(bs.USD,60)),risk-np.array([1]+[0]*7)))
# 7 US data momentum
for n,s,sg_ in(('jobless claims 4w against 26w',wk(lg(fr('ICSA')).rolling(4).mean()-lg(fr('ICSA')).rolling(26).mean()),-1),('continued claims 13w change',wk(lg(fr('CCSA')).diff(13),12),-1),('payrolls 3m against 12m',mth(fr('PAYEMS').pct_change(3)*4-fr('PAYEMS').pct_change(12),10),1),('core prices 3m against 12m',mth(fr('CPILFESL').pct_change(3)*4-fr('CPILFESL').pct_change(12),18),1),('retail sales 6m',mth(lg(fr('RSAFS')).diff(6),20),1),('housing starts 6m',mth(lg(fr('HOUST')).rolling(3).mean().diff(6),22),1),('industry 6m',mth(lg(fr('INDPRO')).diff(6),20),1),('consumer mood 6m',mth(fr('UMCSENT').diff(6),30),1)):
    add('US data',n+' -> dollar',usd(ts(s)*sg_));add('US data for risk',n+' -> risk currencies',v2(ts(s)*sg_,risk))
# 8 fear and credit
q={n:day(fr(s)) for n,s in dict(baa='BAA10Y',gvz='GVZCLS',ovx='OVXCLS',evz='EVZCLS',vxe='VXEEMCLS',tip='DFII10',bei='T10YIE',f5='T5YIFR',epu='USEPUINDXD',gas='DHHNGSP').items()};q['epu']=q['epu'].rolling(20).mean()
for k in(20,60):add('credit and fear',f'credit spread widens {k}d -> havens',v2(ts(chg(q['baa'],k)),-risk));add('credit and fear',f'credit spread high, narrowing {k}d -> risk',v2(ts(q['baa'])*(chg(q['baa'],k)<0),risk));add('real yields',f'US real yield up {k}d -> dollar',usd(ts(chg(q['tip'],k))));add('real yields',f'US breakeven up {k}d -> commodity currencies',v2(ts(chg(q['bei'],k)),risk))
add('credit and fear','currency vol above stock vol -> havens',v2(ts(lg(q['evz'])-lg(vx)),-risk));add('credit and fear','high fear premium earned: VIX over realised',v2(ts(vx-chg(lg(mk.ndx),1).rolling(20).std()*1587),risk));add('credit and fear','US policy uncertainty -> dollar down',usd(-ts(q['epu'])));add('credit and fear','financial conditions tighten 13w -> dollar',usd(ts(wk(fr('NFCI').diff(13)))));add('credit and fear','financial conditions ease 13w -> risk',v2(-ts(wk(fr('NFCI').diff(13))),risk))
# 9 terms of trade basket
C_={n:mth(lg(fr(s)),20) for n,s in dict(iron='PIORECRUSDM',cop='PCOPPUSDM',coal='PCOALAUUSDM',al='PALUMUSDM',wheat='PWHEAMTUSDM',gas='PNGASEUUSDM').items()};C_['oil']=lg(mk.oil);W_=pd.DataFrame({'AUD':dict(iron=.4,coal=.3,cop=.1,al=.05,wheat=.05),'CAD':dict(oil=.6,cop=.1,al=.1,wheat=.1),'NZD':dict(wheat=.3,oil=-.2),'JPY':dict(oil=-.5,coal=-.2,gas=-.1,iron=-.1),'EUR':dict(oil=-.3,gas=-.3),'GBP':dict(oil=-.1,gas=-.2),'CHF':dict(oil=-.1),'USD':dict(oil=.05,wheat=.1)}).T.fillna(0)
for k in(60,120,250):add('terms of trade basket',f'own export prices over import prices {k}d',pd.DataFrame({c:sum(W_.loc[c,g_]*chg(C_[g_],k) for g_ in W_) for c in C8}))
t2=pd.DataFrame({c:sum(W_.loc[c,g_]*chg(C_[g_],250) for g_ in W_) for c in C8});add('terms of trade basket','terms of trade moved, currency not (250d)',z(t2)-z(m(250)))
# 10 long positioning history
NMC={'099741':'EUR','096742':'GBP','097741':'JPY','092741':'CHF','232741':'AUD','090741':'CAD','112741':'NZD','098662':'USD'}
def cot(f):
    w=pd.DataFrame(json.load(open(f'{D}/{f}')));w['d']=pd.to_datetime(w.report_date_as_yyyy_mm_dd);
    for c in w.columns:
        if c not in('report_date_as_yyyy_mm_dd','cftc_contract_market_code','d'):w[c]=pd.to_numeric(w[c],errors='coerce')
    return w
wf,wc,cm=cot('leg_fut.json'),cot('leg_com.json'),cot('leg_cmd.json')
pv=lambda w,e,names=NMC:(lambda t:t.reindex(ix.union(t.index)).ffill(limit=12).reindex(ix))((lambda t:t.set_axis(t.index+pd.Timedelta(days=6)))(w.assign(v=e(w),c=w.cftc_contract_market_code.map(names)).dropna(subset=['c']).pivot_table(index='d',columns='c',values='v')))
fx8=lambda t:t.reindex(columns=C8).assign(USD=0.) if True else t;oi='open_interest_all';sp_=lambda w:(w.noncomm_positions_long_all-w.noncomm_positions_short_all)/w[oi];cs=fx8(pv(wf,sp_));cc=fx8(pv(wf,lambda w:(w.comm_positions_long_all-w.comm_positions_short_all)/w[oi]));sm_=fx8(pv(wf,lambda w:(w.nonrept_positions_long_all-w.nonrept_positions_short_all)/w[oi]))
add('positioning long history','speculators extreme 3y reverts',-pct(cs));add('positioning long history','speculators 13w build-up continues',chg(cs,65));add('positioning long history','small traders are wrong',-pct(sm_));add('positioning long history','hedgers know: follow commercials',pct(cc));add('positioning long history','extreme and unwinding',(-pct(cs)).where(chg(cs,20)*pct(cs)<0,0))
op=fx8(pv(wc,lambda w:w.noncomm_positions_long_all-w.noncomm_positions_short_all)-pv(wf,lambda w:w.noncomm_positions_long_all-w.noncomm_positions_short_all))/fx8(pv(wf,lambda w:w[oi]));add('positioning long history','option positions of speculators: follow',pct(op));add('positioning long history','option positions 4w change',chg(op,20))
con=fx8(pv(wf,lambda w:w.conc_gross_le_4_tdr_long-w.conc_gross_le_4_tdr_short));add('positioning long history','four biggest traders side',con);cnt=fx8(pv(wf,lambda w:(w.traders_noncomm_long_all-w.traders_noncomm_short_all)/(w.traders_noncomm_long_all+w.traders_noncomm_short_all)));add('positioning long history','many small funds against few big ones',cs/ (cs.rolling(750,min_periods=250).std())-cnt/(cnt.rolling(750,min_periods=250).std()));og=fx8(pv(wf,lambda w:np.log(w[oi])));add('positioning long history','trend with growing open interest',m(60)*(chg(og,60)>0));add('positioning long history','trend with shrinking open interest ends',-m(60)*(chg(og,60)<0))
cd_=pv(cm,sp_,{'067651':'oil','088691':'gold','085692':'cop','133741':'x1','1170E1':'vix','020601':'bond30','043602':'t10','13874A':'spx'});
for n,k,vec in(('oil','oil',[0,-.2,0,0,-.5,1,0,0]),('gold','gold',[-1,0,0,.7,.2,0,.4,.2]),('copper','cop',[0,-.1,0,1,-.5,.3,-.3,.5]),('stocks','spx',risk),('10y notes','t10',[-.5,0,0,0,1,0,.5,0])):
    if k in cd_:add('other markets positioning',f'speculators 4w change in {n}',v2(ts(chg(cd_[k],20)),vec));add('other markets positioning',f'speculators extreme in {n} reverts',v2(-ts(cd_[k]),vec))
# 11 shape of returns
sk=r.rolling(120,min_periods=80).skew();add('return shape','crash-prone currency pays',-sk);add('return shape','low volatility currency',-V);add('return shape','volatility calming',-(r.rolling(20).std()/V));mr=chg(lg(mk.ndx),1);bt=r.rolling(250,min_periods=150).cov(mr);dn_=r.where(mr<0).rolling(250,min_periods=80).cov(mr.where(mr<0));add('return shape','bad-times loser pays',z0(dn_));add('return shape','downside worse than upside',z0(dn_-bt));add('return shape','no lottery: biggest day jump reverts',-r.rolling(20).max()/V);add('return shape','near 1-year high',L-L.rolling(250,min_periods=200).max());add('return shape','steady path 120d',chg(L,120)/r.abs().rolling(120).sum())
# 12 calendar and flows
mo_=pd.Series(ix.month,ix);yr_=ix.year;mr_=r.groupby([ix.year,ix.month]).sum();tab=mr_.unstack(1);
sea=pd.DataFrame({c:[tab[c][k_].loc[max(1999,y-12):y-1].mean() if y>2003 else 0. for y,k_ in zip(ix.year,ix.month)] for c in C8},ix);add('calendar','same month in the last 12 years',sea);tm=pd.Series(ix,ix).groupby(me).cumcount();add('calendar','month turn: dollar repatriation at quarter end',usd(((left<4)&mo_.isin([3,6,9,12]))*1.));add('calendar','March yen repatriation, April outflow',v2(mo_.map({3:1.,4:-1.}).fillna(0),[0,0,0,0,1,0,0,0]));add('calendar','January undoes December',(-(L-L.shift(20))/V).mul(((mo_==1)&(tm<12))*1.,axis=0));mt=L.groupby(me).transform('first');add('calendar','last week undoes the month',(-(L-mt)/V).mul((left<5)*1.,axis=0));add('calendar','month start follows last month',m(20).mul((tm<6)*1.,axis=0))
# 13 dollar as its own factor
ar=R3['USD']-R3.drop(columns='USD').mean(axis=1);add('dollar factor','dollar pays more than the rest',usd(ar.clip(-3,3)));add('dollar factor','dollar rate advantage rising 1y',usd(ts(chg(ar,250))));um=L['USD'];add('dollar factor','dollar trend 1y',usd(ts(chg(um,250),1250)));add('dollar factor','dollar far from 5y mean',usd(-ts(um,1250)));add('dollar factor','dollar smile: extreme stock moves lift it',usd(ts(chg(lg(mk.ndx),60).abs())))
# 14 expected policy path
hk=Y2-R3;add('policy path','hikes priced in',z0(hk).fillna(0));add('policy path','more hikes priced 60d',z0(chg(hk,60)).fillna(0));add('policy path','policy rate rose over 1y',z0(chg(R3,250)));add('policy path','hiking currency before carry shows',z0(chg(R3,120)).where(z0(R3)<0,0));add('policy path','steep curve',Y10-R3);add('policy path','curve flattening 120d',-chg(Y10-R3,120));add('policy path','carry per risk, avoiding extremes of value',(z0(R3)/V).where(p250.abs()<p250.abs().rolling(1250,min_periods=500).quantile(.8),0))
# 15 slow price
for k in(120,250):add('slow price',f'trend {k}d without last month',m(k).shift(20));add('slow price',f'last month against {k}d trend',(-m(20)).where(np.sign(m(20))!=np.sign(m(k)),0))
add('slow price','trend in all of 1,3,12 months',(np.sign(m(20))+np.sign(m(60))+np.sign(m(250))).where(lambda x:x.abs()==3,0));add('slow price','2-year reversal',-m(500))
if __name__=='__main__':
    import sys;from multiprocessing import Pool
    names=list(VW)
    def one(a):
        k,sh_=a;s=VW[names[k]].replace([np.inf,-np.inf],nan)
        if sh_:s=pd.DataFrame(np.roll(s.to_numpy(),sh_,0),ix,C8)
        s=z0(s.fillna(0));w=book(s,10);p,g=pnl(w);return p,g
    sh_=[0]+[int(x) for x in sys.argv[1:]]
    with Pool(4) as pl:out=pl.map(one,[(k,h) for h in sh_ for k in range(len(names))],chunksize=8)
    K=len(names)
    for t,h in enumerate(sh_):X=pd.concat([o[0] for o in out[t*K:(t+1)*K]],axis=1);X.columns=pd.MultiIndex.from_tuples(names);X.to_pickle(f'/tmp/claude-0/s/676557179081/scratchpad/slow_{h}.pkl')
    X=pd.concat([o[0] for o in out[:K]],axis=1);X.columns=names;Gm=pd.concat([o[1] for o in out[:K]],axis=1);rows=[[a,n]+[round(sh(X[a,n][s:e]),2) for s,e in P]+[round(sh(X[a,n]['2002':]),2),round(sh(Gm.iloc[:,i]['2002':]),2)] for i,(a,n) in enumerate(names)]
    T=pd.DataFrame(rows,columns='frame view 99-12 13-23 24-25 26 net02-26 gross'.split());pd.set_option('display.width',220);print(K,'views',T.frame.nunique(),'frames, no data:',[n for (a,n) in names if X[a,n].abs().sum()==0]);print(T.sort_values('net02-26',ascending=False).to_string(index=False))

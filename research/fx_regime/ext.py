"""External data, no login, read by Python. `fetch` downloads, `load` returns daily frames in currency columns, every value usable only from the day it is really known.
Publication lags: market yields 2 business days, positioning 6 calendar days after the Tuesday, monthly OECD rates 45 days after month end. Nothing after 2026-09-30 is loaded."""
import io,os,sys,json,zipfile,subprocess,numpy as np,pandas as pd
D=os.environ.get('EXT','/tmp/claude-0/s/676557179081/scratchpad/ext');END='2026-09-30';C8=['USD','EUR','GBP','AUD','JPY','CAD','CHF','NZD']
FR=['DGS2','DGS10','DGS3MO','VIXCLS','NASDAQCOM','NIKKEI225','DCOILBRENTEU','ECBDFR','IUDSOIA','BAMLH0A0HYM2','DFF']
FM=['IR3TIB01GBM156N','IR3TIB01NZM156N','IRLTLT01GBM156N','IRLTLT01NZM156N','IR3TIB01CHM156N','IRLTLT01CHM156N','IR3TIB01JPM156N','IR3TIB01CAM156N','IR3TIB01AUM156N','IR3TIB01EZM156N','IRSTCI01JPM156N','IRSTCI01CHM156N','PCOPPUSDM','PIORECRUSDM']
def get(url,f):
    r=subprocess.run(['curl','-sS','-g','-A','Mozilla/5.0 python-client','-m','60','-o',f'{D}/{f}','-w','%{http_code}',url],capture_output=True,text=True);return r.stdout
CT="cftc_contract_market_code%20in('099741','096742','097741','092741','232741','090741','112741')"
OFF={'ecb_fx.csv':'https://data-api.ecb.europa.eu/service/data/EXR/D.USD+GBP+JPY+CHF+AUD+CAD+NZD.EUR.SP00.A?format=csvdata&detail=dataonly&startPeriod=1999-01-04','ecb_y2.csv':'https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y+SR_10Y?format=csvdata&detail=dataonly',
'jgb_all_en.csv':'https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv','boc.csv':'https://www.bankofcanada.ca/valet/observations/group/bond_yields_benchmark/csv?start_date=2001-01-01','rba_f1.csv':'https://www.rba.gov.au/statistics/tables/csv/f1-data.csv','rba_f2.csv':'https://www.rba.gov.au/statistics/tables/csv/f2-data.csv',
'snb.csv':'https://data.snb.ch/api/cube/rendoblid/data/csv/en','cot.json':"https://publicreporting.cftc.gov/resource/gpe5-46if.json?$limit=50000&$where="+CT+"%20and%20futonly_or_combined='FutOnly'"}
def fetch():
    os.makedirs(D,exist_ok=True)
    for f,u in OFF.items():print(f,get(u,f),end=' | ')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as e:
        for s,c in zip(FR+FM,e.map(lambda s:get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=1990-01-01&coed={END}',f'F_{s}.csv'),FR+FM)):print(s,c,end=' | ')
def fr(s):
    x=pd.read_csv(f'{D}/F_{s}.csv',na_values='.');x.columns=['d','v'];x.d=pd.to_datetime(x.d);return x.set_index('d').v.astype(float).dropna()
def load():
    fx=pd.read_csv(D+'/ecb_fx.csv').pivot(index='TIME_PERIOD',columns='CURRENCY',values='OBS_VALUE');fx.index=pd.to_datetime(fx.index);fx=fx[:END];fx['EUR']=1.;L=-np.log(fx[C8]).ffill();L=L.sub(L.mean(axis=1),axis=0)      # log value of each currency
    ix=L.index
    def day(s,lag=2):s=s[~s.index.duplicated()].sort_index();return s.reindex(ix.union(s.index)).ffill().reindex(ix).shift(lag)
    def fresh(f):return f.where(f.apply(lambda c:c.ne(c.shift()).cumsum().pipe(lambda g:g.groupby(g).cumcount()))<25)     # a series that stopped is unknown, not constant
    def month(s):s=s.copy();s.index=s.index+pd.offsets.MonthEnd(1)+pd.Timedelta(days=45);return s.reindex(ix.union(s.index)).ffill().reindex(ix)
    j=pd.read_csv(D+'/jgb_all_en.csv',skiprows=1,na_values='-');j.index=pd.to_datetime(j.Date);y=pd.read_csv(D+'/ecb_y2.csv').pivot(index='TIME_PERIOD',columns='DATA_TYPE_FM',values='OBS_VALUE');y.index=pd.to_datetime(y.index)
    t=open(D+'/boc.csv',encoding='utf-8-sig').read();b=pd.read_csv(io.StringIO(t[t.index('"date"'):]));b.index=pd.to_datetime(b.date);b=b.apply(pd.to_numeric,errors='coerce')
    def rba(f):
        x=pd.read_csv(f'{D}/{f}.csv',encoding='utf-8-sig',skiprows=1,header=None,low_memory=False);h=x.index[x[0]=='Series ID'][0];q=x.iloc[h+1:].copy();q.columns=x.iloc[h];q.index=pd.to_datetime(q.pop('Series ID'),format='mixed',dayfirst=True);return q.apply(pd.to_numeric,errors='coerce')
    r2,r1=rba('rba_f2'),rba('rba_f1');s=pd.read_csv(D+'/snb.csv',sep=';',skiprows=3,names=['d','k','v'],header=0);s.d=pd.to_datetime(s.d);s=s.pivot(index='d',columns='k',values='v').apply(pd.to_numeric,errors='coerce')
    c2=[c for c in r2 if str(c).endswith('2D')][0];c10=[c for c in r2 if str(c).endswith('10D')][0];o={}
    o['y2']=pd.DataFrame({'USD':day(fr('DGS2')),'EUR':day(y.SR_2Y.dropna()),'JPY':day(j['2Y'].dropna()),'CAD':day(b['BD.CDN.2YR.DQ.YLD'].dropna()),'AUD':day(r2[c2].dropna()),'CHF':day(s['2J'].dropna())})
    o['y2']=fresh(o['y2'])
    o['y10']=pd.DataFrame({'USD':day(fr('DGS10')),'EUR':day(y.SR_10Y.dropna()),'JPY':day(j['10Y'].dropna()),'CAD':day(b['BD.CDN.10YR.DQ.YLD'].dropna()),'AUD':day(r2[c10].dropna()),'CHF':month(fr('IRLTLT01CHM156N')),'GBP':month(fr('IRLTLT01GBM156N')),'NZD':month(fr('IRLTLT01NZM156N'))})
    o['r3']=pd.DataFrame({'USD':day(fr('DGS3MO')),**{k:month(fr(f'IR3TIB01{v}M156N')) for k,v in dict(EUR='EZ',GBP='GB',JPY='JP',CAD='CA',AUD='AU',CHF='CH',NZD='NZ').items()}})[C8]
    o['mk']=pd.DataFrame({k:day(fr(v)) for k,v in dict(vix='VIXCLS',ndx='NASDAQCOM',nik='NIKKEI225',oil='DCOILBRENTEU',hy='BAMLH0A0HYM2').items()});o['mk']['cop']=month(fr('PCOPPUSDM'));o['mk']['iron']=month(fr('PIORECRUSDM'))
    w=pd.DataFrame(json.load(open(D+'/cot.json')));N={'099741':'EUR','096742':'GBP','097741':'JPY','092741':'CHF','232741':'AUD','090741':'CAD','112741':'NZD'};w['c']=w.cftc_contract_market_code.map(N);w['d']=pd.to_datetime(w.report_date_as_yyyy_mm_dd)+pd.Timedelta(days=6)
    for nm in('lev_money','asset_mgr'):
        a=[c for c in w if c.startswith(nm+'_positions_long')][0];z=[c for c in w if c.startswith(nm+'_positions_short')][0];w['n']=(w[a].astype(float)-w[z].astype(float))/w.open_interest_all.astype(float);q=w.pivot_table(index='d',columns='c',values='n');o['cot_'+nm]=q.reindex(ix.union(q.index)).ffill().reindex(ix)
    return L,o
if __name__=='__main__':
    if 'fetch' in sys.argv:fetch();print()
    L,o=load();print(L.shape,L.index[0],L.index[-1])
    for k,v in o.items():print(k,{c:f'{v[c].first_valid_index():%Y-%m}..{(v[c].diff()!=0)[::-1].idxmax():%Y-%m} {v[c].iloc[-1]:.2f}' for c in v})

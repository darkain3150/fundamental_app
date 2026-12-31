"""T002 の外部データ取得。すべてAPIキー不要。保存先は $XAU_WORK/ext2 と $XAU_WORK/probe。GDELTは --gdelt の時だけ(約5,800件)。"""
import csv,datetime as dt,html,io,os,re,subprocess,sys,urllib.request,zipfile
from concurrent.futures import ThreadPoolExecutor
W=os.environ['XAU_WORK'].rstrip('/')+'/'
FRED='DFII10 DGS10 DGS2 T10YIE DCOILWTICO'.split()
COT=("https://publicreporting.cftc.gov/resource/72hh-3qpy.json?$select=report_date_as_yyyy_mm_dd,open_interest_all,m_money_positions_long_all,m_money_positions_short_all"
     "&$where=cftc_contract_market_code='088691'%20and%20report_date_as_yyyy_mm_dd%3E='2015-01-01'&$order=report_date_as_yyyy_mm_dd&$limit=5000")
def curl(u,p):
    r=subprocess.run(['curl','-fsSL','-g','--http1.1','-m','40','-o',W+p,u]);print('OK ' if r.returncode==0 else '失敗',p);return r.returncode
def calendar(rid,n,y):
    p=subprocess.run(['curl','-fsSL','--http1.1','-m','20',f'https://fred.stlouisfed.org/releases/calendar?rid={rid}&y={y}'],capture_output=True,text=True,check=True).stdout
    t=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',p)))
    return [(n,a,c) for a,c in re.findall(r'(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day (\w+ \d+, \d{4}) .{0,40}?(\d+:\d+ [ap]m|N/A)',t)]
def gd(t):
    k=t.strftime('%Y%m%d%H%M%S')
    try: b=urllib.request.urlopen(f'https://storage.googleapis.com/data.gdeltproject.org/gdeltv2/{k}.export.CSV.zip',timeout=20).read()
    except Exception as e: return k,'','','',str(e)[:40]
    z=zipfile.ZipFile(io.BytesIO(b));f=[l.split('\t') for l in z.read(z.namelist()[0]).decode('utf8','replace').splitlines()]
    m=sum(int(x[31]) for x in f);return k,len(f),sum(x[29]=='4' for x in f)/len(f),sum(int(x[31]) for x in f if x[29]=='4')/m,''
if __name__=='__main__':
    os.makedirs(W+'ext2',exist_ok=True);os.makedirs(W+'probe',exist_ok=True)
    J=[(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}',f'ext2/{s}.csv') for s in FRED]
    J+=[(f'https://alfred.stlouisfed.org/series/downloaddata?seid={s}',f'probe/alf_{s}.html') for s in('CPIAUCSL','PAYEMS','PCEPILFE')]
    J+=[('https://data-api.ecb.europa.eu/service/data/EXR/D.USD+JPY+GBP+SEK+CHF+CAD.EUR.SP00.A?startPeriod=2022-01-01&format=csvdata','ext2/ecb.csv'),(COT,'ext2/cot.json'),
        ('https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm','probe/fomc.html'),('https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls','ext2/gpr.xls')]
    with ThreadPoolExecutor(3) as ex: bad=sum(map(bool,ex.map(lambda j:curl(*j),J)))
    ev=[r for i,n in((10,'CPI'),(50,'NFP'),(54,'PCE')) for y in(2025,2026) for r in calendar(i,n,y)];csv.writer(open(W+'ext2/events.csv','w')).writerows(ev);print('指標日',len(ev))
    if '--gdelt' in sys.argv:
        a=dt.datetime(2022,11,1);T=[a+dt.timedelta(hours=6*i) for i in range(5844)]
        with ThreadPoolExecutor(8) as ex: csv.writer(open(W+'ext2/gdelt.csv','w')).writerows([('t','n','share','mshare','err')]+list(ex.map(gd,T)))
    sys.exit(bool(bad))

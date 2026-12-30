"""2026-01-02..2026-09-30 only, all 28 pairs REAL. Currency values from all 28 pairs; daily index known from server 02:00 next day."""
import sys,os,numpy as np,pandas as pd
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','fx_strength'))
from panel import PAIRS,CC
import data,costs as C
S=os.environ.get('FXS','/tmp/claude-0/s/676557179081/scratchpad')
YEAR=int(os.environ.get('FXY','2026'));NMO=9 if YEAR==2026 else 12   # 2025 = choosing year (10 real pairs, 18 rebuilt from their legs minute by minute); 2026 = confirming year
if YEAR!=2026:S+=f'/y{YEAR%100}'
CLEAN=os.environ.get('RAW')!='1'     # default: server 23:45-01:05 removed (bid collapses when spreads widen at rollover)
def mkt(**k):
    z=np.load(S+('/fx/panel_c.npz' if CLEAN else '/fx/panel.npz'));t=pd.DatetimeIndex(z['t']);a=np.asarray(t>=f'{YEAR}-01-01');p={x:z[x][a] for x in ('t','o','h','l','c','real')};assert (YEAR!=2026 or p['real'].all()) and str(t[a][0])[:4]==str(YEAR)
    return data.Mkt(None,panel=p,**k)
B1=np.array([CC.index(p[:3]) for p in PAIRS]);B2=np.array([CC.index(p[3:]) for p in PAIRS])
def cur(lc):
    "least-squares log value of each currency (sum zero) from 28 pairs"
    v=np.zeros((len(lc),8))
    for p in range(28):v[:,B1[p]]+=lc[:,p]/8;v[:,B2[p]]-=lc[:,p]/8
    return v
def index(HT):
    "log index close/ohlc aligned to H1 bars: value of day d usable once an H1 bar closing at or after d+1 02:00 is complete"
    D={c:pd.read_csv(f'{S}/idx/{c.lower()}.csv',parse_dates=['Date']).set_index('Date') for c in CC};X=pd.DataFrame({c:np.log(d.Close) for c,d in D.items()}).loc['2024-01-03':'2026-09-29']
    k=np.searchsorted(X.index+pd.Timedelta(days=1,hours=1),HT,side='right')-1
    return X,k

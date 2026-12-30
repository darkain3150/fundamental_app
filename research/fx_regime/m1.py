"""M1 panel 2026-01..2026-09 only (October rows in the source files are never loaded into results), rollover 23:45-01:05 removed, aligned to common minutes."""
from base import *
def build():
    t=pd.DatetimeIndex(np.load(S+'/fx/panel_c.npz')['t']);g=pd.DatetimeIndex((np.asarray(t)[:,None]+np.arange(5)*np.timedelta64(1,'m')).ravel());o={k:np.zeros((len(g),28),np.float32 if k=='v' else np.float64) for k in 'ohlcv'}
    for p,n in enumerate(PAIRS):
        x=pd.read_pickle(f'{S}/fx/pkl/{n}.pkl').set_index('ts');x=x[(x.index>='2026-01-01')&(x.index<'2026-10-01')];x=x[~x.index.duplicated()].reindex(g);c=x.c.ffill().bfill()
        for k in 'ohl':o[k][:,p]=x[k].fillna(c)
        o['c'][:,p]=c;o['v'][:,p]=x.v.fillna(0)
    np.savez(S+'/fx/m1_c.npz',t=np.asarray(g),**o);print(g[0],g[-1],len(g))
if __name__=='__main__':build()

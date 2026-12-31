"""R14 の指標日時(サーバー時間)。fetch_regime.py の出力を読む。件数が欠ければ止める。"""
import re,html
import numpy as np,pandas as pd
S=__import__('os').environ['XAU_WORK'].rstrip('/')+'/'
def events():
    R=[]
    for n,s in(('CPI','CPIAUCSL'),('NFP','PAYEMS'),('PCE','PCEPILFE')):
        ds=set(re.findall(r'20(?:23|24)-\d\d-\d\d',open(S+f'probe/alf_{s}.html').read()))-({'2023-02-10','2024-02-09'} if n=='CPI' else set())
        R+=[(n,pd.Timestamp(d)+pd.Timedelta('15h30min')) for d in ds]
    ev=pd.read_csv(S+'ext2/events.csv',header=None,names=['n','d','c']);ev=ev[ev.c!='N/A'];R+=list(zip(ev.n,pd.to_datetime(ev.d+' '+ev.c)+pd.Timedelta(hours=8)))
    x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(S+'probe/fomc.html').read())));mon={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
    for y in range(2023,2027):
        b=x[x.index(f'{y} FOMC Meetings'):];k=re.search(r'20\d\d FOMC Meetings',b[10:]);b=b[:k.start()+10] if k else b
        for m,a,c in re.findall(r'\b((?:[A-Z][a-z]+/)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*) (\d+)-(\d+)\*? Statement',b): R.append(('FOMC',pd.Timestamp(y,mon[m.split('/')[-1][:3]],int(c))+pd.Timedelta('21h')))
    E=pd.DataFrame(R,columns=['n','t']).drop_duplicates().sort_values('t').reset_index(drop=True);q=pd.crosstab(E.n,E.t.dt.year)
    assert (q.loc['FOMC']==8).all() and (q.drop('FOMC')>=11).all().all(),q
    return E
def blocked(t,E=None):
    """新規を止める時刻なら True(発表の60分前以上、30分後以下)。"""
    T=(events() if E is None else E).t.values.astype('datetime64[ns]');t=np.asarray(t).astype('datetime64[ns]');o=np.zeros(len(t),bool)
    for x in T: o|=(t>=x-np.timedelta64(60,'m'))&(t<=x+np.timedelta64(30,'m'))
    return o
if __name__=='__main__': e=events();print(pd.crosstab(e.n,e.t.dt.year));print(e.groupby('n').t.apply(lambda s:s.dt.strftime('%H:%M').value_counts().to_dict()))

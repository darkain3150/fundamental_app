"""10巡目: 値段以外の情報で時期を分ける。決めごとは TICK_RESULTS.md。使い方: r10.py"""
import os,json,numpy as np,pandas as pd,r7,r9
from concurrent.futures import ProcessPoolExecutor
S_=os.environ['XAU_WORK'].rstrip('/')+'/';M,d,BD=r9.M,r9.d,pd.offsets.BDay;DAYS=d.index;op=r9.at(1830)
def fred(n): x=pd.read_csv(S_+f'ext/{n}.csv',index_col=0,parse_dates=True).iloc[:,0];return pd.to_numeric(x,errors='coerce').dropna()
def asof(s,lag,extra=0,cal=False,old=10):
    """観測日の値を、使えるセッションの日へ。old日より古い値は使わない(補わない)。"""
    s=s.dropna();i=(s.index+pd.Timedelta(days=lag) if cal else s.index+BD(lag))+BD(extra) if extra else (s.index+pd.Timedelta(days=lag) if cal else s.index+BD(lag))
    x=pd.DataFrame({'t':i,'v':s.values}).drop_duplicates('t',keep='last').sort_values('t');return pd.merge_asof(pd.DataFrame({'t':DAYS}),x,on='t',tolerance=pd.Timedelta(days=old)).set_index('t').v
def dxy():
    e=pd.read_csv(S_+'ext2/ecb.csv',usecols=['CURRENCY','TIME_PERIOD','OBS_VALUE']).pivot(index='TIME_PERIOD',columns='CURRENCY',values='OBS_VALUE');e.index=pd.to_datetime(e.index);e=e.dropna();u=e.USD
    return u**-.576*(e.JPY/u)**.136*(e.GBP/u)**.119*(e.CAD/u)**.091*(e.SEK/u)**.042*(e.CHF/u)**.036
def gld():
    g=pd.read_excel(S_+'ext/gldh.bin',sheet_name='US GLD Historical Archive');g.index=pd.to_datetime(g['Date'],format='%d-%b-%Y');return pd.to_numeric(g['Tonnes of Gold'],errors='coerce').dropna()['2022-06-01':]
def cot():
    c=pd.DataFrame(json.load(open(S_+'ext2/cot.json')));c.index=pd.to_datetime(c.report_date_as_yyyy_mm_dd);c=c.drop(columns='report_date_as_yyyy_mm_dd').astype(float);n=(c.m_money_positions_long_all-c.m_money_positions_short_all)/c.open_interest_all;r=n.rolling(156).rank(pct=True);r=r[(r.index<'2025-10-01')|(r.index>='2026-01-01')];return r
def silver():
    s=pd.read_parquet(S_+'XAGUSD_u.pq',columns=['utc','c']);n=s.utc.dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None);return s.c.groupby((n+pd.Timedelta('7h')).dt.normalize()).last()
def states(x=0):
    """セッションの日ごとの (買いの時期, 売りの時期)。x=公表の遅れを延ばす営業日。値が欠ければどちらでもない。"""
    c=d.c.shift();m20=d.c.rolling(20).mean().shift();up,dn=c>m20,c<m20;ch=lambda s,n:s-s.shift(n)
    ri=asof(ch(fred('DFII10'),20),3,x);dx=asof(ch(dxy(),20),2,x);gl=asof(ch(gld(),10),3,x);ct=asof(cot(),7,x,True)
    def vol(n): v=fred(n);md=v.rolling(60).median();pk=v.rolling(20).max();return asof(((pk>=1.3*md)&(v<=.85*pk)).astype(float),3,x)==1,v,md
    gv,g,gm=vol('GVZCLS');vx,v,_=vol('VIXCLS');gs=asof(((g>=1.1*gm)&(g>g.shift(5))).astype(float),3,x)==1;vs=asof((v/v.shift(5)>=1.3).astype(float),3,x)==1
    s=silver();s=s.reindex(DAYS);hi=lambda y:((y>=y.rolling(20,min_periods=18).max())&y.notna()).astype(int).rolling(3).max().shift()==1;hs,hg=hi(s),hi(d.c);ok=s.shift().notna()
    vt=lambda z:sum(z(k).astype(int) for k in(-ri,-dx,gl,c-m20));b,q=vt(lambda k:k>0)>=3,vt(lambda k:k<0)>=3
    return {'金利':(ri<0,(ri>0)&dn),'ドル':(dx<0,(dx>0)&dn),'GLD':((gl>0)&(c>d.c.shift(11)),(gl<0)&(c<d.c.shift(11))),'建玉':((ct<=1/3)&up,(ct>=2/3)&dn),'GVZ':(gv,gs&(c<d.c.shift(6))),'VIX':(vx,vs&(c<d.c.shift(6))),'銀':(hs&~hg&ok,hg&~hs&ok),'多数決':(b,q),'多数決の時刻':(b,q)}
def trades(nm,dr,st):
    x=st.reindex(M.day).fillna(False).astype(bool).values;tm=nm=='多数決の時刻'
    if tm: c=r9.at(1830 if dr>0 else 300)&x;E=r9.at(300 if dr>0 else 1630)|r9.last;S=r9.RG;k=100
    else: c=op&x;E=op&~x;S=r9.N2;k=1
    S=np.nan_to_num(S);I=np.where(c&~M.stop.values&(S>0))[0];z=r7.sim(M,dr,I,S[I]*k,E)
    if len(z): z['S']=z.S/k
    # 別の書き方で数え直し、入った数と記録した数を照合する(F018)
    n=0;free=-1;to=np.searchsorted(M.ts.values,z.to.values) if len(z) else []
    for i in I:
        if i>=free and i<len(M)-2: free=to[n];n+=1
    assert n==len(z),(nm,dr,n,len(z));return z,len(I)
def one(a):
    nm,j=a;dr=(1,-1)[j];st=states()[nm][j].astype(bool);seg=lambda z,R:[z[(z.ti>=pd.Timestamp(p).value//10**6)&(z.ti<pd.Timestamp(q).value//10**6)] for p,q in R]
    z,n=trades(nm,dr,st);late,_=trades(nm,dr,states(1)[nm][j].astype(bool));F=lambda R:' '.join(f'{g.q.mean()/100:+.0f}/{g.q1.mean()/100:+.0f}({len(g)})' for g in seg(z,R))
    R=lambda z:pd.concat(seg(z,r7.SEL)) if len(z) else z
    per=lambda z:(lambda g:(g.q/g.S).sum() if len(g) else 0.)(R(z));A=per(z);B=np.array([per(trades(nm,dr,st.shift(5*k,fill_value=False))[0]) for k in range(1,41)]);pc=(B<A).mean()
    good=lambda z,RR:all(len(g) and g.q.mean()>0 and g.q1.mean()>0 for g in seg(z,RR));s=good(z,r7.SEL) and good(late,r7.SEL) and pc>=.95;h=(z.to-z.ti)/3.6e6
    z['rep']=-1;z['k']='外・'+nm;z['u']='買' if dr>0 else '売'
    return z,f"{nm}{z.u.iloc[0]} 時期の日{int(st['2023':].sum())} 合図{n} 選ぶ {F(r7.SEL)} 順位{pc*100:.0f}% 1日延ばす {[round(g.q.mean()/100) if len(g) else None for g in seg(late,r7.SEL)]} | 確かめる {F(r7.CON)} | 最後 {F(r7.FIN)} | 勝率{(z.q>0).mean()*100:.0f} 保有h {h.median():.0f}/{h.max():.0f} {'★選' if s else ''}{'★確' if s and good(z,r7.CON) else ''}"
if __name__=='__main__':
    assert d.index.is_monotonic_increasing
    with ProcessPoolExecutor(4) as P:
        O=[]
        for z,s in P.map(one,[(n,j) for n in states() for j in(0,1)]): print(s,flush=True);O.append(z)
    pd.concat(O).to_parquet(r7.D+'r10.pq');print('終了')

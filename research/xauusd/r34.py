"""34巡目: 32巡目の③を、ティックから別のコードで組み直す。r26 の sim も足も使わない。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,tk
from concurrent.futures import ProcessPoolExecutor
def edges():
    o=[]
    for d in pd.date_range('2023-01-01','2026-12-01'):
        for hm,k in(('08:20','昼'),('13:30','夜')): o.append((pd.Timestamp(f'{d.date()} {hm}',tz='America/New_York').tz_convert('UTC').value//10**6,k,d))
    return o
E_=edges();T_=np.array([e[0] for e in E_])
def one(fn):
    """境目ごと: 直前の最後の気配(bid)、直後の最初の気配(時刻・bid)、判断から0.3秒後の気配(ask,bid)"""
    t,a,b,_,_=tk.load(fn);R=[]
    for n in np.where((T_>=t[0]-7*86400000)&(T_<=t[-1]))[0]:
        i=np.searchsorted(t,T_[n]);i=min(i,len(t));lim=T_[n+1] if n+1<len(T_) else T_[n]+86400000
        pre=(t[i-1],b[i-1]) if i>0 else (0,0)
        if i<len(t) and t[i]<lim: j=min(np.searchsorted(t,t[i]+300 if t[i]-T_[n]>5000 else T_[n]+300),len(t)-1);R.append((n,*pre,t[i],b[i],t[j],a[j],b[j]))
        elif i>0: R.append((n,*pre,0,0,0,0,0))
    return R
def main(delay=0):
    with ProcessPoolExecutor(4) as P: X=sum(P.map(one,tk.weeks('2022-01-01')),[])
    G={}   # 境目 n → 直前(一番遅いもの)と直後(一番早いもの)。週のファイルをまたぐ
    for n,tp,bp,t0,b0,t1,a1,b1 in X:
        g=G.setdefault(n,dict(tp=0,bp=0,t0=0));
        if tp>g['tp']: g['tp'],g['bp']=tp,bp
        if t0 and (not g['t0'] or t0<g['t0']): g.update(t0=t0,b0=b0,t1=t1,a1=a1,b1=b1)
    return [(n,G[n]) for n in sorted(G) if G[n]['t0']]   # 気配が一つもない区間(週末)は、前の区間に含まれる
if __name__=='__main__':
    import r15,r25,r32
    from r26 import *
    L=main();sd=lambda t:(pd.to_datetime(t,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('6h')).normalize();NS=r9.N.shift().dropna()
    rows=[];pos=None;lb=None   # lb: いまの区間(同じ種類が続く間は1つ)の最初の気配
    for q,(n,g) in enumerate(L):
        kind=E_[n][1];prev=L[q-1] if q else None
        # 直前の区間の動き: 直前の区間の最初の気配から、この境目の直前の気配まで
        same=bool(prev) and E_[prev[0]][1]==kind;mv=np.sign(g['bp']-lb) if prev and not same else 0;lb=lb if same else g['b0']
        w=1 if kind=='夜' else (-1 if mv<0 else 0);D=sd(g['t0']);u=NS.reindex([D],method='ffill').iloc[0] if D>=NS.index[0] else np.nan
        if same: continue   # 同じ種類が続く時(週末・祝日)は、持ち高をそのままにする
        if pos is not None: rows.append((*pos,g['t1'],(g['a1']+g['b1'])/2,g['a1']-g['b1']));pos=None
        if w and u>0 and not tk.stops(np.array([g['t0']]))[0]: pos=(w,u,g['t1'],(g['a1']+g['b1'])/2,g['a1']-g['b1'])
    Z=pd.DataFrame(rows,columns=['d','u','ti','pi','si','to','po','so']);Z['g']=Z.d*(Z.po-Z.pi)
    for nm,c in(('指定の費用',400.),('実際のスプレッド+滑り片道0.5pips',(Z.si+Z.so)/2+100)):
        Z['q']=(Z.g-c)/Z.u;Z['pips']=(Z.g-c)/100;print(nm,'取引',len(Z),'買い',(Z.d>0).sum(),'平均pips 買い・売り',Z[Z.d>0].pips.mean().round(2),Z[Z.d<0].pips.mean().round(2))
        dd_=pd.to_datetime(Z.to,unit='ms').dt.normalize();y=Z.groupby(dd_).q.sum();ix_=pd.bdate_range('2023-01-02','2026-11-30');y=y.reindex(ix_).fillna(0);print('  決済日で数えたシャープ',f(y),'年ごとの平均pips',Z.groupby(pd.to_datetime(Z.to,unit='ms').dt.year).pips.mean().round(1).to_dict())
    r,b,o,c=r32.go(3);y0=r25.day(r);print('5分足の計算 建てた',c,f(y0),'\n月ごとの損益の相関(指定の費用)',round(((Z.g-400)/Z.u).groupby(pd.to_datetime(Z.to,unit='ms').dt.to_period('M')).sum().corr(y0.groupby(y0.index.to_period('M')).sum()),4),'合計',round(((Z.g-400)/Z.u).sum(),3),round(y0.sum(),3))

"""S: 既存ロジックの統計の点検(市場連動の除去、試行回数、時期ずらし、ブロック抽出、執行遅れ、変動予測でのロット調整)。"""
from base3 import *
import statsmodels.api as sm
from scipy.stats import norm,skew,kurtosis
A,e=load();mix={'A':(1,1,1,0,0),'E5':(0,0,0,0,2),'A+E5':(1,1,1,0,2)};K=dict(dlim=.03,tlim=.065);sr=lambda x:x.mean()/x.std()*252**.5
last=np.flatnonzero(np.r_[A.day[1:]!=A.day[:-1],True]);g=pd.Series(A.c[last]).pct_change().values[1:];yr=pd.DatetimeIndex(A.day[last]).year[1:];P={}
bh=lambda T:3
print('■金の値動きを除いた残り(サーバー日の終値)。上昇だけの効果を除くと残るか');print(f'  金の買い持ち シャープ {sr(g):.2f}')
for n,m in mix.items():
    r=go(A,e,[.005*v for v in m],**K);q=r['q'].copy();q[0]=1e7;x=np.diff(q[last])/1e7;P[n]=x
    f=sm.OLS(x,sm.add_constant(g)).fit(cov_type='HAC',cov_kwds={'maxlags':5});up=sm.OLS(x,np.c_[np.ones(len(g)),np.maximum(g,0),np.minimum(g,0)]).fit(cov_type='HAC',cov_kwds={'maxlags':5})
    dn=g<0;ys=' '.join(f"{y}:{sr((x-f.params[1]*g)[yr==y]):.2f}" for y in(2023,2024,2025));print(f"  {n:5s} シャープ{sr(x):.2f} 連動係数{f.params[1]:+.3f}(t{f.tvalues[1]:.1f}) 残り年率{f.params[0]*25200:+.1f}%(t{f.tvalues[0]:.2f}) 残りのシャープ 年別 {ys} | 金が下げた日の平均{x[dn].mean()*1e4:+.1f}bp 上げた日{x[~dn].mean()*1e4:+.1f}bp")
print('■試行回数を入れた基準(実力ゼロでも出る最良のシャープ)と、それを上回る確率')
Y=len(g)/252;s0=1/Y**.5;ga=.5772156649;emax=lambda N:s0*((1-ga)*norm.ppf(1-1/N)+ga*norm.ppf(1-1/(N*np.e)))
for n,x in P.items():
    d=x.mean()/x.std();se=((1-skew(x)*d+(kurtosis(x,fisher=False)-1)/4*d*d)/(len(x)-1))**.5
    print(f'  {n:5s} '+' '.join(f'N={N}: 基準{emax(N):.2f} 確率{norm.cdf((d-emax(N)/252**.5)/se)*100:.0f}%' for N in(23,100,300,1000)))
rng=np.random.default_rng(0);nd=len(g);B=2000;sw=rng.random((B,nd))<.05;st=rng.integers(0,nd,(B,nd));ix=np.zeros((B,nd),int);ix[:,0]=st[:,0]
for i in range(1,nd): ix[:,i]=np.where(sw[:,i],st[:,i],(ix[:,i-1]+1)%nd)
print('■ブロック抽出(平均20日)のシャープ95%幅');
for n,x in P.items(): v=x[ix];v=v.mean(1)/v.std(1)*252**.5;print(f'  {n:5s} {np.percentile(v,2.5):.2f}〜{np.percentile(v,97.5):.2f}')
v=lambda x:(x[ix].mean(1)/x[ix].std(1)*252**.5);d=v(P['A+E5'])-v(P['A']);print(f'  A+E5 と A の差 {np.median(d):+.2f}({np.percentile(d,2.5):+.2f}〜{np.percentile(d,97.5):+.2f})')
print('■ブロック抽出した12か月で、資金が一度でも-6.5%(内部上限)・-10%(失格)を割る確率(終値のみ、停止なし)')
for n,x in P.items():
    for k in(1,2,3): c=np.cumsum(x[ix[:,:252]]*k,1).min(1);print(f'  {n:5s} リスク{.5*k:.1f}% -6.5%:{(c<-.065).mean()*100:.1f}% -10%:{(c<-.10).mean()*100:.1f}%')
print('■時期ずらし(A。時刻・向き・保有時間・損切りのATR比は同じ、日だけずらす)');z=e[e.s.isin(['C1','C2L','C3','C4'])];D=A.D;days=D.index[D.atr.notna()];pos={x:i for i,x in enumerate(days)}
for s in('C1','C2L','C3','C4'):
    w=z[z.s==s];w=w[pd.DatetimeIndex(A.day[w.ei]).isin(days)];q=A.bt(w.ei,w.d,w.sl,tr=w.tr,xi=w.xi);dy=pd.DatetimeIndex(A.day[w.ei]);at=D.atr.reindex(dy).values;ba=np.array([pos[x] for x in dy]);mm=A.m[w.ei];hold=np.where(w.xi>=10**9,10**9,w.xi-w.ei);O=[]
    for k in rng.choice(np.arange(5,len(days)-5),300,replace=False):
        nb=(ba+k)%len(days);t=days.values[nb]+mm.astype('timedelta64[m]');ei=np.searchsorted(A.t,t.astype(A.t.dtype));a2=D.atr.reindex(days[nb]).values;good=(ei<len(A.t)-2);o=np.argsort(ei[good]);f=(a2/at)[good][o];G=lambda x:np.asarray(x)[good][o];ei=ei[good][o]
        O.append(A.bt(ei,G(w.d),G(w.sl)*f,tr=G(w.tr)*f,xi=np.minimum(ei+G(hold),10**9)).R.mean())
    O=np.array(O);print(f'  {s:3s} 実際{q.R.mean():+.3f}R ずらした300通り 中央{np.median(O):+.3f} 95%点{np.percentile(O,95):+.3f} 実際以上になる割合{(O>=q.R.mean()).mean()*100:.1f}%',flush=True)

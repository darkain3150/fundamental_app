"""検査6: 一致フィルターの頑健性と、出口別の口座成績。"""
import sys
from fund import *
from base3 import load
from crit import txt
from eng import st
A=Data('2025-12-31 23:59');D=A.D;last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();_,e=load();e=e[e.s.isin(['C1','C3','C4'])].copy();ld=last.reindex(pd.DatetimeIndex(A.day[e.ei])).values-5;e['xi']=np.minimum(e.xi,ld);e=e[(e.xi-e.ei>=30)&(A.m[e.ei]<=1290)].reset_index(drop=True)
def bt(tp): 
    b=A.bt(e.ei.values,e.d.values,e.sl.values,tp=tp,xi=e.xi.values,ov=True);assert len(b)==len(e);return b
b0=bt(0.);y=pd.DatetimeIndex(b0.t).year.values;R=b0.R.values;d=e.d.values;dy=pd.DatetimeIndex(b0.t).normalize();ud,ix=np.unique(dy,return_inverse=True)
def sig(w=60,c=.1): return intraday(dirs(D,A,w,c),A,e.ei.values)[0]
def df(k,m): return R[k&m].mean()-R[~k&m].mean()
de,oo=y<2025,y==2025
if sys.argv[1]=='1':
    print('4〜10$が1日の平均値幅(ATR)に占める割合',{Y:f"ATR {D.atr[D.index.year==Y].mean():.1f}$ 4$={400/D.atr[D.index.year==Y].mean():.0f}% 10$={1000/D.atr[D.index.year==Y].mean():.0f}%" for Y in(2023,2024,2025)})
    dr=sig();r=np.random.default_rng(0)
    for c in('適多数','適全一致','固多数'):
        v=dr[c].values;k=v==d;o=f'{c}: '
        for n,m in(('設計',de),('2023',y==2023),('2024',y==2024),('2025',oo)): o+=f'{n} 一致{R[k&m].mean():+.3f}(n{(k&m).sum()}) 中立{R[(v==0)&m].mean():+.3f}(n{((v==0)&m).sum()}) 逆{R[(v==-d)&m].mean():+.3f}(n{((v==-d)&m).sum()}) | '
        # 日の代表の向きをずらす
        vd=pd.Series(v).groupby(ix).median().round().values;kk=vd[ix]==d;X=[[df(np.roll(vd,s)[ix]==d,m) for m in(de,oo,de|oo)] for s in r.integers(20,len(ud)-20,500)];X=np.array(X)
        print(o+' 一致−それ以外: '+' '.join(f'{n}{df(kk,m):+.3f}(ずらしで実際以上{(X[:,j]>=df(kk,m)).mean()*100:.1f}%)' for j,(n,m) in enumerate((('設計',de),('2025',oo),('全期間',de|oo)))))
        for dd,n in((1,'買い'),(-1,'売り')): print(f'   {n} 一致{R[k&(d==dd)].mean():+.3f}(n{(k&(d==dd)).sum()}) それ以外{R[~k&(d==dd)].mean():+.3f}(n{(~k&(d==dd)).sum()})')
elif sys.argv[1]=='2':
    g=0
    for w in(40,60,90,120):
        for c in(0,.1,.2): k=sig(w,c)['適多数'].values==d;a,b=df(k,de),df(k,oo);g+=a>0 and b>0;print(f' 相関{w}日 足切り{c}: 一致 設計{R[k&de].mean():+.3f} 2025{R[k&oo].mean():+.3f} 差 {a:+.3f} {b:+.3f} n{k.sum()}')
    print(' 両期間プラス',g,'/12')
else:
    k=sig()['適多数'].values==d;Z={'利確なし':b0}|{f'利確{t}$':bt(float(t)) for t in(4,6,8,10)}
    h=Z['利確10$'].copy();h['R']=(h.R+b0.R)/2;h['pnl']=(h.pnl+b0.pnl)/2;h['x']=np.maximum(h.x,b0.x);Z['10$で半分']=h;mi=pd.period_range('2023-01','2025-12',freq='M')
    for f,m in(('方向なし',np.ones(len(e),bool)),('方向一致',k)):
        for n,b in Z.items():
            q=b[m];w=q.pnl>0;ho=(q.x-q.ei)/60;o=f'{f} {n:7s} 月{len(q)/36:.1f}回 勝率{w.mean()*100:.0f}% pips 勝+{q.pnl[w].mean()*10:.0f} 負{q.pnl[~w].mean()*10:.0f} 平均{q.pnl.mean()*10:+.1f}(23-24 {q.pnl[y[m]<2025].mean()*10:+.1f}/25 {q.pnl[y[m]==2025].mean()*10:+.1f}) 保有{ho.mean():.1f}h 日またぎ0件' 
            assert (pd.DatetimeIndex(q.t).normalize()==pd.DatetimeIndex(A.t[q.x])  .normalize()).all()
            s=q.R.groupby(pd.DatetimeIndex(q.t).normalize()).sum().reindex(D.index[(D.index.year>=2023)],fill_value=0.);M=(q.R.groupby(pd.DatetimeIndex(q.t).to_period('M')).sum().reindex(mi,fill_value=0.))
            c=s.cumsum();dd=(c.cummax().clip(lower=0)-c).max();print(o+f' | シャープ{s.mean()/s.std()*252**.5:.2f}(23-24 {s[s.index.year<2025].mean()/s[s.index.year<2025].std()*252**.5:.2f}/25 {s[s.index.year==2025].mean()/s[s.index.year==2025].std()*252**.5:.2f}) | 1%リスク: 月平均{M.mean():+.2f}% マイナス月{(M<0).sum()} 最悪月{M.min():.1f}% 下落{dd:.1f}% 達成{(M>=2).mean()*100:.0f}% {txt(M/100).split("→")[1]}')
